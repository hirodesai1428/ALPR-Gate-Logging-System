"""
gate/engine_manager.py
======================
Thread-safe singleton cache for ALPREngine + background video processing jobs.

Phase 1-3: job_state now carries ocr_calls, crops_selected, and per-entry
processing_status / ocr_engine_used / ocr_confidence from alpr_core.
_save_entries_to_db() writes the three new GateEntry fields.
"""

import logging
import time
import uuid
import threading
import cv2
from pathlib import Path
from django.conf import settings
from django.db import close_old_connections

from . import alpr_core as core
from .models import Owner, GateEntry

log = logging.getLogger("engine_manager")


_ENGINE_LOCK = threading.Lock()
_CACHED_ENGINE = None
_CACHED_SIG = None

_JOBS_LOCK = threading.Lock()
_JOBS = {}
_LATEST_JOB_ID = None

_STAGED_LOCK = threading.Lock()
_STAGED_UPLOADS = {}

_CLEANUP_LOCK = threading.Lock()
_LAST_PLATE_CLEANUP_TS = 0.0
_PLATE_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def cleanup_old_plate_crops(max_age_days=30):
    """Delete saved plate crop images in data/plates/ older than max_age_days."""
    plates_dir = Path(settings.MEDIA_ROOT) / "plates"
    if not plates_dir.exists():
        return 0
    cutoff = time.time() - (max_age_days * 86400)
    deleted_rel_paths = []
    for entry in plates_dir.iterdir():
        if not entry.is_file() or entry.suffix.lower() not in _PLATE_IMAGE_EXTS:
            continue
        try:
            if entry.stat().st_mtime < cutoff:
                entry.unlink()
                deleted_rel_paths.append(f"plates/{entry.name}")
        except OSError as exc:
            log.warning("cleanup_old_plate_crops | failed to delete %s: %s", entry.name, exc)

    if deleted_rel_paths:
        try:
            for i in range(0, len(deleted_rel_paths), 200):
                batch = deleted_rel_paths[i:i + 200]
                GateEntry.objects.filter(crop_rel_path__in=batch).update(crop_rel_path="")
        except Exception as exc:
            log.warning("cleanup_old_plate_crops | DB cleanup warning: %s", exc)
        log.info("cleanup_old_plate_crops | deleted %d plate crop(s) older than %d days",
                 len(deleted_rel_paths), max_age_days)
    return len(deleted_rel_paths)


def maybe_cleanup_old_plate_crops(max_age_days=30, interval_sec=43200):
    """Run plate crop cleanup at most once per interval_sec (default 12 hours)."""
    global _LAST_PLATE_CLEANUP_TS
    now = time.time()
    if (now - _LAST_PLATE_CLEANUP_TS) < interval_sec:
        return 0
    with _CLEANUP_LOCK:
        if (time.time() - _LAST_PLATE_CLEANUP_TS) < interval_sec:
            return 0
        _LAST_PLATE_CLEANUP_TS = time.time()
    return cleanup_old_plate_crops(max_age_days=max_age_days)


def register_staged_upload(video_path, cfg_dict, preview_rel_path):
    staging_id = uuid.uuid4().hex[:12]
    with _STAGED_LOCK:
        _STAGED_UPLOADS[staging_id] = {
            "video_path": str(video_path),
            "cfg_dict": dict(cfg_dict),
            "preview_rel_path": str(preview_rel_path),
        }
    return staging_id


def pop_staged_upload(staging_id):
    with _STAGED_LOCK:
        return _STAGED_UPLOADS.pop(staging_id, None)


def get_or_load_engine(cfg_dict):
    global _CACHED_ENGINE, _CACHED_SIG
    sig = (
        f"{cfg_dict.get('car_model_path', '')}|"
        f"{cfg_dict.get('bike_model_path', '')}|"
        f"{cfg_dict.get('ocr_engine', 'auto')}|"
        f"{cfg_dict.get('qwen_model_id', '')}"
    )
    with _ENGINE_LOCK:
        if _CACHED_ENGINE is None or _CACHED_SIG != sig:
            car_path = cfg_dict.get("car_model_path", "").strip()
            if not car_path or not Path(car_path).exists():
                raise FileNotFoundError("Car plate YOLO model (.pt) not found. Check Settings.")
            bike_path = cfg_dict.get("bike_model_path", "").strip() or None
            if bike_path and not Path(bike_path).exists():
                bike_path = None
            _CACHED_ENGINE = core.ALPREngine(
                car_model_path=car_path,
                bike_model_path=bike_path,
                ocr_engine=cfg_dict.get("ocr_engine", "auto"),
                qwen_model_id=cfg_dict.get("qwen_model_id", "qwen3-vl:2b"),
            )
            _CACHED_SIG = sig
        return _CACHED_ENGINE


def invalidate_engine():
    global _CACHED_ENGINE, _CACHED_SIG
    with _ENGINE_LOCK:
        _CACHED_ENGINE = None
        _CACHED_SIG = None


def get_job(job_id):
    with _JOBS_LOCK:
        return _JOBS.get(job_id)


def get_latest_job():
    with _JOBS_LOCK:
        if _LATEST_JOB_ID and _LATEST_JOB_ID in _JOBS:
            return _JOBS[_LATEST_JOB_ID]
        return None


def clear_latest_job():
    global _LATEST_JOB_ID
    with _JOBS_LOCK:
        _LATEST_JOB_ID = None


def _save_entries_to_db(clean_rows):
    """
    Save clustered entries to SQLite GateEntry with automatic IN/OUT toggling.

    Phase 5 — plate-level fuzzy deduplication:
      Before inserting a new row, check whether a fuzzy-matching plate
      (SequenceMatcher >= 0.75) already exists within the last 60 seconds
      in the same direction on the same date.  If so, update that existing
      record with the better OCR data instead of creating a duplicate row.
      This catches AB1234 vs GJ01AB1234 (one is a partial read of the other).
    """
    from difflib import SequenceMatcher as SM
    DEDUP_WINDOW_SEC = 45
    DEDUP_FUZZY      = 0.75

    saved = []
    for r in clean_rows:
        plate    = r["plate"]
        date_str = r["date"]
        time_str = r["time"]
        new_secs = core.time_to_seconds(time_str)

        # ── Fuzzy dedup FIRST (before toggling IN/OUT): merge duplicate tracks ─
        # Prevents a split track of the same passing vehicle from toggling IN -> OUT.
        merged_into = None
        recent_candidates = GateEntry.objects.filter(date=date_str).order_by("-id")[:50]
        for existing in recent_candidates:
            diff_sec = abs(new_secs - core.time_to_seconds(existing.time))
            if diff_sec > 43200:
                diff_sec = 86400 - diff_sec
            if diff_sec > DEDUP_WINDOW_SEC:
                continue
            ratio = SM(None, plate, existing.plate).ratio()
            if ratio >= DEDUP_FUZZY:
                better_plate = plate if (core.is_valid_indian_plate(plate) and not core.is_valid_indian_plate(existing.plate)) or (
                    core.is_valid_indian_plate(plate) == core.is_valid_indian_plate(existing.plate) and len(plate) >= len(existing.plate)
                ) else existing.plate
                better_status = r.get("processing_status", "RECOGNIZED")
                sp = {"RECOGNIZED":0,"LOW_CONFIDENCE":1,"OCR_FAILED":2,"PENDING_VERIFICATION":3}
                if sp.get(better_status, 2) > sp.get(existing.processing_status, 2):
                    better_status = existing.processing_status

                existing.plate              = better_plate
                existing.vehicle_type       = r.get("vehicle_type", existing.vehicle_type)
                existing.reads_merged       = existing.reads_merged + int(r.get("reads_merged", 1) or 1)
                existing.processing_status  = better_status
                existing.ocr_engine_used    = r.get("ocr_engine_used", existing.ocr_engine_used)
                existing.ocr_confidence     = max(float(r.get("ocr_confidence", 0.0)), existing.ocr_confidence)
                if r.get("crop_rel_path"):
                    existing.crop_rel_path  = r["crop_rel_path"]
                existing.save()
                merged_into = existing
                log.info("_save_entries_to_db | MERGED '%s' → existing #%d '%s' (ratio=%.2f, dt=%ds)",
                         plate, existing.id, existing.plate, ratio, diff_sec)
                break

        if merged_into is not None:
            saved.append({
                "id":               merged_into.id,
                "date":             merged_into.date,
                "time":             merged_into.time,
                "plate":            merged_into.plate,
                "vehicle_type":     merged_into.vehicle_type,
                "direction":        merged_into.direction,
                "stay_duration":    merged_into.stay_duration,
                "owner_name":       merged_into.owner_name,
                "category":         merged_into.category,
                "reads_merged":     merged_into.reads_merged,
                "clip":             merged_into.clip,
                "crop_rel_path":    merged_into.crop_rel_path,
                "processing_status":merged_into.processing_status,
                "ocr_engine_used":  merged_into.ocr_engine_used,
                "ocr_confidence":   merged_into.ocr_confidence,
            })
            continue   # skip INSERT

        # ── IN/OUT direction ──────────────────────────────────────────────
        last = GateEntry.objects.filter(plate=plate, date=date_str).order_by("-id").first()
        if last is None or last.direction == "OUT":
            direction     = "IN"
            stay_duration = "-"
        else:
            direction = "OUT"
            diff = new_secs - core.time_to_seconds(last.time)
            if diff < -43200: diff += 86400
            stay_duration = core.format_duration(diff) if diff > 0 else "< 1m"

        # ── Normal INSERT ─────────────────────────────────────────────────
        try:
            obj = GateEntry.objects.create(
                date              = date_str,
                time              = time_str,
                plate             = plate,
                vehicle_type      = r.get("vehicle_type", "Car"),
                direction         = direction,
                stay_duration     = stay_duration,
                owner_name        = r.get("owner_name", "Visitor"),
                category          = r.get("category",  "Visitor"),
                reads_merged      = int(r.get("reads_merged", 1) or 1),
                clip              = r.get("clip", ""),
                crop_rel_path     = r.get("crop_rel_path", ""),
                processing_status = r.get("processing_status", "RECOGNIZED"),
                ocr_engine_used   = r.get("ocr_engine_used",   ""),
                ocr_confidence    = float(r.get("ocr_confidence", 0.0)),
            )
        except Exception as exc:
            log.error("_save_entries_to_db | DB insert failed for plate '%s': %s", plate, exc)
            continue

        saved.append({
            "id":               obj.id,
            "date":             obj.date,
            "time":             obj.time,
            "plate":            obj.plate,
            "vehicle_type":     obj.vehicle_type,
            "direction":        obj.direction,
            "stay_duration":    obj.stay_duration,
            "owner_name":       obj.owner_name,
            "category":         obj.category,
            "reads_merged":     obj.reads_merged,
            "clip":             obj.clip,
            "crop_rel_path":    obj.crop_rel_path,
            "processing_status":obj.processing_status,
            "ocr_engine_used":  obj.ocr_engine_used,
            "ocr_confidence":   obj.ocr_confidence,
        })
    return saved


def start_video_job(video_path, cfg_dict):
    global _LATEST_JOB_ID
    job_id = uuid.uuid4().hex[:10]
    video_path = Path(video_path)
    preview_dir = Path(settings.MEDIA_ROOT) / "previews"
    preview_dir.mkdir(parents=True, exist_ok=True)
    preview_file = preview_dir / f"{job_id}.jpg"

    start_time_str = str(cfg_dict.get("video_start_time") or "00:00:00").strip()
    end_time_str = str(cfg_dict.get("video_end_time") or "").strip()

    job_state = {
        "job_id": job_id,
        "status": "loading",
        "progress": 2,
        "message": "Loading YOLO detectors & OCR engine…",
        "video_name": video_path.name,
        "video_start_time": start_time_str,
        "video_end_time": end_time_str,
        "preview_url": "",
        "error": "",
        "raw_count": 0,
        "entries": [],
        "blacklist_alerts": [],
        "annotated_video_name": "",
        "plate_crops": [],
        # Phase 1-3: processing stats
        "ocr_calls": 0,
        "recognized_count": 0,
        "low_confidence_count": 0,
        "ocr_failed_count": 0,
    }

    with _JOBS_LOCK:
        _JOBS[job_id] = job_state
        _LATEST_JOB_ID = job_id

    def worker():
        close_old_connections()
        last_preview_ts = [0.0]

        def cb(pct, msg, frame=None):
            now = time.time()
            preview_url = job_state["preview_url"]
            if frame is not None and (now - last_preview_ts[0]) >= 0.8:
                h, w = frame.shape[:2]
                if w > 900:
                    scale = 900.0 / w
                    small = cv2.resize(frame, (int(w * scale), int(h * scale)))
                else:
                    small = frame
                cv2.imwrite(str(preview_file), small, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
                preview_url = f"/media/previews/{job_id}.jpg?t={int(now * 1000)}"
                last_preview_ts[0] = now

            with _JOBS_LOCK:
                job_state["status"] = "processing"
                job_state["progress"] = pct
                job_state["message"] = msg
                job_state["preview_url"] = preview_url

        try:
            cleanup_old_plate_crops(max_age_days=30)
            engine = get_or_load_engine(cfg_dict)
            owners_qs = Owner.objects.all()
            owner_lookup = {
                o.plate: {
                    "owner_name": o.owner_name,
                    "vehicle_type": o.vehicle_type,
                    "role": o.role,
                    "department": o.department,
                    "phone": o.phone,
                    "status": o.status,
                }
                for o in owners_qs
            }

            raw_rows, annotated_rel, plate_crops = engine.process_video(
                video_path=video_path,
                owner_lookup=owner_lookup,
                cfg=cfg_dict,
                data_dir=settings.MEDIA_ROOT,
                progress_callback=cb,
            )

            with _JOBS_LOCK:
                job_state["message"] = "Clustering plates & saving gate entries…"
                job_state["progress"] = 98

            clean_rows = core.cluster_and_clean(
                raw_rows,
                window_sec=int(cfg_dict.get("window_sec", 45)),
                fuzzy_threshold=float(cfg_dict.get("fuzzy_threshold", 0.90)),
                owner_lookup=owner_lookup,
            )

            # Single deduplicated alert per blacklisted vehicle
            unique_alerts = core.extract_unique_blacklist_alerts(clean_rows)
            saved_entries = _save_entries_to_db(clean_rows)
            unique_crops = [
                {
                    "plate": e["plate"],
                    "crop_rel_path": e["crop_rel_path"],
                    "category": e["category"],
                }
                for e in saved_entries
                if e.get("crop_rel_path")
            ]

            # Phase 1-3: tally processing statuses
            rec_count  = sum(1 for e in saved_entries if e.get("processing_status") == "RECOGNIZED")
            low_count  = sum(1 for e in saved_entries if e.get("processing_status") == "LOW_CONFIDENCE")
            fail_count = sum(1 for e in saved_entries if e.get("processing_status") == "OCR_FAILED")

            with _JOBS_LOCK:
                job_state["status"]               = "done"
                job_state["progress"]             = 100
                job_state["message"]              = "Done"
                job_state["raw_count"]            = len(raw_rows)
                job_state["entries"]              = saved_entries
                job_state["blacklist_alerts"]     = unique_alerts
                job_state["annotated_video_name"] = Path(annotated_rel).name
                job_state["plate_crops"]          = unique_crops
                job_state["recognized_count"]     = rec_count
                job_state["low_confidence_count"] = low_count
                job_state["ocr_failed_count"]     = fail_count
        except Exception as exc:
            with _JOBS_LOCK:
                job_state["status"] = "error"
                job_state["error"] = str(exc)
                job_state["message"] = f"Error: {exc}"
        finally:
            close_old_connections()

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    return job_id