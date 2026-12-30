"""
gate/views.py
=============
Django views for the College Gate ALPR System.
Includes HTTP Range streaming for H.264 annotated videos (fixes 00:00 duration bug),
permanent SQLite storage for registered vehicles, single deduplicated blacklist alerts,
and live background video processing with OCR Engine dropdown (Qwen2.5-VL / PaddleOCR).
"""

import csv
import io
import json
import os
import re
import shutil
import uuid
from datetime import datetime
from pathlib import Path

import cv2
import pandas as pd
import torch
from django.conf import settings
from django.contrib import messages
from django.db import connections
from django.db.models import Max, Q
from django.http import (
    FileResponse,
    Http404,
    HttpResponse,
    JsonResponse,
    StreamingHttpResponse,
)
from django.shortcuts import get_object_or_404, redirect, render
from django.views.decorators.http import require_POST

from . import alpr_core as core
from . import engine_manager as em
from .models import CameraProfile, GateEntry, Owner, SystemSettings


OWNER_CSV_PATH = Path(settings.MEDIA_ROOT) / "owner_lookup.csv"
MODELS_DIR = Path(settings.BASE_DIR) / "models"
OWNER_CSV_FIELDS = ["plate", "owner_name", "vehicle_type", "role", "department", "phone", "status"]


# ═══════════════════════════════════════════════════════════════════
#  Initialization, Seeding & CSV Sync (Permanent Storage)
# ═══════════════════════════════════════════════════════════════════
def sync_owners_to_csv():
    """Mirror SQLite Owner records to data/owner_lookup.csv."""
    OWNER_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OWNER_CSV_PATH, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=OWNER_CSV_FIELDS)
        w.writeheader()
        for o in Owner.objects.all().order_by("plate"):
            w.writerow({
                "plate": o.plate,
                "owner_name": o.owner_name,
                "vehicle_type": o.vehicle_type,
                "role": o.role,
                "department": o.department,
                "phone": o.phone,
                "status": o.status,
            })


def get_settings_obj():
    """Return singleton SystemSettings and auto-discover models if unset."""
    cfg, _ = SystemSettings.objects.get_or_create(id=1)
    car_p, bike_p = core.discover_models(MODELS_DIR, cfg.car_model_path, cfg.bike_model_path)
    if car_p != cfg.car_model_path or bike_p != cfg.bike_model_path:
        cfg.car_model_path = car_p
        cfg.bike_model_path = bike_p
        cfg.save()
    return cfg


def ensure_seeded():
    """Seed Owner table from data/owner_lookup.csv ONLY if DB is completely empty."""
    if Owner.objects.count() == 0 and OWNER_CSV_PATH.exists():
        try:
            with open(OWNER_CSV_PATH, "r", encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    plate = re.sub(r"[^A-Z0-9]", "", str(row.get("plate", "")).upper())
                    if not plate:
                        continue
                    Owner.objects.update_or_create(
                        plate=plate,
                        defaults={
                            "owner_name": str(row.get("owner_name", "")).strip(),
                            "vehicle_type": str(row.get("vehicle_type", "Car") or "Car").strip(),
                            "role": str(row.get("role", "Faculty") or "Faculty").strip(),
                            "department": str(row.get("department", "") or "").strip(),
                            "phone": str(row.get("phone", "") or "").strip(),
                            "status": str(row.get("status", "Registered") or "Registered").strip(),
                        },
                    )
        except Exception:
            pass
    cfg = get_settings_obj()
    if CameraProfile.objects.count() == 0:
        poly = core.parse_zone_json(cfg.parking_zone, "legacy_parking_zone")
        line = core.parse_zone_json(cfg.gate_line, "legacy_gate_line")
        if poly or line:
            CameraProfile.objects.create(
                name="Default Gate Camera",
                parking_polygon=[[round(x, 4), round(y, 4)] for x, y in poly],
                gate_line=[[round(x, 4), round(y, 4)] for x, y in line],
            )
    em.maybe_cleanup_old_plate_crops(max_age_days=30)
    return cfg


def _normalize_coords(raw):
    """Validate and clamp a list of [x, y] pairs to 0.0–1.0 floats."""
    if not raw:
        return []
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except Exception:
            return []
    if not isinstance(raw, list):
        return []
    out = []
    for p in raw:
        if isinstance(p, (list, tuple)) and len(p) >= 2:
            try:
                x = max(0.0, min(1.0, round(float(p[0]), 4)))
                y = max(0.0, min(1.0, round(float(p[1]), 4)))
                out.append([x, y])
            except (TypeError, ValueError):
                continue
    return out


def _extract_frame1_jpeg(src_path: Path, dest_rel_path: str):
    """Extract Frame 1 from video or load image and save as JPEG under MEDIA_ROOT."""
    dest_abs = Path(settings.MEDIA_ROOT) / dest_rel_path
    dest_abs.parent.mkdir(parents=True, exist_ok=True)
    ext = src_path.suffix.lower()
    frame = None
    if ext in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
        frame = cv2.imread(str(src_path))
    else:
        cap = cv2.VideoCapture(str(src_path))
        ok, fr = cap.read()
        cap.release()
        if ok:
            frame = fr
    if frame is None or frame.size == 0:
        return None
    h, w = frame.shape[:2]
    cv2.imwrite(str(dest_abs), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    return w, h


def get_vehicles_inside_today():
    """Return GateEntry objects whose latest recorded direction today is 'IN'."""
    today = datetime.now().strftime("%Y-%m-%d")
    latest_ids = (
        GateEntry.objects.filter(date=today)
        .values("plate")
        .annotate(max_id=Max("id"))
        .values_list("max_id", flat=True)
    )
    return list(GateEntry.objects.filter(id__in=latest_ids, direction="IN").order_by("-id"))


def cfg_to_dict(cfg):
    return {
        "car_model_path":          cfg.car_model_path,
        "bike_model_path":         cfg.bike_model_path,
        "bike_plate_class":        cfg.bike_plate_class,
        "ocr_engine":              cfg.ocr_engine,
        "qwen_model_id":           cfg.qwen_model_id,
        "confidence":              cfg.confidence,
        "imgsz":                   cfg.imgsz,
        "frame_skip":              cfg.frame_skip,
        "ocr_every_n_frames":      cfg.ocr_every_n_frames,
        "min_plate_repeat_gap_sec":cfg.min_plate_repeat_gap_sec,
        "padding":                 cfg.padding,
        "window_sec":              cfg.window_sec,
        "fuzzy_threshold":         cfg.fuzzy_threshold,
        # Phase 4 zone / gate-line fields
        "parking_zone":            cfg.parking_zone,
        "gate_line":               cfg.gate_line,
        "gate_line_cooldown_sec":  cfg.gate_line_cooldown_sec,
        "max_crops_buffer":        cfg.max_crops_buffer,
    }


def sidebar_context(request):
    """Context processor for sidebar metrics & active engine status."""
    try:
        cfg = ensure_seeded()
        car_ok = bool(cfg.car_model_path) and Path(cfg.car_model_path).exists()
        bike_ok = bool(cfg.bike_model_path) and Path(cfg.bike_model_path).exists()
        resolved_ocr = core.resolve_ocr_engine(cfg.ocr_engine)
        return {
            "sidebar_owners_count": Owner.objects.count(),
            "sidebar_inside_count": len(get_vehicles_inside_today()),
            "sidebar_entries_count": GateEntry.objects.count(),
            "sidebar_ocr_label": "PaddleOCR" if resolved_ocr == "paddle" else "Qwen3-VL",
            "sidebar_car_ok": car_ok,
            "sidebar_bike_ok": bike_ok,
        }
    except Exception:
        return {}


# ═══════════════════════════════════════════════════════════════════
#  1. Dashboard
# ═══════════════════════════════════════════════════════════════════
def dashboard(request):
    ensure_seeded()
    all_entries = list(GateEntry.objects.all().order_by("id"))
    inside_now = get_vehicles_inside_today()
    today = datetime.now().strftime("%Y-%m-%d")

    total_entries = len(all_entries)
    registered_count = sum(1 for e in all_entries if e.category == "Registered")
    visitor_count = sum(1 for e in all_entries if e.category == "Visitor")
    blacklist_count = sum(1 for e in all_entries if e.category == "Blacklisted")

    # Single deduplicated alert list for today's blacklisted vehicles
    seen_bl = set()
    today_blacklist_alerts = []
    for e in all_entries:
        if e.date == today and e.category == "Blacklisted" and e.plate not in seen_bl:
            seen_bl.add(e.plate)
            today_blacklist_alerts.append({
                "plate": e.plate,
                "owner_name": e.owner_name,
                "time": e.time,
            })

    # Chart data: Peak Hours & All 7 Vehicle Types
    hour_counts = {}
    ordered_vtypes = ["Car", "EV-Car", "Bike", "EV-Bike", "Scooter", "Rikshaw", "E-Rikshaw", "Two-Wheeler"]
    vtype_counts = {}
    for e in all_entries:
        h_part = str(e.time).split(":")[0]
        h_label = f"{int(h_part):02d}:00" if h_part.isdigit() else "00:00"
        hour_counts[h_label] = hour_counts.get(h_label, 0) + 1
        vt = e.vehicle_type if e.vehicle_type in ordered_vtypes else "Car"
        vtype_counts[vt] = vtype_counts.get(vt, 0) + 1

    vtype_labels = [vt for vt in ordered_vtypes if vtype_counts.get(vt, 0) > 0] or ["Car"]
    vtype_values = [vtype_counts.get(vt, 0) for vt in vtype_labels]

    sorted_hours = sorted(hour_counts.keys())
    chart_data = {
        "hour_labels": sorted_hours,
        "hour_values": [hour_counts[h] for h in sorted_hours],
        "vtype_labels": vtype_labels,
        "vtype_values": vtype_values,
        "cat_labels": ["Registered", "Visitor", "Blacklisted"],
        "cat_values": [registered_count, visitor_count, blacklist_count],
    }

    context = {
        "active_nav": "dashboard",
        "total_entries": total_entries,
        "inside_count": len(inside_now),
        "inside_now": inside_now,
        "registered_count": registered_count,
        "visitor_count": visitor_count,
        "blacklist_count": blacklist_count,
        "today_blacklist_alerts": today_blacklist_alerts,
        "recent_entries": list(reversed(all_entries[-200:])),
        "chart_data_json": json.dumps(chart_data),
    }
    return render(request, "gate/dashboard.html", context)


# ═══════════════════════════════════════════════════════════════════
#  2. Process Video (Background Thread + Live Polling + OCR Dropdown)
# ═══════════════════════════════════════════════════════════════════
def process_video(request):
    cfg = ensure_seeded()
    car_ok = bool(cfg.car_model_path) and Path(cfg.car_model_path).exists()
    latest_job = em.get_latest_job()
    cameras = list(CameraProfile.objects.all().order_by("name"))

    context = {
        "active_nav": "process_video",
        "cfg": cfg,
        "cameras": cameras,
        "car_ok": car_ok,
        "cuda_available": torch.cuda.is_available(),
        "ocr_choices": SystemSettings.OCR_CHOICES,
        "latest_job": latest_job,
        "latest_job_json": json.dumps(latest_job) if latest_job else "null",
    }
    return render(request, "gate/process_video.html", context)


@require_POST
def start_processing(request):
    cfg = ensure_seeded()
    if not cfg.car_model_path or not Path(cfg.car_model_path).exists():
        return JsonResponse({"error": "Car plate model (.pt) is not configured. Go to Settings."}, status=400)

    video_file = request.FILES.get("video_file")
    if not video_file:
        return JsonResponse({"error": "Please select a video file to upload."}, status=400)

    MAX_UPLOAD_BYTES = 2 * 1024 * 1024 * 1024  # 2 GB
    if video_file.size > MAX_UPLOAD_BYTES:
        return JsonResponse({"error": "File exceeds the 2 GB maximum limit."}, status=400)

    ocr_engine = request.POST.get("ocr_engine", cfg.ocr_engine)
    if ocr_engine in ("auto", "qwen", "paddle"):
        cfg.ocr_engine = ocr_engine
    try:
        cfg.confidence = float(request.POST.get("confidence", cfg.confidence))
        cfg.imgsz = int(request.POST.get("imgsz", cfg.imgsz))
        cfg.frame_skip = int(request.POST.get("frame_skip", cfg.frame_skip))
        cfg.ocr_every_n_frames = int(request.POST.get("ocr_every_n_frames", cfg.ocr_every_n_frames))
        cfg.min_plate_repeat_gap_sec = int(request.POST.get("min_plate_repeat_gap_sec", cfg.min_plate_repeat_gap_sec))
    except ValueError:
        pass
    cfg.save()

    upload_dir = Path(settings.MEDIA_ROOT) / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", video_file.name)
    save_path = upload_dir / safe_name
    with open(save_path, "wb+") as dest:
        for chunk in video_file.chunks():
            dest.write(chunk)

    cfg_dict = cfg_to_dict(cfg)
    cfg_dict["video_start_time"] = request.POST.get("video_start_time", "00:00:00").strip() or "00:00:00"
    cfg_dict["video_end_time"] = request.POST.get("video_end_time", "").strip()

    cam_choice = str(request.POST.get("camera_profile", "auto")).strip()

    # Case 1: Specific CameraProfile selected
    if cam_choice.isdigit():
        cam = get_object_or_404(CameraProfile, id=int(cam_choice))
        cfg_dict["parking_zone"] = cam.parking_polygon if cam.parking_polygon else None
        cfg_dict["gate_line"] = cam.gate_line if cam.gate_line else None
        job_id = em.start_video_job(save_path, cfg_dict)
        return JsonResponse({"status": "started", "job_id": job_id})

    # Case 2: "None (Full Frame)" OR ask_zone_on_upload is False
    if cam_choice == "none" or not cfg.ask_zone_on_upload:
        cfg_dict["parking_zone"] = None
        cfg_dict["gate_line"] = None
        job_id = em.start_video_job(save_path, cfg_dict)
        return JsonResponse({"status": "started", "job_id": job_id})

    # Case 3: Auto / Ask on Upload and ask_zone_on_upload is True -> extract Frame 1 & prompt
    preview_rel = f"previews/staging_{uuid.uuid4().hex[:10]}.jpg"
    dims = _extract_frame1_jpeg(save_path, preview_rel)
    if dims is None:
        # Fallback if Frame 1 could not be read: run full frame
        cfg_dict["parking_zone"] = None
        cfg_dict["gate_line"] = None
        job_id = em.start_video_job(save_path, cfg_dict)
        return JsonResponse({"status": "started", "job_id": job_id})

    staging_id = em.register_staged_upload(save_path, cfg_dict, preview_rel)
    return JsonResponse({
        "status": "needs_zone_prompt",
        "staging_id": staging_id,
        "video_name": save_path.name,
        "frame1_url": f"/media/{preview_rel}",
        "frame_width": dims[0],
        "frame_height": dims[1],
    })


@require_POST
def confirm_upload_zone(request):
    cfg = ensure_seeded()
    if request.content_type and "application/json" in request.content_type:
        try:
            payload = json.loads(request.body.decode("utf-8"))
        except Exception:
            return JsonResponse({"error": "Invalid JSON payload."}, status=400)
    else:
        payload = request.POST

    staging_id = str(payload.get("staging_id", "")).strip()
    staged = em.pop_staged_upload(staging_id)
    if not staged:
        return JsonResponse({"error": "Staged upload expired or not found. Please upload again."}, status=404)

    dont_ask = payload.get("dont_ask_again")
    if dont_ask in (True, "true", "1", "on"):
        cfg.ask_zone_on_upload = False
        cfg.save()

    action = str(payload.get("action", "skip")).strip()
    cfg_dict = staged["cfg_dict"]

    if action == "skip":
        cfg_dict["parking_zone"] = None
        cfg_dict["gate_line"] = None
    else:
        poly = _normalize_coords(payload.get("parking_polygon"))
        line = _normalize_coords(payload.get("gate_line"))
        cfg_dict["parking_zone"] = poly if len(poly) >= 3 else None
        cfg_dict["gate_line"] = line if len(line) == 2 else None

        cam_name = str(payload.get("save_camera_name", "")).strip()
        if cam_name:
            src_prev = Path(settings.MEDIA_ROOT) / staged["preview_rel_path"]
            slug = re.sub(r"[^A-Za-z0-9_-]", "_", cam_name).strip("_") or "camera"
            dest_rel = f"camera_previews/{slug}_{uuid.uuid4().hex[:6]}.jpg"
            dest_abs = Path(settings.MEDIA_ROOT) / dest_rel
            dest_abs.parent.mkdir(parents=True, exist_ok=True)
            if src_prev.exists():
                shutil.copy2(src_prev, dest_abs)
            else:
                _extract_frame1_jpeg(Path(staged["video_path"]), dest_rel)
            CameraProfile.objects.update_or_create(
                name=cam_name,
                defaults={
                    "preview_image": dest_rel,
                    "parking_polygon": poly if len(poly) >= 3 else [],
                    "gate_line": line if len(line) == 2 else [],
                },
            )

    job_id = em.start_video_job(staged["video_path"], cfg_dict)
    return JsonResponse({"status": "started", "job_id": job_id})


def job_status(request, job_id):
    job = em.get_job(job_id)
    if not job:
        return JsonResponse({"error": "Job not found"}, status=404)
    return JsonResponse(job)


@require_POST
def reset_job(request):
    em.clear_latest_job()
    return redirect("process_video")


def stream_video(request, filename):
    """Serve annotated MP4 with HTTP 206 Partial Content (Range) support
    so HTML5 <video> plays smoothly with accurate duration and scrubbing."""
    safe_name = os.path.basename(filename)
    file_path = Path(settings.MEDIA_ROOT) / "output" / safe_name
    if not file_path.exists():
        raise Http404("Annotated video not found.")

    if request.GET.get("download") == "1":
        return FileResponse(open(file_path, "rb"), as_attachment=True, filename=safe_name)

    file_size = file_path.stat().st_size
    range_header = request.META.get("HTTP_RANGE", "").strip()
    range_match = re.match(r"bytes=(\d+)-(\d*)", range_header)

    if range_match:
        start = int(range_match.group(1))
        end = int(range_match.group(2)) if range_match.group(2) else file_size - 1
        end = min(end, file_size - 1)
        length = end - start + 1

        def file_iterator(path, offset, remaining, chunk_size=65536):
            with open(path, "rb") as f:
                f.seek(offset)
                while remaining > 0:
                    data = f.read(min(chunk_size, remaining))
                    if not data:
                        break
                    remaining -= len(data)
                    yield data

        resp = StreamingHttpResponse(
            file_iterator(file_path, start, length),
            status=206,
            content_type="video/mp4",
        )
        resp["Content-Length"] = str(length)
        resp["Content-Range"] = f"bytes {start}-{end}/{file_size}"
        resp["Accept-Ranges"] = "bytes"
        return resp

    resp = FileResponse(open(file_path, "rb"), content_type="video/mp4")
    resp["Content-Length"] = str(file_size)
    resp["Accept-Ranges"] = "bytes"
    return resp


# ═══════════════════════════════════════════════════════════════════
#  3. Gate Entry Log (Filters, Plate Crop Verification & Typo Edit)
# ═══════════════════════════════════════════════════════════════════
def gate_log(request):
    ensure_seeded()
    qs = GateEntry.objects.all().order_by("-id")

    cat_filter = request.GET.get("category", "All")
    vt_filter = request.GET.get("vehicle_type", "All")
    dir_filter = request.GET.get("direction", "All")
    date_filter = request.GET.get("date", "All")
    search = request.GET.get("q", "").strip()

    if cat_filter != "All":
        qs = qs.filter(category=cat_filter)
    if vt_filter != "All":
        qs = qs.filter(vehicle_type=vt_filter)
    if dir_filter != "All":
        qs = qs.filter(direction=dir_filter)
    if date_filter != "All":
        qs = qs.filter(date=date_filter)
    if search:
        qs = qs.filter(Q(plate__icontains=search) | Q(owner_name__icontains=search))

    if request.GET.get("export") == "csv":
        response = HttpResponse(content_type="text/csv")
        response["Content-Disposition"] = f'attachment; filename="gate_log_{datetime.now():%Y%m%d_%H%M}.csv"'
        w = csv.writer(response)
        w.writerow(["ID", "Date", "Time", "Number Plate", "Vehicle Type", "Direction",
                    "Stay Duration", "Owner Name", "Category", "Reads Merged", "Clip"])
        for e in qs:
            w.writerow([e.id, e.date, e.time, e.plate, e.vehicle_type, e.direction,
                        e.stay_duration, e.owner_name, e.category, e.reads_merged, e.clip])
        return response

    dates = list(GateEntry.objects.values_list("date", flat=True).distinct().order_by("-date"))

    context = {
        "active_nav": "gate_log",
        "entries": list(qs),
        "dates": dates,
        "cat_filter": cat_filter,
        "vt_filter": vt_filter,
        "dir_filter": dir_filter,
        "date_filter": date_filter,
        "search": search,
    }
    return render(request, "gate/gate_log.html", context)


@require_POST
def edit_gate_entry(request, entry_id):
    cfg = ensure_seeded()
    entry = get_object_or_404(GateEntry, id=entry_id)
    raw_plate = request.POST.get("corrected_plate", "")
    clean_plate = re.sub(r"[^A-Z0-9]", "", raw_plate.upper())
    if not clean_plate:
        messages.error(request, "Plate cannot be empty.")
        return redirect("gate_log")

    owner_lookup = {
        o.plate: {
            "owner_name": o.owner_name,
            "vehicle_type": o.vehicle_type,
            "status": o.status,
        }
        for o in Owner.objects.all()
    }
    info = core.lookup_plate_info(clean_plate, owner_lookup, cfg.fuzzy_threshold)
    entry.plate = clean_plate
    entry.owner_name = info["owner_name"]
    entry.category = info["category"]
    if info["vehicle_type"]:
        entry.vehicle_type = info["vehicle_type"]
    entry.save()
    messages.success(request, f"Updated Entry #{entry.id} → {clean_plate} ({info['owner_name']} — {info['category']})")
    return redirect("gate_log")


@require_POST
def delete_gate_entry(request, entry_id):
    entry = get_object_or_404(GateEntry, id=entry_id)
    entry.delete()
    messages.success(request, f"Deleted entry #{entry_id}.")
    return redirect("gate_log")


@require_POST
def clear_gate_log(request):
    GateEntry.objects.all().delete()
    messages.success(request, "All gate log entries cleared.")
    return redirect("gate_log")


# ═══════════════════════════════════════════════════════════════════
#  4. Owner Database (Permanent SQLite + CSV Sync + Blacklist)
# ═══════════════════════════════════════════════════════════════════
def owner_database(request):
    ensure_seeded()
    qs = Owner.objects.all().order_by("plate")
    st_filter = request.GET.get("status", "All")
    search = request.GET.get("q", "").strip()

    if st_filter != "All":
        qs = qs.filter(status=st_filter)
    if search:
        qs = qs.filter(
            Q(plate__icontains=search)
            | Q(owner_name__icontains=search)
            | Q(department__icontains=search)
        )

    if request.GET.get("export") == "csv":
        response = HttpResponse(content_type="text/csv")
        response["Content-Disposition"] = 'attachment; filename="owner_lookup.csv"'
        w = csv.DictWriter(response, fieldnames=OWNER_CSV_FIELDS)
        w.writeheader()
        for o in qs:
            w.writerow({
                "plate": o.plate,
                "owner_name": o.owner_name,
                "vehicle_type": o.vehicle_type,
                "role": o.role,
                "department": o.department,
                "phone": o.phone,
                "status": o.status,
            })
        return response

    context = {
        "active_nav": "owner_database",
        "owners": list(qs),
        "st_filter": st_filter,
        "search": search,
    }
    return render(request, "gate/owner_database.html", context)


@require_POST
def save_owner(request):
    ensure_seeded()
    plate = re.sub(r"[^A-Z0-9]", "", request.POST.get("plate", "").upper())
    owner_name = request.POST.get("owner_name", "").strip()
    vehicle_type = request.POST.get("vehicle_type", "Car")
    role = request.POST.get("role", "Faculty")
    department = request.POST.get("department", "").strip()
    phone = request.POST.get("phone", "").strip()
    status = request.POST.get("status", "Registered")

    if not plate or not owner_name:
        messages.error(request, "Number Plate and Owner Name are required.")
        return redirect("owner_database")

    Owner.objects.update_or_create(
        plate=plate,
        defaults={
            "owner_name": owner_name,
            "vehicle_type": vehicle_type,
            "role": role,
            "department": department,
            "phone": phone,
            "status": status,
        },
    )
    sync_owners_to_csv()
    messages.success(request, f"Saved {plate} → {owner_name} ({status}) permanently.")
    return redirect("owner_database")


@require_POST
def delete_owner(request, plate):
    obj = get_object_or_404(Owner, plate=plate)
    obj.delete()
    sync_owners_to_csv()
    messages.success(request, f"Removed {plate}.")
    return redirect("owner_database")


@require_POST
def import_owners_csv(request):
    ensure_seeded()
    up_file = request.FILES.get("csv_file")
    if not up_file:
        messages.error(request, "Select a CSV file first.")
        return redirect("owner_database")

    try:
        df = pd.read_csv(io.BytesIO(up_file.read())).fillna("")
        if not {"plate", "owner_name"}.issubset(set(df.columns)):
            messages.error(request, "CSV must contain at least columns: plate, owner_name")
            return redirect("owner_database")
        count = 0
        for row in df.to_dict("records"):
            plate = re.sub(r"[^A-Z0-9]", "", str(row.get("plate", "")).upper())
            if not plate:
                continue
            Owner.objects.update_or_create(
                plate=plate,
                defaults={
                    "owner_name": str(row.get("owner_name", "")).strip(),
                    "vehicle_type": str(row.get("vehicle_type", "Car") or "Car").strip(),
                    "role": str(row.get("role", "Faculty") or "Faculty").strip(),
                    "department": str(row.get("department", "") or "").strip(),
                    "phone": str(row.get("phone", "") or "").strip(),
                    "status": str(row.get("status", "Registered") or "Registered").strip(),
                },
            )
            count += 1
        sync_owners_to_csv()
        messages.success(request, f"Imported {count} vehicles permanently.")
    except Exception as exc:
        messages.error(request, f"CSV import failed: {exc}")
    return redirect("owner_database")


# ═══════════════════════════════════════════════════════════════════
#  5. Settings (Models, Bike Class Picker, OCR Dropdown, DB Backup)
# ═══════════════════════════════════════════════════════════════════
def settings_view(request):
    cfg = ensure_seeded()

    if request.method == "POST":
        action = request.POST.get("action", "save")

        if action == "autodiscover":
            car_p, bike_p = core.discover_models(MODELS_DIR, "", "")
            cfg.car_model_path = car_p
            cfg.bike_model_path = bike_p
            cfg.save()
            em.invalidate_engine()
            messages.success(request, "Scanned models/ folder and updated paths.")
            return redirect("settings")

        if action == "reset":
            cfg.delete()
            ensure_seeded()
            em.invalidate_engine()
            messages.success(request, "Settings reset to defaults.")
            return redirect("settings")

        # Handle optional .pt uploads
        car_up = request.FILES.get("car_model_file")
        if car_up:
            MODELS_DIR.mkdir(parents=True, exist_ok=True)
            dest = MODELS_DIR / car_up.name
            with open(dest, "wb+") as f:
                for chunk in car_up.chunks():
                    f.write(chunk)
            cfg.car_model_path = str(dest)

        bike_up = request.FILES.get("bike_model_file")
        if bike_up:
            MODELS_DIR.mkdir(parents=True, exist_ok=True)
            dest = MODELS_DIR / bike_up.name
            with open(dest, "wb+") as f:
                for chunk in bike_up.chunks():
                    f.write(chunk)
            cfg.bike_model_path = str(dest)

        manual_car = request.POST.get("car_model_path", "").strip()
        manual_bike = request.POST.get("bike_model_path", "").strip()
        if not car_up and manual_car:
            cfg.car_model_path = manual_car
        if not bike_up:
            cfg.bike_model_path = manual_bike

        cfg.ocr_engine = request.POST.get("ocr_engine", cfg.ocr_engine)
        cfg.qwen_model_id = request.POST.get("qwen_model_id", cfg.qwen_model_id).strip() or "qwen3-vl:2b"

        try:
            cfg.bike_plate_class = int(request.POST.get("bike_plate_class", cfg.bike_plate_class))
            cfg.window_sec = int(request.POST.get("window_sec", cfg.window_sec))
            cfg.fuzzy_threshold = float(request.POST.get("fuzzy_threshold", cfg.fuzzy_threshold))
            cfg.padding = int(request.POST.get("padding", cfg.padding))
            cfg.confidence = float(request.POST.get("confidence", cfg.confidence))
            cfg.imgsz = int(request.POST.get("imgsz", cfg.imgsz))
            cfg.frame_skip = int(request.POST.get("frame_skip", cfg.frame_skip))
            cfg.gate_line_cooldown_sec = int(request.POST.get("gate_line_cooldown_sec", cfg.gate_line_cooldown_sec))
            cfg.max_crops_buffer = int(request.POST.get("max_crops_buffer", cfg.max_crops_buffer))
        except ValueError:
            pass

        # Zone / upload-prompt settings
        cfg.ask_zone_on_upload = bool(request.POST.get("ask_zone_on_upload"))
        pz = request.POST.get("parking_zone", "").strip()
        gl = request.POST.get("gate_line", "").strip()
        if pz:
            cfg.parking_zone = pz
        if gl:
            cfg.gate_line = gl

        cfg.save()
        em.invalidate_engine()
        messages.success(request, "Settings saved. Models will reload automatically on next run.")
        return redirect("settings")

    # Inspect bike model classes if available
    bike_classes = []
    if cfg.bike_model_path and Path(cfg.bike_model_path).exists():
        try:
            cmap = core.get_model_classes(cfg.bike_model_path)
            bike_classes = sorted(cmap.items())
        except Exception:
            bike_classes = []

    try:
        import paddleocr  # noqa: F401
        paddle_installed = True
    except ImportError:
        paddle_installed = False

    cameras = [
        {
            "id": cam.id,
            "name": cam.name,
            "preview_url": f"/media/{cam.preview_image.name}" if cam.preview_image else "",
            "parking_polygon_json": json.dumps(cam.parking_polygon or []),
            "gate_line_json": json.dumps(cam.gate_line or []),
            "has_parking": bool(cam.parking_polygon and len(cam.parking_polygon) >= 3),
            "has_gate_line": bool(cam.gate_line and len(cam.gate_line) == 2),
        }
        for cam in CameraProfile.objects.all().order_by("name")
    ]

    context = {
        "active_nav": "settings",
        "cfg": cfg,
        "cameras": cameras,
        "car_exists": bool(cfg.car_model_path) and Path(cfg.car_model_path).exists(),
        "bike_exists": bool(cfg.bike_model_path) and Path(cfg.bike_model_path).exists(),
        "bike_classes": bike_classes,
        "ocr_choices": SystemSettings.OCR_CHOICES,
        "cuda_available": torch.cuda.is_available(),
        "torch_version": torch.__version__,
        "paddle_installed": paddle_installed,
        "ffmpeg_available": bool(shutil.which("ffmpeg")),
    }
    return render(request, "gate/settings.html", context)


@require_POST
def extract_camera_frame(request):
    """Accept a sample video or frame image, extract Frame 1 JPEG, and return its media URL."""
    up = request.FILES.get("sample_file")
    if not up:
        return JsonResponse({"error": "Please select a video or image file."}, status=400)

    tmp_dir = Path(settings.MEDIA_ROOT) / "previews"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", up.name)
    tmp_src = tmp_dir / f"cam_src_{uuid.uuid4().hex[:8]}_{safe_name}"
    with open(tmp_src, "wb+") as dest:
        for chunk in up.chunks():
            dest.write(chunk)

    dest_rel = f"camera_previews/cam_{uuid.uuid4().hex[:10]}.jpg"
    dims = _extract_frame1_jpeg(tmp_src, dest_rel)
    try:
        tmp_src.unlink()
    except OSError:
        pass

    if dims is None:
        return JsonResponse({"error": "Could not extract Frame 1 from the selected file."}, status=400)

    return JsonResponse({
        "preview_rel": dest_rel,
        "preview_url": f"/media/{dest_rel}",
        "width": dims[0],
        "height": dims[1],
    })


@require_POST
def save_camera_profile(request):
    """Create or update a CameraProfile from the Settings Canvas Drawer."""
    ensure_seeded()
    try:
        payload = json.loads(request.body.decode("utf-8"))
    except Exception:
        return JsonResponse({"error": "Invalid JSON payload."}, status=400)

    cam_id = payload.get("camera_id")
    name = str(payload.get("name", "")).strip()
    if not name:
        return JsonResponse({"error": "Camera Name is required."}, status=400)

    poly = _normalize_coords(payload.get("parking_polygon"))
    line = _normalize_coords(payload.get("gate_line"))
    preview_rel = str(payload.get("preview_rel", "")).strip()

    if cam_id:
        cam = get_object_or_404(CameraProfile, id=int(cam_id))
        if CameraProfile.objects.filter(name=name).exclude(id=cam.id).exists():
            return JsonResponse({"error": f"Camera '{name}' already exists."}, status=400)
        cam.name = name
        cam.parking_polygon = poly if len(poly) >= 3 else []
        cam.gate_line = line if len(line) == 2 else []
        if preview_rel:
            cam.preview_image = preview_rel
        cam.save()
    else:
        cam, _ = CameraProfile.objects.update_or_create(
            name=name,
            defaults={
                "preview_image": preview_rel,
                "parking_polygon": poly if len(poly) >= 3 else [],
                "gate_line": line if len(line) == 2 else [],
            },
        )
    return JsonResponse({"status": "ok", "camera_id": cam.id, "name": cam.name})


@require_POST
def delete_camera_profile(request, camera_id):
    cam = get_object_or_404(CameraProfile, id=camera_id)
    cname = cam.name
    cam.delete()
    messages.success(request, f"Deleted camera profile '{cname}'.")
    return redirect("settings")


def download_db_backup(request):
    db_path = Path(settings.DATABASES["default"]["NAME"])
    if not db_path.exists():
        raise Http404("Database not found.")
    return FileResponse(open(db_path, "rb"), as_attachment=True, filename="alpr_backup_db.sqlite3")


@require_POST
def restore_db_backup(request):
    up_db = request.FILES.get("db_file")
    if not up_db:
        messages.error(request, "Please select a .sqlite3 backup file.")
        return redirect("settings")
    db_path = Path(settings.DATABASES["default"]["NAME"])
    connections.close_all()
    with open(db_path, "wb+") as dest:
        for chunk in up_db.chunks():
            dest.write(chunk)
    sync_owners_to_csv()
    em.invalidate_engine()
    messages.success(request, "Database restored successfully!")
    return redirect("settings")
