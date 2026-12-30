"""
gate/alpr_core.py
=================
College Gate Unified ALPR — Core CV/OCR Engine  (Phase 7)

Key design decisions
────────────────────
1. NO gate-line tripwire.  Any non-parked moving vehicle is logged naturally.
2. Parking ROI = white-line boundary on the left scooter bay.
   Vehicles whose bottom-centre falls INSIDE the ROI are:
     a) Skipped for OCR / GateEntry if stationary >= 10 s (is_parked=True).
     b) Tracked normally if still moving (freshly arrived, not yet parked).
3. ByteTrack (via supervision) gives stable Track IDs across frames so one
   vehicle never creates two DB rows.
4. Best-shot OCR: collect plate crops while the vehicle is tracked; run OCR
   exactly ONCE on the single highest-quality crop (sharpness × area score).
   Qwen3-VL:2b fires as fallback only when PaddleOCR result fails the Indian
   plate regex or confidence < 0.70.
5. FP16 inference on CUDA (half=True) for RTX 2050.
6. All existing features preserved:
   - Vehicle classes: Car/EV-Car/Bike/EV-Bike/Scooter/Rikshaw/E-Rikshaw
   - Registered / Visitor / Blacklisted + single-instance blacklist alerts
   - OCR mode selector (auto/paddle/qwen) from UI dropdown
   - CCTV start-time → wall-clock timestamp mapping
   - 2 GB video upload + H.264 annotated output
   - processing_status / ocr_engine_used / ocr_confidence on GateEntry
"""

import json
import re
import shutil
import subprocess
import logging
import cv2
import numpy as np
import torch
from pathlib import Path
from datetime import datetime
from collections import Counter, defaultdict
from difflib import SequenceMatcher

if not hasattr(np, "sctypes"):
    np.sctypes = {
        "int":     [np.int8, np.int16, np.int32, np.int64],
        "uint":    [np.uint8, np.uint16, np.uint32, np.uint64],
        "float":   [np.float16, np.float32, np.float64],
        "complex": [np.complex64, np.complex128],
        "others":  [bool, object, bytes, str, np.void],
    }


# ── NumPy 2.0 compatibility patch ────────────────────────────────────────────
# np.sctypes was removed in NumPy 2.0.  PaddleOCR and some paddle internals
# still reference it.  Restore it as a plain dict before any paddle import.
if not hasattr(np, "sctypes"):
    np.sctypes = {
        "int":     [np.int8,    np.int16,    np.int32,    np.int64],
        "uint":    [np.uint8,   np.uint16,   np.uint32,   np.uint64],
        "float":   [np.float16, np.float32,  np.float64],
        "complex": [np.complex64, np.complex128],
        "others":  [bool, object, bytes, str, np.void],
    }

try:
    from PIL import Image
except ImportError:
    Image = None

# ── Logger ────────────────────────────────────────────────────────────────────
log = logging.getLogger("alpr_core")
if not log.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter(
        "[%(asctime)s] %(levelname)s alpr_core | %(message)s",
        datefmt="%H:%M:%S",
    ))
    log.addHandler(_h)
    log.setLevel(logging.DEBUG)

# ── Constants ─────────────────────────────────────────────────────────────────
MAX_CROPS_PER_TRACK  = 15
BEST_CROPS_FOR_OCR   = 5
MIN_PLATE_W_PX       = 26
MIN_PLATE_H_PX       = 15
PLATE_MIN_CONF       = 0.25
OCR_AGREEMENT_THRESH = 0.75
QWEN_CONF_TRIGGER    = 0.70

# Strict Indian RTO regex — both standard and BH-series formats
INDIAN_PLATE_RE = re.compile(
    r'^(?:'
    r'(?:AN|AP|AR|AS|BR|CG|CH|DD|DL|DN|GA|GJ|HP|HR|JH|JK|KA|KL|LA|LD|'
    r'MH|ML|MN|MP|MZ|NL|OD|OR|PB|PY|RJ|SK|TN|TR|TS|UK|UP|WB)'
    r'[0-9]{2}[A-Z]{1,3}[0-9]{4}'
    r'|[0-9]{2}BH[0-9]{4}[A-Z]{1,2}'
    r')$'
)

# Two-wheeler brand names / noise words that PaddleOCR reads from emblems above the plate
_BRAND_NOISE = re.compile(
    r'^(?:HONDA|HERO|TVS|BAJAJ|SUZUKI|YAMAHA|ACTIVA|ACCESS|JUPITER|'
    r'ROYAL|ENFIELD|IND|INDIA|HSRP|VAHAN|MH|REGISTRATION)$'
)

# Parking ROI — white-line boundary of the left scooter bay (normalised 0-1).
# Vehicles INSIDE this polygon that are stationary >= 10 s are skipped for OCR.
PARKING_ROI_NORM = [
    (0.00, 0.15),   # top-left  along parking wall
    (0.34, 0.15),   # top-right near left gate pillar
    (0.34, 0.31),   # bottom-right end of white line at gate pillar base
    (0.00, 0.69),   # bottom-left end of white line at left frame edge
]

# How long (seconds) a vehicle must be stationary inside the ROI to be "parked"
PARK_STATIONARY_SEC = 10.0
# Max pixel displacement per frame before a vehicle is considered "moving"
PARK_MOVE_THRESHOLD = 15    # pixels

UNIFIED_CLASS_TO_CATEGORY = {
    1: "Car", 2: "Bike", 3: "Scooter", 4: "Rikshaw", 5: "E-Rikshaw",
}

INDIAN_STATES = {
    "AN","AP","AR","AS","BR","CG","CH","DD","DL","DN","GA","GJ",
    "HP","HR","JH","JK","KA","KL","LA","LD","MH","ML","MN","MP",
    "MZ","NL","OD","OR","PB","PY","RJ","SK","TN","TR","TS","UK",
    "UP","WB",
}
DIGIT_TO_LETTER = {"0":"O","1":"I","2":"Z","3":"J","4":"A","5":"S","6":"G","8":"B"}
LETTER_TO_DIGIT = {
    "O":"0","D":"0","Q":"0","U":"0","I":"1","L":"1",
    "T":"1","Z":"2","A":"4","S":"5","G":"6","B":"8",
}


# ══════════════════════════════════════════════════════════════════════════════
#  OCR noise stripping + strict plate validation
# ══════════════════════════════════════════════════════════════════════════════
_BRAND_TOKENS = (
    "HONDA","HERO","TVS","BAJAJ","SUZUKI","YAMAHA","ACTIVA",
    "ACCESS","JUPITER","ROYALENFIELD","ROYAL","ENFIELD",
    "IND","INDIA","HSRP","VAHAN","REGISTRATION",
)

def strip_ocr_noise(raw: str) -> str:
    """
    Remove vehicle brand names and noise tokens that appear on emblems
    above/below Indian number plates (HONDA, HERO, IND, etc.) before
    regex validation.  E.g. 'HONDAGJ01AB1234' → 'GJ01AB1234'.
    """
    text = re.sub(r"[^A-Z0-9]", "", str(raw).upper())
    for brand in _BRAND_TOKENS:
        if text.startswith(brand):
            text = text[len(brand):]
        if text.endswith(brand):
            text = text[:-len(brand)]
    return text


def is_valid_indian_plate(text: str) -> bool:
    """Return True if text matches strict Indian RTO plate format."""
    return bool(text and INDIAN_PLATE_RE.match(text))


# ══════════════════════════════════════════════════════════════════════════════
#  Zone geometry
# ══════════════════════════════════════════════════════════════════════════════
def parse_zone_json(raw, label: str):
    """Parse list or JSON '[[x,y],...]' normalised coords → list of (float,float)."""
    if raw is None:
        return []
    if isinstance(raw, (list, tuple)):
        try:
            result = [(float(p[0]), float(p[1])) for p in raw if isinstance(p, (list, tuple)) and len(p) >= 2]
            log.debug("parse_zone_json [%s] | %d pts (list)", label, len(result))
            return result
        except Exception as e:
            log.warning("parse_zone_json [%s] | bad list: %s", label, e)
            return []
    raw_str = str(raw or "").strip()
    if not raw_str:
        return []
    try:
        pts = json.loads(raw_str)
        if not isinstance(pts, list):
            return []
        result = [(float(p[0]), float(p[1])) for p in pts if isinstance(p, (list, tuple)) and len(p) >= 2]
        log.debug("parse_zone_json [%s] | %d pts", label, len(result))
        return result
    except Exception as e:
        log.warning("parse_zone_json [%s] | bad JSON: %s", label, e)
        return []


def build_parking_roi_px(frame_w: int, frame_h: int, norm_pts=None, use_default: bool = True):
    """
    Convert normalised polygon coords to pixel-space numpy array
    suitable for cv2.pointPolygonTest.
    If use_default is False and norm_pts is empty/None, returns None (full frame).
    """
    pts = norm_pts if norm_pts else (PARKING_ROI_NORM if use_default else None)
    if not pts or len(pts) < 3:
        return None
    return np.array(
        [(int(x * frame_w), int(y * frame_h)) for x, y in pts],
        dtype=np.int32,
    )


def point_in_roi(cx_px: float, cy_px: float, roi_px: np.ndarray) -> bool:
    """True if pixel point (cx, cy) is inside the polygon."""
    if roi_px is None or len(roi_px) < 3:
        return False
    return cv2.pointPolygonTest(roi_px, (float(cx_px), float(cy_px)), False) >= 0


# ══════════════════════════════════════════════════════════════════════════════
#  EV / green-plate helpers
# ══════════════════════════════════════════════════════════════════════════════
def is_ev_green_plate(plate_bgr) -> bool:
    if plate_bgr is None or plate_bgr.size == 0:
        return False
    h, w = plate_bgr.shape[:2]
    if h < 8 or w < 16:
        return False
    # Crop inner 80% to exclude outer padding / bumper background
    y0, y1 = int(h * 0.10), max(int(h * 0.90), int(h * 0.10) + 1)
    x0, x1 = int(w * 0.10), max(int(w * 0.90), int(w * 0.10) + 1)
    roi = plate_bgr[y0:y1, x0:x1]
    if roi.size == 0:
        roi = plate_bgr

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = cv2.split(hsv)
    hsv_green = (h_ch >= 32) & (h_ch <= 92) & (s_ch >= 38) & (v_ch >= 35)

    # Also catch shaded/muted green plates where G channel clearly dominates R and B
    b_ch, g_ch, r_ch = cv2.split(roi.astype(np.int16))
    dom_green = (g_ch - r_ch >= 14) & (g_ch - b_ch >= 10) & (g_ch >= 45)

    green_ratio = float((hsv_green | dom_green).mean())
    return green_ratio >= 0.18


def apply_ev_plate_upgrade(base_category, plate_bgr):
    cat = str(base_category or "Car").strip()
    if is_ev_green_plate(plate_bgr):
        if cat == "Car":
            return "EV-Car"
        if cat in ("Bike", "Scooter", "Two-Wheeler"):
            return "EV-Bike"
        if cat == "Rikshaw":
            return "E-Rikshaw"
        if not cat.startswith(("EV-", "E-")):
            return f"EV-{cat}"
    return cat


# ══════════════════════════════════════════════════════════════════════════════
#  Best-shot quality score  (sharpness × area, as requested)
# ══════════════════════════════════════════════════════════════════════════════
def score_crop_quality(crop_bgr, yolo_conf: float = 1.0) -> float:
    """
    Returns a quality score for OCR best-shot selection.
    Formula: (sharpness + floor) * area * brightness_factor * conf_weight
    The floor (1.0) ensures area still differentiates equal-sharpness crops.
    """
    if crop_bgr is None or crop_bgr.size == 0:
        return 0.0
    gray      = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    area      = float(gray.shape[0] * gray.shape[1])
    # floor=1.0 so area still differentiates when sharpness is near-zero
    base      = (sharpness + 1.0) * area
    mean_b    = float(gray.mean())
    penalty   = 0.5 if (mean_b < 40 or mean_b > 220) else \
                0.8 if (mean_b < 60 or mean_b > 200) else 1.0
    return base * penalty * (0.5 + 0.5 * float(yolo_conf))


# ══════════════════════════════════════════════════════════════════════════════
#  Model discovery
# ══════════════════════════════════════════════════════════════════════════════
def resolve_ocr_engine(choice="auto"):
    choice = str(choice or "auto").lower()
    if choice in ("paddle", "qwen"):
        return choice
    return "qwen" if torch.cuda.is_available() else "paddle"


def get_model_classes(model_path):
    from ultralytics import YOLO
    return dict(YOLO(str(model_path)).names)


def discover_models(models_dir, current_car="", current_bike=""):
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    pt_files  = sorted(models_dir.glob("*.pt"))
    car_path  = str(current_car  or "").strip()
    bike_path = str(current_bike or "").strip()
    if car_path  and not Path(car_path).exists():  car_path  = ""
    if bike_path and not Path(bike_path).exists(): bike_path = ""
    remaining = [p for p in pt_files if str(p) not in (car_path, bike_path)]
    if not car_path and remaining:
        cands    = [p for p in remaining if any(k in p.name.lower() for k in ("plate","car","alpr","best","unified"))]
        car_path = str(cands[0] if cands else remaining[0])
        remaining = [p for p in remaining if str(p) != car_path]
    if not bike_path and remaining:
        cands     = [p for p in remaining if any(k in p.name.lower() for k in ("best","bike","two","moto"))]
        # Prefer best.pt (motorcycle + license-plates) over generic nano plate model when available
        exact_best = [p for p in cands if p.name.lower() == "best.pt"]
        bike_path = str(exact_best[0] if exact_best else (cands[0] if cands else remaining[0]))
    return car_path, bike_path


# ══════════════════════════════════════════════════════════════════════════════
#  Indian plate normalisation
# ══════════════════════════════════════════════════════════════════════════════
def clean_plate_text(text):
    text = re.sub(r"[^A-Z0-9]", "", str(text).upper())
    return text if 6 <= len(text) <= 14 else ""


def _fix_state(c0, c1):
    if c0 + c1 in ("65","60","63","6J","CJ","BJ","GU","FJ","QJ","G5","G3","GI","G1","0J","SJ","8J"):
        return "G", "J"
    return DIGIT_TO_LETTER.get(c0, c0), DIGIT_TO_LETTER.get(c1, c1)


def _fix_10(s):
    if len(s) != 10: return ""
    if s[2:4] == "BH":
        c = list(s)
        for i in [0,1,4,5,6,7]: c[i] = LETTER_TO_DIGIT.get(c[i], c[i])
        for i in [8,9]:          c[i] = DIGIT_TO_LETTER.get(c[i], c[i])
        fixed = "".join(c)
        if re.match(r"^[0-9]{2}BH[0-9]{4}[A-Z]{2}$", fixed): return fixed
    c = list(s)
    c[0], c[1] = _fix_state(c[0], c[1])
    for i in [4,5]:          c[i] = DIGIT_TO_LETTER.get(c[i], c[i])
    for i in [2,3,6,7,8,9]: c[i] = LETTER_TO_DIGIT.get(c[i], c[i])
    fixed = "".join(c)
    if re.match(r"^[A-Z]{2}[0-9]{2}[A-Z]{2}[0-9]{4}$", fixed) and fixed[:2] in INDIAN_STATES:
        return fixed
    return ""


def _fix_9(s):
    if len(s) != 9: return ""
    if s[3].isalpha() and s[4].isalpha():
        c2 = list(s)
        c2[0], c2[1] = _fix_state(c2[0], c2[1])
        c2[2] = LETTER_TO_DIGIT.get(c2[2], c2[2])
        for i in [3,4]: c2[i] = DIGIT_TO_LETTER.get(c2[i], c2[i])
        for i in [5,6,7,8]: c2[i] = LETTER_TO_DIGIT.get(c2[i], c2[i])
        fixed2 = "".join(c2)
        if re.match(r"^[A-Z]{2}[0-9]{1}[A-Z]{2}[0-9]{4}$", fixed2) and fixed2[:2] in INDIAN_STATES:
            return fixed2[:2] + "0" + fixed2[2:]
    c = list(s)
    c[0], c[1] = _fix_state(c[0], c[1])
    c[4] = DIGIT_TO_LETTER.get(c[4], c[4])
    for i in [2,3,5,6,7,8]: c[i] = LETTER_TO_DIGIT.get(c[i], c[i])
    fixed = "".join(c)
    if re.match(r"^[A-Z]{2}[0-9]{2}[A-Z]{1}[0-9]{4}$", fixed) and fixed[:2] in INDIAN_STATES:
        return fixed
    return ""


def normalize_indian_plate(raw_text, owner_lookup=None, allow_fallback=True):
    text = re.sub(r"[^A-Z0-9]", "", str(raw_text).upper())
    if len(text) < 6: return ""
    candidates = []
    max_trim_l = min(3, max(0, len(text) - 8))
    for trim_l in range(max_trim_l + 1):
        max_trim_r = min(2, max(0, len(text) - trim_l - 8))
        for trim_r in range(max_trim_r + 1):
            sub = text[trim_l: len(text) - trim_r if trim_r else len(text)]
            if len(sub) in (9, 10):
                candidates.append((trim_l + trim_r, sub))
            elif len(sub) in (11, 12, 13):
                for d1 in range(2, len(sub) - 4):
                    s1 = sub[:d1] + sub[d1+1:]
                    if len(s1) in (9, 10):
                        candidates.append((trim_l + trim_r + 2, s1))
                    elif len(s1) in (11, 12):
                        for d2 in range(d1, len(s1) - 4):
                            s2 = s1[:d2] + s1[d2+1:]
                            if len(s2) in (9, 10):
                                candidates.append((trim_l + trim_r + 4, s2))
    valid, seen = [], set()
    for cost, cand in candidates:
        res = _fix_10(cand) or _fix_9(cand)
        if res and res not in seen:
            seen.add(res)
            bonus = -10 if (owner_lookup and res in owner_lookup) else 0
            valid.append((cost + bonus, res))
    if valid:
        return sorted(valid, key=lambda x: x[0])[0][1]
    if allow_fallback and 6 <= len(text) <= 11:
        if sum(c.isalpha() for c in text) >= 2 and sum(c.isdigit() for c in text) >= 3:
            return text
    return ""


# ══════════════════════════════════════════════════════════════════════════════
#  OCR helpers
# ══════════════════════════════════════════════════════════════════════════════
def vote_best_plate(plates):
    if not plates: return ""
    valid_rto = [p for p in plates if is_valid_indian_plate(p)]
    pool = valid_rto if valid_rto else plates
    tl = Counter(len(p) for p in pool).most_common(1)[0][0]
    sl = [p for p in pool if len(p) == tl]
    return "".join(Counter(p[i] for p in sl).most_common(1)[0][0] for i in range(tl))


def _ocr_results_agree(results):
    if not results: return "", 0.0, False
    texts = [r[0] for r in results if r[0]]
    confs = [r[1] for r in results if r[0]]
    if not texts: return "", 0.0, False
    valid_pairs = [(t, c) for t, c in zip(texts, confs) if is_valid_indian_plate(t)]
    if valid_pairs:
        v_texts = [p[0] for p in valid_pairs]
        v_confs = [p[1] for p in valid_pairs]
        voted = vote_best_plate(v_texts)
        avg_conf = sum(v_confs) / len(v_confs)
        agreements = sum(1 for t in v_texts if SequenceMatcher(None, voted, t).ratio() >= OCR_AGREEMENT_THRESH)
        return voted, avg_conf, (len(valid_pairs) >= 2 and agreements >= 2) or (len(texts) == 1)
    voted = vote_best_plate(texts)
    avg_conf = sum(confs) / len(confs) if confs else 0.0
    agreements = sum(1 for t in texts if SequenceMatcher(None, voted, t).ratio() >= OCR_AGREEMENT_THRESH)
    return voted, avg_conf, agreements >= max(1, len(texts) // 2)


# ══════════════════════════════════════════════════════════════════════════════
#  Time helpers
# ══════════════════════════════════════════════════════════════════════════════
def parse_clock_seconds(t_str):
    raw = str(t_str or "").strip()
    if not raw: return 0
    parts = [p.strip() for p in raw.split(":") if p.strip()]
    try:
        nums = [int(float(x)) for x in parts]
        if len(nums) == 3: return max(0, nums[0]*3600 + nums[1]*60 + nums[2])
        if len(nums) == 2: return max(0, nums[0]*3600 + nums[1]*60)
        if len(nums) == 1: return max(0, nums[0]*3600)
    except Exception:
        pass
    return 0


def format_clock_time(total_seconds):
    secs = int(max(0, round(total_seconds))) % 86400
    hrs, rem = divmod(secs, 3600)
    mins, s  = divmod(rem, 60)
    return f"{hrs:02d}:{mins:02d}:{s:02d}"


def time_to_seconds(t_str):
    parts = str(t_str).split(":")
    try:
        return sum(int(float(x)) * (60 ** (len(parts)-1-i)) for i, x in enumerate(parts))
    except Exception:
        return 0


def format_duration(seconds):
    seconds = max(0, int(seconds))
    hrs, rem   = divmod(seconds, 3600)
    mins, secs = divmod(rem, 60)
    if hrs  > 0: return f"{hrs}h {mins}m"
    if mins > 0: return f"{mins}m {secs}s"
    return f"{secs}s"


# ══════════════════════════════════════════════════════════════════════════════
#  Registry lookup
# ══════════════════════════════════════════════════════════════════════════════
def lookup_plate_info(plate, owner_lookup, threshold=0.90):
    default = {"owner_name":"Visitor","category":"Visitor","vehicle_type":"",
               "role":"Visitor","department":"","phone":""}
    if not plate or not owner_lookup: return default
    rec = owner_lookup.get(plate)
    if rec is None:
        best = 0.0
        for db_p, db_r in owner_lookup.items():
            r = SequenceMatcher(None, plate, db_p).ratio()
            if r >= threshold and r > best:
                best, rec = r, db_r
    if rec is None: return default
    cat = "Blacklisted" if str(rec.get("status","")).lower() == "blacklisted" else "Registered"
    return {"owner_name":rec.get("owner_name","Registered"), "category":cat,
            "vehicle_type":rec.get("vehicle_type",""), "role":rec.get("role",""),
            "department":rec.get("department",""), "phone":rec.get("phone","")}


# ══════════════════════════════════════════════════════════════════════════════
#  Clustering (post-processing — unchanged from Phase 1-6)
# ══════════════════════════════════════════════════════════════════════════════
def cluster_and_clean(raw_rows, window_sec=45, fuzzy_threshold=0.90, owner_lookup=None):
    if owner_lookup is None: owner_lookup = {}
    enriched = []
    for r in raw_rows:
        plate = r.get("plate", "")
        clean = plate if str(r.get("processing_status","RECOGNIZED")) == "OCR_FAILED" \
                else normalize_indian_plate(plate, owner_lookup=owner_lookup, allow_fallback=True)
        if clean:
            enriched.append({**r, "clean_plate": clean,
                              "seconds": time_to_seconds(r.get("time","00:00:00"))})
        else:
            log.warning("cluster_and_clean | skipped — cannot normalise '%s'", plate)
    if not enriched: return []

    clusters = []
    for row in enriched:
        plate, secs = row["clean_plate"], row["seconds"]
        matched = False
        for cl in reversed(clusters):
            same = (str(cl.get("clip","")).split("_part_")[0] ==
                    str(row.get("clip","")).split("_part_")[0])
            if same and abs(secs - cl["last_secs"]) <= window_sec:
                if any(SequenceMatcher(None, plate, p).ratio() >= 0.70 for p in cl["plates"]):
                    cl["plates"].append(plate)
                    cl["vtypes"].append(row.get("vehicle_type","Car"))
                    cl["statuses"].append(row.get("processing_status","RECOGNIZED"))
                    cl["ocr_confs"].append(float(row.get("ocr_confidence",0.0)))
                    if row.get("crop_rel_path"): cl["crop_rel_path"] = row["crop_rel_path"]
                    cl["last_secs"] = secs
                    matched = True
                    break
        if not matched:
            clusters.append({
                "time": row["time"], "last_secs": secs,
                "plates": [plate], "vtypes": [row.get("vehicle_type","Car")],
                "statuses": [row.get("processing_status","RECOGNIZED")],
                "ocr_confs": [float(row.get("ocr_confidence",0.0))],
                "clip": row.get("clip",""), "crop_rel_path": row.get("crop_rel_path",""),
                "ocr_engine_used": row.get("ocr_engine_used",""),
            })

    today = datetime.now().strftime("%Y-%m-%d")
    sp    = {"RECOGNIZED":0,"LOW_CONFIDENCE":1,"OCR_FAILED":2,"PENDING_VERIFICATION":3}
    out   = []
    for cl in clusters:
        pclean = [p for p in cl["plates"] if p]
        if not pclean: continue
        fp   = vote_best_plate(pclean)
        info = lookup_plate_info(fp, owner_lookup, fuzzy_threshold)
        dv   = Counter(cl["vtypes"]).most_common(1)[0][0]
        if "EV-Car"    in cl["vtypes"]: dv = "EV-Car"
        elif "EV-Bike" in cl["vtypes"]: dv = "EV-Bike"
        elif "E-Rikshaw" in cl["vtypes"] and dv == "Rikshaw": dv = "E-Rikshaw"
        out.append({
            "date":             today,
            "time":             cl["time"],
            "plate":            fp,
            "vehicle_type":     info["vehicle_type"] or dv or "Car",
            "owner_name":       info["owner_name"],
            "category":         info["category"],
            "reads_merged":     len(cl["plates"]),
            "clip":             cl["clip"],
            "crop_rel_path":    cl["crop_rel_path"],
            "processing_status":max(cl["statuses"], key=lambda s: sp.get(s,1)),
            "ocr_engine_used":  cl.get("ocr_engine_used",""),
            "ocr_confidence":   round(sum(cl["ocr_confs"]) / max(len(cl["ocr_confs"]),1), 4),
        })
    return out


def extract_unique_blacklist_alerts(clean_rows):
    seen, alerts = set(), []
    for r in clean_rows:
        if r.get("category") == "Blacklisted" and r["plate"] not in seen:
            seen.add(r["plate"])
            alerts.append({"plate":r["plate"], "owner_name":r.get("owner_name","Blacklisted"),
                           "time":r.get("time",""), "vehicle_type":r.get("vehicle_type","Car")})
    return alerts


# ══════════════════════════════════════════════════════════════════════════════
#  H.264 transcode
# ══════════════════════════════════════════════════════════════════════════════
def transcode_to_h264(raw_path, final_path):
    raw_path, final_path = Path(raw_path), Path(final_path)
    try:
        import av
        cap = cv2.VideoCapture(str(raw_path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        we, he = w - w%2, h - h%2
        if we > 0 and he > 0:
            cont = av.open(str(final_path), mode="w", options={"movflags":"faststart"})
            st   = cont.add_stream("libx264", rate=int(round(fps)) or 25)
            st.width, st.height, st.pix_fmt = we, he, "yuv420p"
            st.options = {"crf":"23", "preset":"fast"}
            while True:
                ret, fr = cap.read()
                if not ret: break
                if fr.shape[1] != we or fr.shape[0] != he: fr = fr[:he, :we]
                for pkt in st.encode(av.VideoFrame.from_ndarray(fr, format="bgr24")):
                    cont.mux(pkt)
            for pkt in st.encode(): cont.mux(pkt)
            cont.close(); cap.release()
            if final_path.exists() and final_path.stat().st_size > 0:
                try: raw_path.unlink()
                except OSError: pass
                return final_path
    except Exception:
        pass
    ff = shutil.which("ffmpeg")
    if ff:
        cmd = [ff,"-y","-i",str(raw_path),"-vcodec","libx264","-preset","fast",
               "-crf","23","-pix_fmt","yuv420p","-movflags","+faststart","-an",str(final_path)]
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if r.returncode == 0 and final_path.exists() and final_path.stat().st_size > 0:
            try: raw_path.unlink()
            except OSError: pass
            return final_path
    if raw_path.exists():
        shutil.move(str(raw_path), str(final_path))
    return final_path


# ══════════════════════════════════════════════════════════════════════════════
#  Velocity-Aware Plate Tracker (handles fast moving small two-wheeler plates)
# ══════════════════════════════════════════════════════════════════════════════
class PlateTracker:
    """
    Lightweight velocity-aware centroid + IoU plate tracker.

    Standard IoU-only trackers (e.g. ByteTrack with small 35x30 plate boxes
    under frame_skip=2) fail when a fast scooter moves > 35 px between frames
    (IoU == 0.0).  PlateTracker predicts each track's next position using its
    smoothed velocity and associates via IoU OR normalized center distance.
    """

    def __init__(self, max_lost_frames=45):
        self.next_id = 1
        self.tracks = {}
        self.max_lost_frames = max_lost_frames

    def reset(self):
        self.next_id = 1
        self.tracks.clear()

    @staticmethod
    def _iou(b1, b2):
        x1, y1 = max(b1[0], b2[0]), max(b1[1], b2[1])
        x2, y2 = min(b1[2], b2[2]), min(b1[3], b2[3])
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        a1 = max(1, (b1[2] - b1[0]) * (b1[3] - b1[1]))
        a2 = max(1, (b2[2] - b2[0]) * (b2[3] - b2[1]))
        return inter / float(a1 + a2 - inter + 1e-6)

    def update(self, detections, frame_index):
        for tid in list(self.tracks):
            if frame_index - self.tracks[tid]["last_frame"] > self.max_lost_frames:
                del self.tracks[tid]

        if not detections:
            return []

        pairs = []
        for di, (box, conf) in enumerate(detections):
            dcx = (box[0] + box[2]) * 0.5
            dcy = (box[1] + box[3]) * 0.5
            dw = box[2] - box[0]
            dh = box[3] - box[1]
            for tid, tr in self.tracks.items():
                dt = max(1, frame_index - tr["last_frame"])
                pcx = tr["cx"] + tr["vx"] * min(dt, 6)
                pcy = tr["cy"] + tr["vy"] * min(dt, 6)
                dist = ((dcx - pcx) ** 2 + (dcy - pcy) ** 2) ** 0.5
                box_iou = self._iou(box, tr["box"])
                max_dist = min(
                    220.0,
                    max(85.0, 2.4 * max(dw, dh, tr["w"], tr["h"])) * (1.0 + 0.15 * min(dt, 10)),
                )
                if box_iou >= 0.10 or dist <= max_dist:
                    cost = dist - box_iou * 100.0
                    pairs.append((cost, di, tid))

        pairs.sort(key=lambda x: x[0])
        used_d, used_t = set(), set()
        results = [None] * len(detections)

        for _, di, tid in pairs:
            if di in used_d or tid in used_t:
                continue
            used_d.add(di)
            used_t.add(tid)
            box, conf = detections[di]
            dcx = (box[0] + box[2]) * 0.5
            dcy = (box[1] + box[3]) * 0.5
            dw = box[2] - box[0]
            dh = box[3] - box[1]
            tr = self.tracks[tid]
            dt = max(1, frame_index - tr["last_frame"])
            inst_vx = (dcx - tr["cx"]) / dt
            inst_vy = (dcy - tr["cy"]) / dt
            tr["vx"] = 0.6 * tr["vx"] + 0.4 * inst_vx
            tr["vy"] = 0.6 * tr["vy"] + 0.4 * inst_vy
            tr["cx"], tr["cy"] = dcx, dcy
            tr["w"], tr["h"] = dw, dh
            tr["box"] = box
            tr["last_frame"] = frame_index
            results[di] = (tid, box, conf)

        for di, (box, conf) in enumerate(detections):
            if di not in used_d:
                tid = self.next_id
                self.next_id += 1
                dcx = (box[0] + box[2]) * 0.5
                dcy = (box[1] + box[3]) * 0.5
                self.tracks[tid] = {
                    "cx": dcx, "cy": dcy, "vx": 0.0, "vy": 0.0,
                    "w": box[2] - box[0], "h": box[3] - box[1],
                    "box": box, "last_frame": frame_index,
                }
                results[di] = (tid, box, conf)

        return results


# ══════════════════════════════════════════════════════════════════════════════
#  ALPR Engine
# ══════════════════════════════════════════════════════════════════════════════
class ALPREngine:
    """
    Unified YOLO11s + Bike Plate Detector + PlateTracker + PaddleOCR / Qwen3-VL:2b
    """

    def __init__(self, car_model_path, bike_model_path=None,
                 ocr_engine="auto", qwen_model_id="qwen3-vl:2b"):
        from ultralytics import YOLO

        self.device        = "cuda" if torch.cuda.is_available() else "cpu"
        self.detector      = YOLO(str(car_model_path))
        self.detector_bike = YOLO(str(bike_model_path)) if bike_model_path else None
        self.ocr_engine    = resolve_ocr_engine(ocr_engine)
        self.paddle_ocr    = None
        self._ollama_model = None
        self._ollama_available = False

        self.tracker = PlateTracker(max_lost_frames=45)

        log.info("ALPREngine | device=%s  ocr=%s  bike_det=%s",
                 self.device, self.ocr_engine, bool(self.detector_bike))

        if self.ocr_engine == "paddle":
            self._init_paddle()
        else:
            self._init_qwen(qwen_model_id)
            try:
                self._init_paddle()
                log.info("ALPREngine | PaddleOCR loaded as Qwen fallback")
            except Exception as e:
                log.warning("ALPREngine | PaddleOCR unavailable: %s", e)

    # ── Init ──────────────────────────────────────────────────────────────
    def _init_paddle(self):
        try:
            import paddle
            from paddleocr import PaddleOCR
        except ImportError as exc:
            raise ImportError("PaddleOCR not installed.") from exc
        gpu = bool(torch.cuda.is_available() and paddle.device.is_compiled_with_cuda())
        log.info("_init_paddle | gpu=%s", gpu)
        try:
            self.paddle_ocr = PaddleOCR(use_angle_cls=True, lang="en", use_gpu=gpu,
                                         det_db_thresh=0.2, det_db_box_thresh=0.3,
                                         det_db_unclip_ratio=1.8, show_log=False)
        except Exception:
            try:
                self.paddle_ocr = PaddleOCR(use_textline_orientation=True, lang="en",
                                             device="gpu" if gpu else "cpu",
                                             text_det_thresh=0.2, text_det_box_thresh=0.3,
                                             text_det_unclip_ratio=1.8, text_rec_score_thresh=0.3)
            except Exception:
                self.paddle_ocr = PaddleOCR(lang="en")

    def _init_qwen(self, qwen_model_id):
        import urllib.request
        raw = str(qwen_model_id or "").strip()
        self._ollama_model = raw if ":" in raw else "qwen3-vl:2b"
        log.info("_init_qwen | model=%s", self._ollama_model)
        try:
            urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=3)
            self._ollama_available = True
            log.info("_init_qwen | Ollama reachable ✓")
        except Exception as exc:
            self._ollama_available = False
            log.warning("_init_qwen | Ollama not reachable (%s) — PaddleOCR only", exc)

    # ── Detection ─────────────────────────────────────────────────────────
    @staticmethod
    def _compute_iou(b1, b2):
        x1,y1=max(b1[0],b2[0]),max(b1[1],b2[1]); x2,y2=min(b1[2],b2[2]),min(b1[3],b2[3])
        inter=max(0,x2-x1)*max(0,y2-y1)
        return inter/float((b1[2]-b1[0])*(b1[3]-b1[1])+(b2[2]-b2[0])*(b2[3]-b2[1])-inter+1e-6)

    @staticmethod
    def _containment(b1, b2):
        x1, y1 = max(b1[0], b2[0]), max(b1[1], b2[1])
        x2, y2 = min(b1[2], b2[2]), min(b1[3], b2[3])
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        a1 = max(1, (b1[2] - b1[0]) * (b1[3] - b1[1]))
        a2 = max(1, (b2[2] - b2[0]) * (b2[3] - b2[1]))
        return inter / float(min(a1, a2))

    def _run_yolo(self, frame, conf, imgsz, bike_plate_class=-1):
        """
        Run primary unified YOLO detector and optional secondary bike-plate detector.
        Class names are read DYNAMICALLY from model.names.
        Returns:
          plate_detections : list of (box, conf) after IoU/containment NMS
          vehicle_boxes    : list of (box, category_str, conf)
        """
        use_half = (self.device == "cuda")
        fh, fw = frame.shape[:2]
        plate_conf_floor = max(PLATE_MIN_CONF, float(conf))
        det_conf = min(float(conf), plate_conf_floor)

        raw_plates, veh_boxes = [], []

        def _accept_plate(box, box_conf):
            bw, bh = box[2] - box[0], box[3] - box[1]
            # Ignore tiny far-background road specks above the gate opening
            if fh > 0 and (box[3] / float(fh)) < 0.12 and bw < 32:
                return False
            # Slightly lower confidence floor (0.20) for larger, well-formed plates (>=36x22)
            req_conf = max(0.20, float(conf)) if (bw >= 36 and bh >= 22) else plate_conf_floor
            if (box_conf >= req_conf
                    and bw >= MIN_PLATE_W_PX and bh >= MIN_PLATE_H_PX
                    and bw > bh * 0.72 and bw < bh * 4.5):
                return True
            log.debug("plate_filter | SKIP conf=%.2f bw=%d bh=%d", box_conf, bw, bh)
            return False

        # 1. Primary detector (unified 6-class or car plate model)
        res = self.detector.predict(
            source=frame, conf=det_conf, imgsz=imgsz, verbose=False, half=use_half
        )[0]
        names = self.detector.names

        for b in res.boxes:
            cls_id   = int(b.cls[0].item())
            box      = list(map(int, b.xyxy[0].tolist()))
            box_conf = float(b.conf[0].item())
            cls_name = str(names.get(cls_id, "")).lower()

            if "plate" in cls_name or cls_id == 0:
                if _accept_plate(box, box_conf):
                    raw_plates.append((box, box_conf))
            elif cls_id > 0 and cls_name and box_conf >= 0.25:
                display = "-".join(w.capitalize() for w in cls_name.split("-"))
                veh_boxes.append((box, display, box_conf))

        # 2. Secondary bike-plate detector (e.g. best.pt with license-plates + motorcycle)
        if self.detector_bike is not None:
            bres = self.detector_bike.predict(
                source=frame, conf=det_conf, imgsz=imgsz, verbose=False, half=use_half
            )[0]
            bnames = self.detector_bike.names
            for b in bres.boxes:
                cls_id   = int(b.cls[0].item())
                box      = list(map(int, b.xyxy[0].tolist()))
                box_conf = float(b.conf[0].item())
                cls_name = str(bnames.get(cls_id, "")).lower()

                is_plate = (
                    (bike_plate_class >= 0 and cls_id == bike_plate_class)
                    or (bike_plate_class < 0 and ("plate" in cls_name or len(bnames) == 1))
                )
                if is_plate:
                    if _accept_plate(box, box_conf):
                        raw_plates.append((box, box_conf))
                elif "motor" in cls_name or "bike" in cls_name:
                    if box_conf >= 0.30:
                        veh_boxes.append((box, "Bike", box_conf))
                elif "scooter" in cls_name and box_conf >= 0.30:
                    veh_boxes.append((box, "Scooter", box_conf))

        # Merge duplicate plate detections across both detectors
        raw_plates.sort(key=lambda x: x[1], reverse=True)
        plate_dets = []
        for box, box_conf in raw_plates:
            if any(
                self._compute_iou(box, kept_box) >= 0.40
                or self._containment(box, kept_box) >= 0.55
                for kept_box, _ in plate_dets
            ):
                continue
            plate_dets.append((box, box_conf))

        return plate_dets, veh_boxes

    def _match_plate_to_vehicle(self, pbox, veh_boxes):
        """Return vehicle category for a plate box."""
        px1,py1,px2,py2 = pbox
        pa = max(1.0, float((px2-px1)*(py2-py1)))
        pcx,pcy = (px1+px2)*0.5, (py1+py2)*0.5
        best_cat, best_sc = "Car", 0.0
        for vb,vc,vc_ in veh_boxes:
            vx1,vy1,vx2,vy2 = vb
            ix1,iy1=max(px1,vx1),max(py1,vy1); ix2,iy2=min(px2,vx2),min(py2,vy2)
            cont = max(0.0,float(ix2-ix1))*max(0.0,float(iy2-iy1))/pa
            ci   = (vx1<=pcx<=vx2) and (vy1<=pcy<=vy2)
            if cont >= 0.35 or ci:
                sc = cont*2.0+(1.0 if ci else 0.0)+0.15*vc_-float((vx2-vx1)*(vy2-vy1))*1e-8
                if sc > best_sc: best_sc, best_cat = sc, vc
        return best_cat

    # ── OCR ───────────────────────────────────────────────────────────────
    def _paddle_infer_image(self, img_bgr):
        """Run PaddleOCR on one preprocessed crop and return (text, avg_conf)."""
        try:
            if hasattr(self.paddle_ocr, "predict"):
                result = self.paddle_ocr.predict(img_bgr)
            else:
                try:    result = self.paddle_ocr.ocr(img_bgr, cls=True)
                except: result = self.paddle_ocr.ocr(img_bgr)
        except Exception as e:
            log.warning("_read_plate_paddle | error: %s", e)
            return "", 0.0
        if not result or not result[0]:
            return "", 0.0

        img_w = img_bgr.shape[1]
        boxes, cfs = [], []
        first = result[0]
        if hasattr(first, "get") and "rec_texts" in first:
            texts  = first.get("rec_texts") or []
            scores = first.get("rec_scores") or []
            polys  = first.get("rec_polys") or first.get("dt_polys") or []
            for idx, txt in enumerate(texts):
                cf = float(scores[idx]) if idx < len(scores) else 0.5
                if idx < len(polys) and len(polys[idx]) > 0:
                    pts = polys[idx]
                    xs = [float(p[0]) for p in pts]
                    ys = [float(p[1]) for p in pts]
                    xl, xr, y_min, y_max = min(xs), max(xs), min(ys), max(ys)
                    if len(texts) >= 2 and xr < img_w * 0.18 and (xr - xl) < img_w * 0.05:
                        continue
                else:
                    y_min, y_max, xl = float(idx * 30), float(idx * 30 + 20), 0.0
                boxes.append((0.5 * (y_min + y_max), max(8.0, y_max - y_min), xl, str(txt)))
                cfs.append(cf)
        elif isinstance(first, (list, tuple)):
            for item in first:
                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    pts, ti = item[0], item[1]
                    txt = ti[0] if isinstance(ti, (list, tuple)) else str(ti)
                    cf  = float(ti[1]) if isinstance(ti, (list, tuple)) and len(ti) > 1 else 0.5
                    xs  = [float(p[0]) for p in pts]
                    ys  = [float(p[1]) for p in pts]
                    xl, xr, y_min, y_max = min(xs), max(xs), min(ys), max(ys)
                    if len(first) >= 2 and xr < img_w * 0.18 and (xr - xl) < img_w * 0.05:
                        continue
                    boxes.append((0.5 * (y_min + y_max), max(8.0, y_max - y_min), xl, txt))
                    cfs.append(cf)

        if not boxes:
            return "", 0.0

        # Group boxes by text row before sorting left-to-right (handles tilted plates)
        boxes.sort(key=lambda b: b[0])
        rows = [[boxes[0]]]
        for b in boxes[1:]:
            prev = rows[-1][-1]
            if abs(b[0] - prev[0]) <= 0.45 * max(prev[1], b[1]):
                rows[-1].append(b)
            else:
                rows.append([b])
        ordered = []
        for r in rows:
            r.sort(key=lambda b: b[2])
            ordered.extend(r)

        raw = clean_plate_text("".join(b[3] for b in ordered))
        avg_cf = sum(cfs) / len(cfs) if cfs else 0.5
        log.debug("_read_plate_paddle | lines=%d raw='%s' conf=%.2f", len(ordered), raw, avg_cf)
        return raw, avg_cf

    def _read_plate_paddle(self, plate_bgr):
        """
        Run PaddleOCR on one plate crop with aspect-preserving upscaling.
        Uniform scale ensures two-line square Indian plates are never distorted.
        Falls back to a clean unsharpened pass if the CLAHE pass fails.
        """
        h, w = plate_bgr.shape[:2]
        scale = max(2.5, 160.0 / max(1, w), 96.0 / max(1, h))
        new_w, new_h = int(round(w * scale)), int(round(h * scale))
        resized = cv2.resize(plate_bgr, (new_w, new_h), interpolation=cv2.INTER_CUBIC)

        lab = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe    = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        contrast = cv2.cvtColor(cv2.merge((clahe.apply(l_ch), a_ch, b_ch)), cv2.COLOR_LAB2BGR)
        blurred  = cv2.GaussianBlur(contrast, (0, 0), 1.2)
        sharp    = cv2.addWeighted(contrast, 1.4, blurred, -0.4, 0)
        enhanced = cv2.copyMakeBorder(sharp, 15, 15, 15, 15, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        log.debug("_read_plate_paddle | orig=%dx%d -> %dx%d (scale=%.2f)",
                  w, h, enhanced.shape[1], enhanced.shape[0], scale)

        raw1, cf1 = self._paddle_infer_image(enhanced)
        s1 = strip_ocr_noise(raw1) if raw1 else ""
        if is_valid_indian_plate(normalize_indian_plate(s1, allow_fallback=False)):
            return raw1, cf1

        # Secondary clean bicubic pass (avoids sharpening artifacts on small crops)
        clean_img = cv2.copyMakeBorder(resized, 18, 18, 18, 18, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        raw2, cf2 = self._paddle_infer_image(clean_img)
        s2 = strip_ocr_noise(raw2) if raw2 else ""
        if is_valid_indian_plate(normalize_indian_plate(s2, allow_fallback=False)):
            return raw2, cf2

        if raw1 and (not raw2 or cf1 >= cf2):
            return raw1, cf1
        return raw2, cf2

    def _read_plate_qwen(self, plate_bgr):
        """
        Run Qwen3-VL:2b via Ollama — only called when PaddleOCR fails regex
        or confidence < threshold.  Two-line aware prompt.
        """
        import base64, json as _j, urllib.request, traceback
        if not self._ollama_available:
            log.error("_read_plate_qwen | Ollama NOT available. Run: ollama serve && ollama pull qwen3-vl:2b")
            return "", 0.0
        h, w = plate_bgr.shape[:2]
        new_w, new_h = max(int(w*2.5), 160), max(int(h*2.5), 60)
        resized  = cv2.resize(plate_bgr, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        enhanced = cv2.copyMakeBorder(resized,15,15,15,15,cv2.BORDER_CONSTANT,value=(255,255,255))
        ok, buf  = cv2.imencode(".jpg", enhanced, [int(cv2.IMWRITE_JPEG_QUALITY),92])
        if not ok: return "", 0.0
        prompt = (
            "Read the Indian vehicle license plate text in this image. "
            "The plate may have two lines (e.g., top line 'GJ01' and bottom line 'AB1234'). "
            "Reply with ONLY the full alphanumeric plate number combining both lines "
            "(e.g., GJ01AB1234), nothing else. If completely unreadable, reply UNREADABLE."
        )
        payload = _j.dumps({
            "model": self._ollama_model, "stream": False, "think": False,
            "options": {"temperature":0.0, "num_predict":24},
            "messages": [{"role":"user","content":prompt,
                          "images":[base64.b64encode(buf.tobytes()).decode("utf-8")]}],
        }).encode("utf-8")
        req = urllib.request.Request("http://127.0.0.1:11434/api/chat",
                                     data=payload, headers={"Content-Type":"application/json"})
        try:
            with urllib.request.urlopen(req, timeout=25) as resp:
                answer = _j.loads(resp.read().decode()).get("message",{}).get("content","").strip()
            log.info("_read_plate_qwen | answer='%s'", answer)
        except Exception as e:
            log.error("_read_plate_qwen | HTTP error: %s\n%s", e, traceback.format_exc())
            return "", 0.0
        if "UNREADABLE" in answer.upper(): return "", 0.0
        text = clean_plate_text(answer)
        log.info("_read_plate_qwen | clean='%s'", text)
        return text, (0.95 if text else 0.0)

    def run_ocr_on_best_crop(self, crops_scored, event_key: str, owner_lookup: dict):
        """
        Select the top BEST_CROPS_FOR_OCR crops by quality, run PaddleOCR on each,
        vote on results.  Call Qwen only when:
          (a) PaddleOCR result fails INDIAN_PLATE_RE, or
          (b) confidence < QWEN_CONF_TRIGGER, or
          (c) results disagree.
        Returns (plate_text, confidence, engine_used, processing_status).
        """
        if not crops_scored:
            return "", 0.0, "none", "OCR_FAILED"

        top = sorted(crops_scored, key=lambda x: x[1], reverse=True)[:BEST_CROPS_FOR_OCR]
        log.debug("run_ocr [%s] | total=%d  selected=%d  top_q=%.0f",
                  event_key, len(crops_scored), len(top), top[0][1])

        paddle_results = []
        if self.paddle_ocr is not None:
            for i, (crop, q, _) in enumerate(top):
                ch, cw = crop.shape[:2]
                if cw < MIN_PLATE_W_PX or ch < MIN_PLATE_H_PX:
                    log.debug("run_ocr [%s] crop#%d too small %dx%d", event_key, i, cw, ch)
                    continue
                txt, cf = self._read_plate_paddle(crop)
                txt = strip_ocr_noise(txt) if txt else txt
                log.debug("run_ocr [%s] paddle#%d | '%s' cf=%.2f q=%.0f", event_key, i, txt, cf, q)
                if txt:
                    # Normalize per crop before voting when it yields a valid Indian plate
                    n_txt = normalize_indian_plate(txt, owner_lookup=owner_lookup, allow_fallback=False)
                    paddle_results.append((n_txt if is_valid_indian_plate(n_txt) else txt, cf))
                    # Early exit when 2+ crops already agree on a valid Indian plate with high confidence
                    valid_reads = [t for t, c in paddle_results if is_valid_indian_plate(t) and c >= 0.75]
                    if len(valid_reads) >= 2 and Counter(valid_reads).most_common(1)[0][1] >= 2:
                        break

        voted, avg_cf, agreed = _ocr_results_agree(paddle_results)
        log.info("run_ocr [%s] | paddle_vote='%s' cf=%.2f agreed=%s", event_key, voted, avg_cf, agreed)

        # Strip brand noise from voted result too
        if voted:
            voted = strip_ocr_noise(voted)

        regex_ok = is_valid_indian_plate(voted)
        if voted and not regex_ok:
            log.info("run_ocr [%s] | '%s' fails strict RTO regex → Qwen fallback", event_key, voted)

        use_qwen = (self._ollama_model is not None and self._ollama_available
                    and (not agreed or avg_cf < QWEN_CONF_TRIGGER or not voted or not regex_ok))

        final, final_cf, engine = voted, avg_cf, "paddle"

        if use_qwen:
            best_crop = top[0][0]
            bch, bcw  = best_crop.shape[:2]
            if bcw >= MIN_PLATE_W_PX and bch >= MIN_PLATE_H_PX:
                qt, qcf = self._read_plate_qwen(best_crop)
                qt = strip_ocr_noise(qt) if qt else qt
                if qt:
                    if voted and SequenceMatcher(None, qt, voted).ratio() >= OCR_AGREEMENT_THRESH:
                        final, final_cf, engine = voted, max(avg_cf, qcf), "paddle+qwen"
                    elif qcf >= avg_cf or not voted:
                        final, final_cf, engine = qt, qcf, "qwen"

        norm = normalize_indian_plate(final, owner_lookup=owner_lookup, allow_fallback=True)
        # Apply strict validation: only accept result if it passes RTO regex
        if norm and not is_valid_indian_plate(norm):
            # Try normalize again on the stripped text
            norm2 = normalize_indian_plate(strip_ocr_noise(norm), owner_lookup=owner_lookup, allow_fallback=False)
            if norm2 and is_valid_indian_plate(norm2):
                norm = norm2
            else:
                log.info("run_ocr [%s] | '%s' still fails regex after normalize — LOW_CONFIDENCE", event_key, norm)
                # Keep norm but mark as low confidence (don't erase partial read)
        if norm:
            status = ("RECOGNIZED" if final_cf >= QWEN_CONF_TRIGGER
                                      and (agreed or engine in ("qwen","paddle+qwen"))
                                      and is_valid_indian_plate(norm)
                      else "LOW_CONFIDENCE")
        else:
            norm   = final if final else ""
            status = "LOW_CONFIDENCE" if final else "OCR_FAILED"

        log.info("run_ocr [%s] | FINAL plate='%s' cf=%.2f eng=%s status=%s",
                 event_key, norm, final_cf, engine, status)
        return norm, final_cf, engine, status

    # ── Main video loop ───────────────────────────────────────────────────
    def process_video(self, video_path, owner_lookup, cfg, data_dir, progress_callback=None):
        """
        1. Primary unified YOLO + optional bike YOLO detect number-plates & vehicles every frame_skip frames.
        2. PlateTracker assigns persistent Track IDs across frames using velocity + IoU.
        3. Per Track ID:
           - Bottom-centre point tested against Parking ROI polygon.
           - Stationary vehicles inside ROI (>= 10 s, or never moved >= 35 px and never exited ROI)
             are marked parked and skipped.
           - Moving vehicles (even those starting inside or passing near the ROI) collect plate crops.
           - When track is lost or at EOF → flush: pick best crops, run OCR, write raw_row.
        """
        video_path  = Path(video_path)
        data_dir    = Path(data_dir)
        output_dir  = data_dir / "output";  output_dir.mkdir(parents=True, exist_ok=True)
        plates_dir  = data_dir / "plates";  plates_dir.mkdir(parents=True, exist_ok=True)

        cap          = cv2.VideoCapture(str(video_path))
        fps          = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        W            = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H            = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # ── Config ────────────────────────────────────────────────────────
        frame_skip   = max(1, int(cfg.get("frame_skip", 2)))
        conf         = float(cfg.get("confidence", 0.15))
        imgsz        = int(cfg.get("imgsz", 1280))
        padding      = min(int(cfg.get("padding", 6)), 10)
        fuzzy_th     = float(cfg.get("fuzzy_threshold", 0.90))
        bike_cls     = int(cfg.get("bike_plate_class", -1))
        start_offset = parse_clock_seconds(cfg.get("video_start_time", "00:00:00"))
        max_buf      = int(cfg.get("max_crops_buffer", MAX_CROPS_PER_TRACK))

        # Reset tracker state for each video run
        LOST_FRAMES = max(10, int(fps / frame_skip * 2.0))
        self.tracker.max_lost_frames = int(fps * 1.5)
        self.tracker.reset()

        # ── Parking ROI & Optional Gate Line ──────────────────────────────
        if "parking_zone" in cfg:
            park_norm = parse_zone_json(cfg.get("parking_zone"), "parking_zone")
            roi_px    = build_parking_roi_px(W, H, park_norm, use_default=False)
            roi_mode  = "custom" if roi_px is not None else "disabled-full-frame"
        else:
            park_norm = []
            roi_px    = build_parking_roi_px(W, H, None, use_default=True)
            roi_mode  = "default-white-line"

        gate_pts = parse_zone_json(cfg.get("gate_line"), "gate_line")
        gate_line_px = (
            [(int(gate_pts[0][0] * W), int(gate_pts[0][1] * H)),
             (int(gate_pts[1][0] * W), int(gate_pts[1][1] * H))]
            if len(gate_pts) == 2 else None
        )
        park_stationary_frames = int(PARK_STATIONARY_SEC * fps)

        log.info(
            "process_video | %s  fps=%.1f  frames=%d  skip=%d  "
            "parking_roi=%s  gate_line=%s  park_still_frames=%d  bike_det=%s",
            video_path.name, fps, total_frames, frame_skip,
            roi_mode, bool(gate_line_px),
            park_stationary_frames, bool(self.detector_bike),
        )

        # ── Writer ────────────────────────────────────────────────────────
        raw_out   = output_dir / f"{video_path.stem}_raw.mp4"
        final_out = output_dir / f"{video_path.stem}_annotated.mp4"
        writer    = cv2.VideoWriter(
            str(raw_out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H)
        )

        track_state = {}
        raw_rows    = []
        frame_index = 0
        total_det   = 0
        total_ocr   = 0

        # ── Flush helper ──────────────────────────────────────────────────
        def flush_track(tid):
            nonlocal total_ocr
            state = track_state.get(tid)
            if not state or state.get("flushed") or not state["crops"]:
                return
            # Drop stationary parked tracks that started in ROI, never left it, and barely moved
            if state["started_in_roi"] and not state["ever_outside_roi"] and state["max_disp"] < 35.0:
                log.info("flush_track tid=%d | parked in ROI (disp=%.1f px) — skipping", tid, state["max_disp"])
                state["flushed"] = True
                state["crops"] = []
                return
            # Require >= 2 observations unless single detection was very confident
            if state["det_count"] < 2 and max(c[2] for c in state["crops"]) < 0.60:
                log.info("flush_track tid=%d | single low-conf detection — skipping", tid)
                state["flushed"] = True
                state["crops"] = []
                return

            total_ocr += 1
            key = f"track_{tid}"
            norm, cf, eng, status = self.run_ocr_on_best_crop(
                state["crops"], key, owner_lookup
            )

            if status == "OCR_FAILED" or not norm:
                log.info("flush_track tid=%d | OCR_FAILED — skipping DB row", tid)
                state["flushed"] = True
                state["crops"]   = []
                return

            # ── Weighted majority vtype from all frames ───────────────────
            if state["vtype_votes"]:
                vote_tally: dict = {}
                for vt, vc in state["vtype_votes"]:
                    vote_tally[vt] = vote_tally.get(vt, 0.0) + vc
                tw_classes = {"Bike", "Scooter", "E-Rikshaw", "EV-Bike", "Ev-Bike"}
                tw_score   = sum(v for k, v in vote_tally.items() if k in tw_classes)
                car_score  = sum(v for k, v in vote_tally.items() if k not in tw_classes)
                if tw_score > 0 and car_score < tw_score * 3:
                    best_vtype = max((k for k in vote_tally if k in tw_classes),
                                     key=lambda k: vote_tally[k])
                else:
                    best_vtype = max(vote_tally, key=vote_tally.get)
            else:
                best_vtype = state["vtype"]

            best_img = sorted(state["crops"], key=lambda x: x[1], reverse=True)[0][0]
            cname    = f"{video_path.stem}_tid{tid}_{norm}.jpg"
            cv2.imwrite(str(plates_dir / cname), best_img)
            info  = lookup_plate_info(norm, owner_lookup, fuzzy_th)
            vtype = apply_ev_plate_upgrade(info["vehicle_type"] or best_vtype, best_img)
            raw_rows.append({
                "time":             state["first_seen_time"],
                "plate":            norm,
                "vehicle_type":     vtype,
                "owner_name":       info["owner_name"],
                "category":         info["category"],
                "clip":             video_path.name,
                "crop_rel_path":    f"plates/{cname}",
                "processing_status":status,
                "ocr_engine_used":  eng,
                "ocr_confidence":   round(cf, 4),
            })
            log.info(
                "flush_track tid=%d | plate='%s' vtype='%s' cat='%s' "
                "status='%s' time='%s' crops=%d",
                tid, norm, vtype, info["category"],
                status, state["first_seen_time"], len(state["crops"]),
            )
            state["flushed"] = True
            state["crops"]   = []

        # ── Main loop ─────────────────────────────────────────────────────
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_index % frame_skip != 0:
                writer.write(frame)
                frame_index += 1
                continue

            raw_frame      = frame.copy()
            source_elapsed = frame_index / fps
            video_time     = format_clock_time(start_offset + int(source_elapsed))

            # Draw Parking ROI overlay (when configured)
            if roi_px is not None and len(roi_px) >= 3:
                overlay = frame.copy()
                cv2.fillPoly(overlay, [roi_px], (0, 180, 245))
                cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)
                cv2.polylines(frame, [roi_px], True, (0, 165, 245), 2)
                cv2.putText(frame, "PARKING ROI", (roi_px[0][0] + 4, max(16, roi_px[0][1] + 16)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 140, 220), 1)

            # Draw optional Gate Line overlay
            if gate_line_px is not None:
                cv2.line(frame, gate_line_px[0], gate_line_px[1], (255, 255, 0), 2)
                mx = (gate_line_px[0][0] + gate_line_px[1][0]) // 2
                my = (gate_line_px[0][1] + gate_line_px[1][1]) // 2
                cv2.putText(frame, "GATE LINE", (mx + 4, max(16, my - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 0), 1)

            # ── YOLO + Velocity-Aware PlateTracker ────────────────────────
            plate_dets, veh_boxes = self._run_yolo(
                frame, conf=conf, imgsz=imgsz, bike_plate_class=bike_cls
            )
            tracked = self.tracker.update(plate_dets, frame_index)

            # Draw all vehicle boxes for visual reference
            for (vbox, vcat, vconf) in veh_boxes:
                vx1, vy1, vx2, vy2 = vbox
                cv2.rectangle(frame, (vx1, vy1), (vx2, vy2), (100, 200, 100), 1)
                cv2.putText(frame, f"{vcat} {vconf:.2f}",
                            (vx1, max(12, vy1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (100, 200, 100), 1)

            seen_tids = set()
            for tid, box, pconf in tracked:
                x1, y1, x2, y2 = box
                seen_tids.add(tid)
                total_det += 1

                cx_px = (x1 + x2) * 0.5
                cy_px = float(y2)
                in_roi = point_in_roi(cx_px, cy_px, roi_px)

                if tid not in track_state:
                    init_vtype = self._match_plate_to_vehicle(box, veh_boxes)
                    track_state[tid] = {
                        "crops":            [],
                        "vtype_votes":      [(init_vtype, pconf)] if init_vtype else [],
                        "first_seen_frame": frame_index,
                        "first_seen_time":  video_time,
                        "last_seen_frame":  frame_index,
                        "is_parked":        False,
                        "started_in_roi":   in_roi,
                        "ever_outside_roi": not in_roi,
                        "roi_enter_frame":  frame_index if in_roi else None,
                        "origin_cx":        cx_px,
                        "origin_cy":        cy_px,
                        "last_cx":          cx_px,
                        "last_cy":          cy_px,
                        "max_disp":         0.0,
                        "det_count":        1,
                        "vtype":            init_vtype,
                        "flushed":          False,
                    }
                    log.info("NEW track tid=%d | frame=%d  time=%s  vtype=%s  conf=%.2f  in_roi=%s",
                             tid, frame_index, video_time, init_vtype, pconf, in_roi)
                else:
                    st = track_state[tid]
                    st["last_seen_frame"] = frame_index
                    st["det_count"] += 1
                    total_disp = ((cx_px - st["origin_cx"]) ** 2 + (cy_px - st["origin_cy"]) ** 2) ** 0.5
                    st["max_disp"] = max(st["max_disp"], total_disp)
                    if not in_roi:
                        st["ever_outside_roi"] = True

                    cur_vtype = self._match_plate_to_vehicle(box, veh_boxes)
                    if cur_vtype:
                        st["vtype_votes"].append((cur_vtype, pconf))

                    if in_roi:
                        if st["roi_enter_frame"] is None:
                            st["roi_enter_frame"] = frame_index
                        disp = ((cx_px - st["last_cx"]) ** 2 + (cy_px - st["last_cy"]) ** 2) ** 0.5
                        if disp > PARK_MOVE_THRESHOLD:
                            st["roi_enter_frame"] = frame_index
                            if st["is_parked"]:
                                st["is_parked"] = False
                        dwell_frames = frame_index - st["roi_enter_frame"]
                        if dwell_frames >= park_stationary_frames and not st["is_parked"]:
                            st["is_parked"] = True
                            log.info("PARKED tid=%d | dwell=%.1fs", tid, dwell_frames / fps)
                    else:
                        st["roi_enter_frame"] = None
                        if st["is_parked"]:
                            st["is_parked"] = False
                            log.info("UNPARKED tid=%d | back in driveway", tid)

                    st["last_cx"] = cx_px
                    st["last_cy"] = cy_px

                state = track_state[tid]

                # ── Skip parked vehicles ──────────────────────────────────
                if state["is_parked"]:
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (160, 160, 160), 1)
                    cv2.putText(frame, f"PARKED tid={tid}",
                                (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX,
                                0.40, (140, 140, 140), 1)
                    continue

                # ── Crop from raw frame (no annotation ink) ───────────────
                px1 = max(0, x1 - padding)
                py1 = max(0, y1)             # NO top padding — emblems sit above y1
                px2 = min(W, x2 + padding)
                py2 = min(H, y2 + padding)
                crop = raw_frame[py1:py2, px1:px2]
                if crop.size > 0:
                    q = score_crop_quality(crop, pconf)
                    if len(state["crops"]) < max_buf:
                        state["crops"].append((crop.copy(), q, pconf))
                    else:
                        wi = min(range(len(state["crops"])), key=lambda j: state["crops"][j][1])
                        if q > state["crops"][wi][1]:
                            state["crops"][wi] = (crop.copy(), q, pconf)

                # ── Annotation for active tracked plates ──────────────────
                buf_n = len(state["crops"])
                color = (0, 165, 255)
                label = f"tid={tid} {state['vtype']} | buf={buf_n} | {video_time}"
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, label, (x1, max(12, y1 - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1)

            # ── Flush lost tracks ─────────────────────────────────────────
            for tid, st in list(track_state.items()):
                if (tid not in seen_tids
                        and not st["flushed"]
                        and st["crops"]
                        and (frame_index - st["last_seen_frame"]) >= LOST_FRAMES * frame_skip):
                    log.info("LOST track tid=%d -> flush  (last_seen=%d  now=%d)",
                             tid, st["last_seen_frame"], frame_index)
                    flush_track(tid)

            writer.write(frame)
            frame_index += 1

            if progress_callback and total_frames > 0:
                pct = min(90, int(frame_index / total_frames * 90))
                progress_callback(
                    pct,
                    f"Frame {frame_index}/{total_frames} ({video_time})"
                    f" | tracks={len(track_state)}  det={total_det}  ocr={total_ocr}",
                    frame,
                )

        # ── EOF: flush all remaining tracks ───────────────────────────────
        remaining = sum(1 for s in track_state.values() if not s["flushed"] and s["crops"])
        log.info("process_video | EOF — flushing %d remaining tracks", remaining)
        for tid in list(track_state):
            flush_track(tid)

        cap.release()
        writer.release()
        log.info("process_video | DONE  raw_rows=%d  total_det=%d  total_ocr=%d",
                 len(raw_rows), total_det, total_ocr)

        if progress_callback:
            progress_callback(93, "Encoding H.264 video…", None)
        transcode_to_h264(raw_out, final_out)
        if progress_callback:
            progress_callback(98, "Finalising…", None)

        return raw_rows, f"output/{final_out.name}", []
