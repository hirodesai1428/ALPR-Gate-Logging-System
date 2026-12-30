# ALPR & Gate-Logging System

A Django-based Automatic License Plate Recognition (ALPR) and campus gate-logging web app. Upload gate CCTV footage, detect vehicles and license plates with YOLO models, run OCR with PaddleOCR or Qwen3-VL, track IN/OUT entries against a registered owner database, and monitor activity from a dashboard.

![Dashboard](Screenshots/Dashboard.jpg)

## Features

- **Dashboard**: Live summary of total entries, vehicles currently inside, registered/visitor counts, blacklist alerts, peak hours traffic, vehicle type breakdown, and recent gate activity.
- **Video Processing Pipeline**:
  - Upload gate videos and process them in the background with live job status polling.
  - Car and bike plate detection using trained YOLO weights (`models/`).
  - Supports **PaddleOCR** (fast on CPU/GPU), **Qwen3-VL:2b** via Ollama (GPU), or **Auto** mode.
  - To use Qwen3-VL OCR, install Ollama and run ollama pull qwen3-vl:2b
  - Configurable **parking zone polygon** (to ignore parked vehicles) and **gate crossing line** with cooldowns.
  - Saves reusable **camera profiles** with extracted preview frames, parking polygons, and gate lines.
  - Annotated output video streaming inside the web UI.
- **Gate Entry Log**: Search/browse entries with IN/OUT direction, stay duration, processing status (`RECOGNIZED`, `LOW_CONFIDENCE`, `OCR_FAILED`, `PENDING_VERIFICATION`), fuzzy duplicate merging, edit/delete, and clear controls.
- **Owner Database**: Manage Registered and Blacklisted vehicle owners (`Car`, `EV-Car`, `Bike`, `EV-Bike`, `Scooter`, `Rikshaw`, `E-Rikshaw`, `Two-Wheeler`), including bulk CSV import.
- **Settings & Backup**: Configure model paths, OCR engine, confidence thresholds, frame skip, fuzzy matching threshold, zone/gate-line defaults, and SQLite database backup/restore.

## Tech Stack

- **Backend**: Python, Django, SQLite
- **Detection & OCR**: Ultralytics YOLO (`torch`), OpenCV, PaddleOCR, Transformers (`qwen3-vl:2b` via Ollama optional)
- **Data**: Pandas, NumPy, Pillow

## Project Structure

```
.
├── alpr_project/          # Django settings, URLs, WSGI
├── gate/                  # Core ALPR pipeline, engine manager, models, views, templates
│   ├── alpr_core.py
│   ├── engine_manager.py
│   ├── models.py
│   ├── views.py
│   ├── urls.py
│   ├── migrations/
│   └── templates/gate/
├── models/                # Trained YOLO weights (.pt)
├── data/                  # Local runtime storage (DB, uploads, crops, outputs are gitignored)
│   └── owner_lookup.example.csv
├── Screenshots/
│   └── Dashboard.jpg
├── manage.py
└── requirements.txt
```

## Setup

1. Create and activate a virtual environment (recommended), then install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

2. Apply database migrations:

   ```bash
   python manage.py migrate
   ```

3. *(Optional)* Create an admin user:

   ```bash
   python manage.py createsuperuser
   ```

4. *(Optional)* Set environment variables before production use:

   - `DJANGO_SECRET_KEY` — custom Django secret key
   - `DJANGO_DEBUG` — `true` or `false` (default `true` for local use)

5. Start the development server:

   ```bash
   python manage.py runserver
   ```

6. Open `http://127.0.0.1:8000` in your browser.

   To bulk-import registered owners, copy `data/owner_lookup.example.csv` as a reference for the expected CSV columns (`plate,owner_name,vehicle_type,role,department,phone,status`) and upload it from the **Owner Database** page.

## Privacy Note

Personal data and media are excluded from this repository via `.gitignore`:
- `data/db.sqlite3` (local database)
- `data/owner_lookup.csv` (local owner records)
- `data/uploads/`, `data/output/`, `data/plates/`, `data/previews/`, `data/camera_previews/` (videos, plate crops, and camera snapshots)

## 👨‍💻 Author

**Hiro Desai**  
M.Sc.IT | Python | Machine Learning | Computer Vision
