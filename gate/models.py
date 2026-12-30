from django.db import models


class Owner(models.Model):
    VEHICLE_CHOICES = [
        ("Car", "Car"),
        ("EV-Car", "EV-Car"),
        ("Bike", "Bike"),
        ("EV-Bike", "EV-Bike"),
        ("Scooter", "Scooter"),
        ("Rikshaw", "Rikshaw"),
        ("E-Rikshaw", "E-Rikshaw"),
        ("Two-Wheeler", "Two-Wheeler"),
    ]

    ROLE_CHOICES = [
        ("Faculty", "Faculty"),
        ("Staff", "Staff"),
        ("Student", "Student"),
        ("Other", "Other"),
    ]
    STATUS_CHOICES = [
        ("Registered", "Registered"),
        ("Blacklisted", "Blacklisted"),
    ]

    plate = models.CharField(max_length=20, primary_key=True)
    owner_name = models.CharField(max_length=120)
    vehicle_type = models.CharField(max_length=20, choices=VEHICLE_CHOICES, default="Car")
    role = models.CharField(max_length=20, choices=ROLE_CHOICES, default="Faculty")
    department = models.CharField(max_length=100, blank=True, default="")
    phone = models.CharField(max_length=30, blank=True, default="")
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default="Registered")
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["plate"]

    def __str__(self):
        return f"{self.plate} — {self.owner_name} ({self.status})"


class GateEntry(models.Model):
    PROCESSING_STATUS_CHOICES = [
        ("RECOGNIZED",          "Recognized"),
        ("LOW_CONFIDENCE",      "Low Confidence"),
        ("OCR_FAILED",          "OCR Failed"),
        ("PENDING_VERIFICATION","Pending Verification"),
    ]

    date = models.CharField(max_length=20, db_index=True)
    time = models.CharField(max_length=20)
    plate = models.CharField(max_length=20, db_index=True)
    vehicle_type = models.CharField(max_length=20, default="Car")
    direction = models.CharField(max_length=10, default="IN")
    stay_duration = models.CharField(max_length=30, default="-")
    owner_name = models.CharField(max_length=120, default="Visitor")
    category = models.CharField(max_length=20, default="Visitor", db_index=True)
    reads_merged = models.IntegerField(default=1)
    clip = models.CharField(max_length=255, blank=True, default="")
    crop_rel_path = models.CharField(max_length=300, blank=True, default="")
    # Processing pipeline status — set by alpr_core, never null
    processing_status = models.CharField(
        max_length=30,
        choices=PROCESSING_STATUS_CHOICES,
        default="RECOGNIZED",
        db_index=True,
    )
    # OCR metadata for debugging
    ocr_engine_used = models.CharField(max_length=20, blank=True, default="")
    ocr_confidence  = models.FloatField(default=0.0)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-id"]

    def __str__(self):
        return f"#{self.id} {self.plate} [{self.direction}] ({self.category})"


class CameraProfile(models.Model):
    name = models.CharField(max_length=100, unique=True)
    preview_image = models.ImageField(upload_to="camera_previews/", blank=True, default="")
    parking_polygon = models.JSONField(null=True, blank=True, default=list)
    gate_line = models.JSONField(null=True, blank=True, default=list)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["name"]

    def __str__(self):
        return self.name


class SystemSettings(models.Model):
    OCR_CHOICES = [
        ("auto",   "Auto (Qwen3-VL:2b on GPU, PaddleOCR on CPU)"),
        ("qwen",   "Qwen3-VL:2b via Ollama (Highest Accuracy — Best on GPU)"),
        ("paddle", "PaddleOCR (Fast on CPU & GPU — Best on Laptop)"),
    ]

    id = models.IntegerField(primary_key=True, default=1)
    car_model_path = models.CharField(max_length=500, blank=True, default="")
    bike_model_path = models.CharField(max_length=500, blank=True, default="")
    bike_plate_class = models.IntegerField(default=3)
    ocr_engine = models.CharField(max_length=20, choices=OCR_CHOICES, default="auto")
    qwen_model_id = models.CharField(max_length=200, default="qwen3-vl:2b")
    confidence = models.FloatField(default=0.15)
    imgsz = models.IntegerField(default=1280)
    frame_skip = models.IntegerField(default=3)
    ocr_every_n_frames = models.IntegerField(default=1)
    min_plate_repeat_gap_sec = models.IntegerField(default=5)
    padding = models.IntegerField(default=10)
    window_sec = models.IntegerField(default=45)
    fuzzy_threshold = models.FloatField(default=0.90)

    # ── Phase 4: Zone & Gate Line ─────────────────────────────────────────
    # Parking zone polygon — JSON array of [x, y] pairs, normalised 0.0–1.0.
    # Vehicles whose bottom-centre falls inside are ignored (no OCR, no entry).
    # Default covers left-wall scooter bay, keeping bottom-left exit path open.
    parking_zone = models.TextField(
        blank=True,
        default='[[0.0, 0.18], [0.34, 0.18], [0.34, 0.62], [0.0, 0.62]]',
    )
    # Gate line — JSON array of two [x, y] points, normalised 0.0–1.0.
    # Spans main entrance from left pillar to right boom-barrier pillar.
    gate_line = models.TextField(
        blank=True,
        default='[[0.30, 0.24], [0.85, 0.36]]',
    )
    # Cooldown in seconds: ignore subsequent crossings of the same track
    gate_line_cooldown_sec = models.IntegerField(default=15)
    # Hard cap on plate crops buffered per vehicle event before OCR is forced
    max_crops_buffer = models.IntegerField(default=15)
    # Prompt to draw parking zone when uploading video without a selected camera
    ask_zone_on_upload = models.BooleanField(default=True)

    def __str__(self):
        return "ALPR System Settings"
