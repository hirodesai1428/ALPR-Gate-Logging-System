from django.db import migrations, models


class Migration(migrations.Migration):

    initial = True

    dependencies = []

    operations = [
        migrations.CreateModel(
            name="GateEntry",
            fields=[
                ("id", models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name="ID")),
                ("date", models.CharField(db_index=True, max_length=20)),
                ("time", models.CharField(max_length=20)),
                ("plate", models.CharField(db_index=True, max_length=20)),
                ("vehicle_type", models.CharField(default="Car", max_length=20)),
                ("direction", models.CharField(default="IN", max_length=10)),
                ("stay_duration", models.CharField(default="-", max_length=30)),
                ("owner_name", models.CharField(default="Visitor", max_length=120)),
                ("category", models.CharField(db_index=True, default="Visitor", max_length=20)),
                ("reads_merged", models.IntegerField(default=1)),
                ("clip", models.CharField(blank=True, default="", max_length=255)),
                ("crop_rel_path", models.CharField(blank=True, default="", max_length=300)),
                ("created_at", models.DateTimeField(auto_now_add=True)),
            ],
            options={"ordering": ["-id"]},
        ),
        migrations.CreateModel(
            name="Owner",
            fields=[
                ("plate", models.CharField(max_length=20, primary_key=True, serialize=False)),
                ("owner_name", models.CharField(max_length=120)),
                ("vehicle_type", models.CharField(choices=[("Car", "Car"), ("Two-Wheeler", "Two-Wheeler"), ("Other", "Other")], default="Car", max_length=20)),
                ("role", models.CharField(choices=[("Faculty", "Faculty"), ("Staff", "Staff"), ("Student", "Student"), ("Other", "Other")], default="Faculty", max_length=20)),
                ("department", models.CharField(blank=True, default="", max_length=100)),
                ("phone", models.CharField(blank=True, default="", max_length=30)),
                ("status", models.CharField(choices=[("Registered", "Registered"), ("Blacklisted", "Blacklisted")], default="Registered", max_length=20)),
                ("created_at", models.DateTimeField(auto_now_add=True)),
            ],
            options={"ordering": ["plate"]},
        ),
        migrations.CreateModel(
            name="SystemSettings",
            fields=[
                ("id", models.IntegerField(default=1, primary_key=True, serialize=False)),
                ("car_model_path", models.CharField(blank=True, default="", max_length=500)),
                ("bike_model_path", models.CharField(blank=True, default="", max_length=500)),
                ("bike_plate_class", models.IntegerField(default=3)),
                ("ocr_engine", models.CharField(choices=[("auto", "Auto (Qwen2.5-VL on GPU, PaddleOCR on CPU)"), ("qwen", "Qwen2.5-VL (Highest Accuracy — Best on Kaggle GPU)"), ("paddle", "PaddleOCR (Fast on CPU & GPU — Best on Laptop)")], default="auto", max_length=20)),
                ("qwen_model_id", models.CharField(default="Qwen/Qwen2.5-VL-3B-Instruct", max_length=200)),
                ("confidence", models.FloatField(default=0.15)),
                ("imgsz", models.IntegerField(default=1280)),
                ("frame_skip", models.IntegerField(default=2)),
                ("ocr_every_n_frames", models.IntegerField(default=1)),
                ("min_plate_repeat_gap_sec", models.IntegerField(default=5)),
                ("padding", models.IntegerField(default=10)),
                ("window_sec", models.IntegerField(default=45)),
                ("fuzzy_threshold", models.FloatField(default=0.9)),
            ],
        ),
    ]
