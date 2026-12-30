from django.urls import path
from . import views

urlpatterns = [
    path("", views.dashboard, name="dashboard"),
    path("process/", views.process_video, name="process_video"),
    path("process/start/", views.start_processing, name="start_processing"),
    path("process/confirm-zone/", views.confirm_upload_zone, name="confirm_upload_zone"),
    path("process/reset/", views.reset_job, name="reset_job"),
    path("api/job/<str:job_id>/", views.job_status, name="job_status"),
    path("video/<str:filename>", views.stream_video, name="stream_video"),

    path("log/", views.gate_log, name="gate_log"),
    path("log/<int:entry_id>/edit/", views.edit_gate_entry, name="edit_gate_entry"),
    path("log/<int:entry_id>/delete/", views.delete_gate_entry, name="delete_gate_entry"),
    path("log/clear/", views.clear_gate_log, name="clear_gate_log"),

    path("owners/", views.owner_database, name="owner_database"),
    path("owners/save/", views.save_owner, name="save_owner"),
    path("owners/<str:plate>/delete/", views.delete_owner, name="delete_owner"),
    path("owners/import/", views.import_owners_csv, name="import_owners_csv"),

    path("settings/", views.settings_view, name="settings"),
    path("settings/cameras/save/", views.save_camera_profile, name="save_camera_profile"),
    path("settings/cameras/extract-frame/", views.extract_camera_frame, name="extract_camera_frame"),
    path("settings/cameras/<int:camera_id>/delete/", views.delete_camera_profile, name="delete_camera_profile"),
    path("settings/backup/", views.download_db_backup, name="download_db_backup"),
    path("settings/restore/", views.restore_db_backup, name="restore_db_backup"),
]
