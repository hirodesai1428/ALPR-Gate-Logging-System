from django.contrib import admin
from .models import Owner, GateEntry, SystemSettings, CameraProfile

admin.site.register(Owner)
admin.site.register(GateEntry)
admin.site.register(SystemSettings)
admin.site.register(CameraProfile)
