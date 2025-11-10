import os
from celery import Celery

os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'accelerometer_ml.settings')

app = Celery('accelerometer_ml')
app.config_from_object('django.conf:settings', namespace='CELERY')
app.autodiscover_tasks()
