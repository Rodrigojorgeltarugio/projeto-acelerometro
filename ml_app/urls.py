from django.urls import path
from . import views

app_name = 'ml_app'

urlpatterns = [
    path('upload/', views.upload_view, name='upload'),
]
