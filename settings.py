from pathlib import Path
import os

BASE_DIR = Path(__file__).resolve().parent.parent

SECRET_KEY = 'django-insecure-chave-exemplo'  # pode deixar assim em dev
DEBUG = True
ALLOWED_HOSTS = []

INSTALLED_APPS = [
    'django.contrib.admin',
    'django.contrib.auth',
    'django.contrib.contenttypes',
    'django.contrib.sessions',
    'django.contrib.messages',
    'django.contrib.staticfiles',

    # App principal
    # Use AppConfig if available (keeps import-safe in environments
    # where ml_app.apps may not be present). ML_APP_NAME is resolved
    # at import time below.
    # placeholder, replaced after ML_APP_NAME is defined
    # see ML_APP_NAME definition further up
    # actual value inserted programmatically below
]

# Detect whether ml_app provides an AppConfig class and choose the
# most specific import path we can (falls back to plain 'ml_app').
try:
    # importlib is safe during settings import and won't raise on missing package
    from importlib import import_module
    import_module('ml_app.apps')
    ML_APP_NAME = 'ml_app.apps.MlAppConfig'
except Exception:
    ML_APP_NAME = 'ml_app'

# Insert the resolved ml app name into INSTALLED_APPS list
INSTALLED_APPS = INSTALLED_APPS[:-1] + [ML_APP_NAME]

MIDDLEWARE = [
    'django.middleware.security.SecurityMiddleware',
    'django.contrib.sessions.middleware.SessionMiddleware',
    'django.middleware.common.CommonMiddleware',
    'django.middleware.csrf.CsrfViewMiddleware',
    'django.contrib.auth.middleware.AuthenticationMiddleware',
    'django.contrib.messages.middleware.MessageMiddleware',
    'django.middleware.clickjacking.XFrameOptionsMiddleware',
]

ROOT_URLCONF = 'accelerometer_ml.urls'

TEMPLATES = [
    {
        'BACKEND': 'django.template.backends.django.DjangoTemplates',
    'DIRS': [ BASE_DIR / 'templates', BASE_DIR / 'ml_app' / 'templates' ],  # opcional, templates globais + app
        'APP_DIRS': True,
        'OPTIONS': {
            'context_processors': [
                'django.template.context_processors.debug',
                'django.template.context_processors.request',
                'django.contrib.auth.context_processors.auth',
                'django.contrib.messages.context_processors.messages',
            ],
        },
    },
]

WSGI_APPLICATION = 'accelerometer_ml.wsgi.application'

# Banco de dados SQLite
DATABASES = {
    'default': {
        'ENGINE': 'django.db.backends.sqlite3',
        'NAME': BASE_DIR / 'db.sqlite3',
    }
}

LANGUAGE_CODE = 'pt-br'
TIME_ZONE = 'America/Sao_Paulo'
USE_I18N = True
USE_TZ = True

STATIC_URL = '/static/'
STATICFILES_DIRS = [ BASE_DIR / 'ml_app' / 'static' ]

# Where collectstatic will collect to (useful in production)
STATIC_ROOT = BASE_DIR / 'staticfiles'

MEDIA_URL = '/media/'
MEDIA_ROOT = os.path.join(BASE_DIR, 'media')

DEFAULT_AUTO_FIELD = 'django.db.models.BigAutoField'
