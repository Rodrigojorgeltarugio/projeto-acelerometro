# accelerometer_ml

Projeto Django para exemplo de ML com acelerômetro.

Como rodar (local):

1. Crie um virtualenv e instale dependências

```powershell
& .\.venv\Scripts\python.exe -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

2. Rode migrações e servidor

```powershell
& .\.venv\Scripts\python.exe manage.py migrate
& .\.venv\Scripts\python.exe manage.py runserver
```
