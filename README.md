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

Processamento de datasets de acelerômetros

1. Instale dependências (recomendado em venv):

```powershell
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

2. Estrutura esperada dos dados para o script:

- Pasta com CSVs (recursivo opcional). Cada CSV deve conter colunas x,y,z (timestamp opcional).
- Para treinamento, o label pode ser inferido pelo nome da pasta pai ou por padrão de nome: file_label.csv (onde "label" é o rótulo).

3. Exemplos de uso do script `scripts/process_dataset.py`:

```powershell
# Extrair features para todos os CSVs na pasta data/accelerometers
python scripts/process_dataset.py --task features --data-dir data/accelerometers --out features.csv --recursive

# Treinar um modelo RandomForest a partir do dataset (salva em models/rf.pkl)
python scripts/process_dataset.py --task train --data-dir data/accelerometers --model-path models/rf.pkl --recursive

# Fazer previsões usando um modelo salvo
python scripts/process_dataset.py --task predict --data-dir data/accelerometers --model-path models/rf.pkl --out predictions.csv --recursive
```
