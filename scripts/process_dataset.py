"""Processador de datasets de acelerômetros

Funcionalidades:
- Ler múltiplos arquivos CSV em um diretório (recursivo opcional)
- Extrair features simples por arquivo (mean/std/min/max/median de x,y,z,magnitude)
- Treinar um classificador simples (RandomForest) se --task train
- Prever rótulos por arquivo se --task predict (usa modelo salvo)

Formato esperado de CSVs:
- Colunas: timestamp (opcional), x, y, z
- Rótulo (label) para treinamento: inferido do nome da pasta pai ou do padrão filename_label.csv

Uso (exemplos):
python scripts/process_dataset.py --task train --data-dir data/accelerometers --model-path models/rf.pkl
python scripts/process_dataset.py --task predict --data-dir data/accelerometers --model-path models/rf.pkl --out predictions.csv
"""

import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib
import sys


def read_accelerometer_file(path: Path):
    df = pd.read_csv(path)
    # Expect x,y,z columns, try to find case-insensitively
    cols = {c.lower(): c for c in df.columns}
    if 'x' in cols and 'y' in cols and 'z' in cols:
        x = df[cols['x']].astype(float)
        y = df[cols['y']].astype(float)
        z = df[cols['z']].astype(float)
    else:
        raise ValueError(f"File {path} doesn't contain x,y,z columns")
    mag = np.sqrt(x**2 + y**2 + z**2)
    return pd.DataFrame({'x': x, 'y': y, 'z': z, 'magnitude': mag})


def extract_features(df: pd.DataFrame):
    features = {}
    for col in ['x', 'y', 'z', 'magnitude']:
        s = df[col]
        features[f'{col}_mean'] = s.mean()
        features[f'{col}_std'] = s.std()
        features[f'{col}_min'] = s.min()
        features[f'{col}_max'] = s.max()
        features[f'{col}_median'] = s.median()
    return features


def infer_label_from_path(path: Path):
    # label by parent directory name if not same as data-dir
    parent = path.parent.name
    # If filename contains underscore and trailing token is label, handle that
    name_parts = path.stem.split('_')
    if len(name_parts) > 1 and name_parts[-1].isalpha():
        return name_parts[-1]
    return parent


def gather_files(data_dir: Path, recursive: bool = True, include_exts=None):
    """Gather files of any type (optionally filtered by extensions).

    By default returns all files (any extension) under data_dir. Use include_exts to
    restrict to specific suffixes (like ['.csv', '.zip']).
    """
    if include_exts is not None:
        exts = set(e.lower() for e in include_exts)
    else:
        exts = None

    if recursive:
        candidates = sorted(data_dir.rglob('*'))
    else:
        candidates = sorted(data_dir.glob('*'))

    files = [p for p in candidates if p.is_file() and (exts is None or p.suffix.lower() in exts)]
    return files


def extract_from_zip(path: Path, dest: Path):
    import zipfile
    with zipfile.ZipFile(path, 'r') as z:
        z.extractall(dest)
    # return list of extracted files
    return [p for p in dest.rglob('*') if p.is_file()]


def read_any_file(path: Path):
    """Try to read a file containing accelerometer data into a DataFrame with x,y,z columns.

    Supports CSV, JSON (records), NPY (numpy arrays with shape (n,3) or dict-like),
    and will raise for unsupported formats.
    """
    suf = path.suffix.lower()
    if suf == '.csv':
        return read_accelerometer_file(path)
    elif suf == '.json':
        df = pd.read_json(path)
        # try to coerce same way as CSV reader
        cols = {c.lower(): c for c in df.columns}
        if 'x' in cols and 'y' in cols and 'z' in cols:
            return pd.DataFrame({'x': df[cols['x']].astype(float),
                                 'y': df[cols['y']].astype(float),
                                 'z': df[cols['z']].astype(float)})
        raise ValueError(f'JSON file {path} does not contain x,y,z columns')
    elif suf == '.npy':
        arr = np.load(path)
        # expect shape (n,3)
        if arr.ndim == 2 and arr.shape[1] >= 3:
            x = arr[:, 0]
            y = arr[:, 1]
            z = arr[:, 2]
            mag = np.sqrt(x**2 + y**2 + z**2)
            return pd.DataFrame({'x': x, 'y': y, 'z': z, 'magnitude': mag})
        raise ValueError(f'Numpy file {path} has unexpected shape {arr.shape}')
    else:
        raise ValueError(f'Unsupported file type: {suf}')


def build_dataset(file_paths, infer_labels=False, data_dir=None, tmp_extract_dir=None):
    rows = []
    labels = []
    tmp_extract_dir = Path(tmp_extract_dir) if tmp_extract_dir is not None else None
    for p in file_paths:
        try:
            # handle zip files by extracting and processing contents
            if p.suffix.lower() == '.zip':
                extract_dest = tmp_extract_dir or (Path.cwd() / 'tmp_extracted')
                extract_dest.mkdir(parents=True, exist_ok=True)
                extracted = extract_from_zip(p, extract_dest)
                # process extracted files recursively
                X_sub, y_sub = build_dataset(extracted, infer_labels=infer_labels, data_dir=data_dir, tmp_extract_dir=tmp_extract_dir)
                if not X_sub.empty:
                    rows.extend(X_sub.to_dict(orient='records'))
                    if infer_labels and y_sub is not None:
                        labels.extend(list(y_sub))
                continue

            # otherwise try to read supported types
            try:
                df = read_any_file(p)
            except Exception as e:
                print(f'Warning: skipping {p} due to read error: {e}', file=sys.stderr)
                continue

            feats = extract_features(df)
            rows.append(feats)
            if infer_labels:
                labels.append(infer_label_from_path(p))
        except Exception as e:
            print(f'Warning: skipping {p} due to error: {e}', file=sys.stderr)
    X = pd.DataFrame(rows)
    y = pd.Series(labels) if infer_labels else None
    return X, y


def train_model(X, y, model_path: Path):
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)
    preds = clf.predict(X_val)
    print('\nValidation results:\n')
    print(classification_report(y_val, preds))
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, model_path)
    print(f'Model saved to {model_path}')
    return clf


def predict_files(X, model):
    preds = model.predict(X)
    return preds


def main():
    parser = argparse.ArgumentParser(description='Process accelerometer dataset')
    parser.add_argument('--task', choices=['train', 'predict', 'features'], required=True)
    parser.add_argument('--data-dir', required=True)
    parser.add_argument('--model-path', default='models/rf.pkl')
    parser.add_argument('--out', default='predictions.csv')
    parser.add_argument('--recursive', action='store_true')
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        print('data-dir not found:', data_dir)
        sys.exit(1)

    files = gather_files(data_dir, recursive=args.recursive)
    if not files:
        print('No CSV files found in', data_dir)
        sys.exit(1)

    print(f'Found {len(files)} files. Building dataset...')

    if args.task == 'train':
        X, y = build_dataset(files, infer_labels=True, data_dir=data_dir)
        if y is None or len(y) == 0:
            print('No labels inferred; please ensure files are organized in label folders or filenames contain _<label>')
            sys.exit(1)
        print('Feature matrix shape:', X.shape)
        train_model(X, y, Path(args.model_path))

    elif args.task == 'predict':
        X, _ = build_dataset(files, infer_labels=False, data_dir=data_dir)
        if X.empty:
            print('No features extracted')
            sys.exit(1)
        model = joblib.load(args.model_path)
        preds = predict_files(X, model)
        # Create output with filename and prediction
        out_df = pd.DataFrame({'file': [str(p) for p in files], 'prediction': preds})
        out_df.to_csv(args.out, index=False)
        print('Predictions written to', args.out)

    elif args.task == 'features':
        X, _ = build_dataset(files, infer_labels=False, data_dir=data_dir)
        out_features = Path(args.out)
        out_features.parent.mkdir(parents=True, exist_ok=True)
        X['file'] = [str(p) for p in files]
        X.to_csv(out_features, index=False)
        print('Features written to', out_features)


if __name__ == '__main__':
    main()
