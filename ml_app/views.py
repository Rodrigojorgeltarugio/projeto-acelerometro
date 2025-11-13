from django.shortcuts import render
from django.conf import settings
from django.http import HttpResponse
from .forms import UploadFilesForm
from pathlib import Path
import uuid
import joblib
import os

# reuse processing functions from scripts
from scripts.process_dataset import build_dataset, train_model


def save_uploaded_files(file_list, dest_dir: Path):
    dest_dir.mkdir(parents=True, exist_ok=True)
    saved_paths = []
    for f in file_list:
        dest = dest_dir / f.name
        with open(dest, 'wb') as out:
            for chunk in f.chunks():
                out.write(chunk)
        saved_paths.append(dest)
    return saved_paths


def upload_view(request):
    if request.method == 'POST':
        form = UploadFilesForm(request.POST, request.FILES)
        if form.is_valid():
            files = request.FILES.getlist('files')
            task = form.cleaned_data['task']
            model_file = form.cleaned_data.get('model')

            upload_id = uuid.uuid4().hex
            upload_dir = Path(settings.MEDIA_ROOT) / 'uploads' / upload_id
            saved = save_uploaded_files(files, upload_dir)

            result = {}
            # handle model upload for predict
            model_path = None
            if model_file:
                model_dest = upload_dir / model_file.name
                with open(model_dest, 'wb') as out:
                    for chunk in model_file.chunks():
                        out.write(chunk)
                model_path = model_dest

            if task == 'features':
                X, _ = build_dataset(saved, infer_labels=False, tmp_extract_dir=upload_dir / 'tmp')
                out_file = upload_dir / 'features.csv'
                X['file'] = [str(p) for p in saved]
                X.to_csv(out_file, index=False)
                return HttpResponse(f'Features extracted: {out_file}', content_type='text/plain')

            if task == 'train':
                X, y = build_dataset(saved, infer_labels=True, tmp_extract_dir=upload_dir / 'tmp')
                if y is None or len(y) == 0:
                    return HttpResponse('No labels inferred for training', content_type='text/plain')
                model_dest = upload_dir / 'model.pkl'
                clf = train_model(X, y, model_dest)
                return HttpResponse(f'Model trained and saved to {model_dest}', content_type='text/plain')

            if task == 'predict':
                X, _ = build_dataset(saved, infer_labels=False, tmp_extract_dir=upload_dir / 'tmp')
                if X.empty:
                    return HttpResponse('No features extracted to predict', content_type='text/plain')
                if model_path is None:
                    # try default model location
                    default = Path(settings.BASE_DIR) / 'models' / 'rf.pkl'
                    if default.exists():
                        model_path = default
                if model_path is None or not Path(model_path).exists():
                    return HttpResponse('No model provided or found', content_type='text/plain')
                model = joblib.load(model_path)
                preds = model.predict(X)
                out_df = []
                for p, pr in zip(saved, preds):
                    out_df.append({'file': str(p), 'prediction': str(pr)})
                # write result
                import csv
                out_file = upload_dir / 'predictions.csv'
                with open(out_file, 'w', newline='', encoding='utf-8') as f:
                    writer = csv.DictWriter(f, fieldnames=['file', 'prediction'])
                    writer.writeheader()
                    writer.writerows(out_df)
                return HttpResponse(f'Predictions written to {out_file}', content_type='text/plain')

    else:
        form = UploadFilesForm()
    return render(request, 'ml_app/upload.html', {'form': form})
