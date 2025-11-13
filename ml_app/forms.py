from django import forms


class UploadFilesForm(forms.Form):
    files = forms.FileField(widget=forms.ClearableFileInput(attrs={'multiple': True}), required=True)
    task = forms.ChoiceField(choices=[('features', 'Extract features'), ('train', 'Train model'), ('predict', 'Predict')], initial='features')
    # optional model upload for predict
    model = forms.FileField(required=False)
