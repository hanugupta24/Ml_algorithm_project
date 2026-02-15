from django import forms
from django.conf import settings

from .models import (
    ALL_ALGORITHMS,
    CLASSIFICATION_ALGORITHMS,
    REGRESSION_ALGORITHMS,
    Dataset,
    ModelTraining,
)


class DatasetUploadForm(forms.ModelForm):
    class Meta:
        model = Dataset
        fields = ["name", "description", "file"]
        widgets = {
            "name": forms.TextInput(attrs={
                "class": "form-control",
                "placeholder": "e.g. Iris Dataset, Housing Prices...",
            }),
            "description": forms.Textarea(attrs={
                "class": "form-control",
                "rows": 2,
                "placeholder": "Optional description of your dataset...",
            }),
            "file": forms.ClearableFileInput(attrs={
                "class": "form-control",
                "accept": ".csv,.xlsx,.xls",
            }),
        }

    def clean_file(self):
        f = self.cleaned_data.get("file")
        if f:
            max_mb = int(getattr(settings, "MAX_UPLOAD_SIZE_MB", 100))
            if f.size > max_mb * 1024 * 1024:
                raise forms.ValidationError(f"File too large. Maximum size is {max_mb} MB.")
            ext = f.name.rsplit(".", 1)[-1].lower() if "." in f.name else ""
            if ext not in ("csv", "xlsx", "xls"):
                raise forms.ValidationError("Only CSV and Excel (.xlsx, .xls) files are accepted.")
        return f


class TrainingConfigForm(forms.Form):
    target_column = forms.ChoiceField(
        choices=[],
        widget=forms.Select(attrs={"class": "form-select"}),
        label="Target Column",
        help_text="The column you want to predict.",
    )
    algorithm = forms.ChoiceField(
        choices=[],
        widget=forms.Select(attrs={"class": "form-select"}),
        label="Algorithm",
    )
    test_size = forms.FloatField(
        initial=0.2,
        min_value=0.1,
        max_value=0.5,
        widget=forms.NumberInput(attrs={"class": "form-control", "step": "0.05"}),
        label="Test Split Ratio",
        help_text="Fraction of data reserved for testing (0.1 to 0.5).",
    )
    tune = forms.BooleanField(
        required=False,
        initial=False,
        widget=forms.CheckboxInput(attrs={"class": "form-check-input"}),
        label="Enable Hyperparameter Tuning",
        help_text="Uses RandomizedSearchCV to find optimal parameters. Takes longer.",
    )
    select_k = forms.IntegerField(
        required=False,
        min_value=1,
        widget=forms.NumberInput(attrs={"class": "form-control", "placeholder": "Leave blank to use all"}),
        label="Select Top K Features",
        help_text="Optional: select the K most important features before training.",
    )
    auto_sample = forms.IntegerField(
        required=False,
        min_value=0,
        initial=0,
        widget=forms.NumberInput(attrs={"class": "form-control", "placeholder": "0 (use all)"}),
        label="Auto subsample size",
        help_text="If >0, Auto (Best Model) will benchmark on a random sample of this many rows (faster).",
    )

    def __init__(self, *args, dataset=None, **kwargs):
        super().__init__(*args, **kwargs)

        if dataset and dataset.column_info:
            columns = list(dataset.column_info.keys())
            self.fields["target_column"].choices = [(c, c) for c in columns]
            if dataset.target_column and dataset.target_column in columns:
                self.fields["target_column"].initial = dataset.target_column

            # Filter algorithms based on problem type
            if dataset.problem_type == "regression":
                self.fields["algorithm"].choices = REGRESSION_ALGORITHMS
            elif dataset.problem_type == "classification":
                self.fields["algorithm"].choices = CLASSIFICATION_ALGORITHMS
            else:
                self.fields["algorithm"].choices = ALL_ALGORITHMS
        else:
            self.fields["algorithm"].choices = ALL_ALGORITHMS
