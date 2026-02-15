from django.db.models import Count, Q
from django.http import HttpResponse
from django.shortcuts import get_object_or_404, redirect, render
import json
from django.core.serializers.json import DjangoJSONEncoder
from math import isfinite
from django.urls import reverse
from django.views.generic import CreateView, ListView

from .forms import DatasetUploadForm, TrainingConfigForm
from .models import Dataset, ModelTraining
from .tasks import analyze_dataset, train_model


# ---------------------------------------------------------------------------
# Dashboard / Dataset list
# ---------------------------------------------------------------------------

class DatasetListView(ListView):
    model = Dataset
    template_name = "core/pages/dataset_list.html"
    context_object_name = "datasets"

    def get_template_names(self):
        if self.request.htmx:
            return ["core/partials/dataset_table.html"]
        return [self.template_name]

    def get_queryset(self):
        qs = super().get_queryset()
        problem_type = self.request.GET.get("problem_type")
        if problem_type:
            qs = qs.filter(problem_type=problem_type)
        status = self.request.GET.get("status")
        if status:
            qs = qs.filter(status=status)
        return qs

    def get_context_data(self, **kwargs):
        ctx = super().get_context_data(**kwargs)
        ctx["total_datasets"] = Dataset.objects.count()
        ctx["total_trainings"] = ModelTraining.objects.count()
        ctx["completed_trainings"] = ModelTraining.objects.filter(status="completed").count()
        ctx["ready_datasets"] = Dataset.objects.filter(status="ready").count()
        return ctx


# ---------------------------------------------------------------------------
# Dataset upload
# ---------------------------------------------------------------------------

class DatasetUploadView(CreateView):
    model = Dataset
    form_class = DatasetUploadForm
    template_name = "core/pages/upload.html"

    def form_valid(self, form):
        dataset = form.save()
        analyze_dataset.delay(dataset.id)
        if self.request.htmx:
            return render(self.request, "core/partials/upload_success.html", {"dataset": dataset})
        return redirect(reverse("core:dataset_detail", kwargs={"pk": dataset.pk}))


# ---------------------------------------------------------------------------
# Dataset detail
# ---------------------------------------------------------------------------

def dataset_detail(request, pk):
    dataset = get_object_or_404(Dataset, pk=pk)
    trainings = dataset.trainings.all()[:10]
    return render(request, "core/pages/dataset_detail.html", {
        "dataset": dataset,
        "trainings": trainings,
    })


# ---------------------------------------------------------------------------
# Dataset status (HTMX polling)
# ---------------------------------------------------------------------------

def dataset_status(request, pk):
    dataset = get_object_or_404(Dataset, pk=pk)
    return render(request, "core/partials/dataset_status.html", {"dataset": dataset})


# ---------------------------------------------------------------------------
# Dataset delete
# ---------------------------------------------------------------------------

def dataset_delete(request, pk):
    dataset = get_object_or_404(Dataset, pk=pk)
    if request.method == "POST":
        try:
            dataset.file.delete(save=False)
        except Exception:
            pass
        dataset.delete()
        if request.htmx:
            return HttpResponse(
                '<div class="alert alert-success">Dataset deleted.</div>',
                headers={"HX-Redirect": reverse("core:dataset_list")},
            )
        return redirect("core:dataset_list")
    return render(request, "core/pages/dataset_confirm_delete.html", {"dataset": dataset})


# ---------------------------------------------------------------------------
# Training configuration
# ---------------------------------------------------------------------------

def training_config(request, pk):
    dataset = get_object_or_404(Dataset, pk=pk)

    if dataset.status != "ready":
        return redirect("core:dataset_detail", pk=pk)

    if request.method == "POST":
        form = TrainingConfigForm(request.POST, dataset=dataset)
        if form.is_valid():
            algo = form.cleaned_data["algorithm"]
            target = form.cleaned_data["target_column"]
            tune = form.cleaned_data.get("tune", False)
            select_k = form.cleaned_data.get("select_k")
            test_size = form.cleaned_data.get("test_size", 0.2)
            auto_sample = form.cleaned_data.get("auto_sample")

            params = {}
            if select_k:
                params["select_k"] = select_k
            if auto_sample and isinstance(auto_sample, int) and auto_sample > 0:
                params["auto_sample"] = int(auto_sample)

            # sanitize params to ensure JSON validity before saving to DB
            def _clean_obj(obj):
                if obj is None:
                    return None
                if isinstance(obj, (str, bool, int)):
                    return obj
                if isinstance(obj, float):
                    if not isfinite(obj):
                        return None
                    return float(obj)
                if isinstance(obj, (list, tuple)):
                    return [_clean_obj(x) for x in obj]
                if isinstance(obj, dict):
                    return {str(k): _clean_obj(v) for k, v in obj.items()}
                return str(obj)

            def _sanitize_params(params_obj):
                if not params_obj:
                    return None
                cleaned = _clean_obj(params_obj)
                # validate JSON serializability
                json.dumps(cleaned, cls=DjangoJSONEncoder, allow_nan=False)
                return cleaned

            try:
                params_clean = _sanitize_params(params)
            except Exception:
                params_clean = None

            training = ModelTraining.objects.create(
                dataset=dataset,
                algorithm=algo,
                target_column=target,
                status="pending",
                tuned=tune,
                test_size=test_size,
                params=params_clean,
            )
            train_model.delay(training.id)
            return redirect("core:training_progress", pk=training.id)
    else:
        form = TrainingConfigForm(dataset=dataset)

    return render(request, "core/pages/training_config.html", {
        "dataset": dataset,
        "form": form,
    })


# ---------------------------------------------------------------------------
# Training progress (page + HTMX polling)
# ---------------------------------------------------------------------------

def training_progress(request, pk):
    training = get_object_or_404(ModelTraining, pk=pk)

    if request.htmx:
        if training.status == "completed":
            return render(request, "core/partials/training_complete.html", {"training": training})
        if training.status == "failed":
            return render(request, "core/partials/training_failed.html", {"training": training})
        return render(request, "core/partials/progress_bar.html", {"training": training})

    return render(request, "core/pages/training_progress.html", {"training": training})


# ---------------------------------------------------------------------------
# Training results
# ---------------------------------------------------------------------------

def training_results(request, pk):
    training = get_object_or_404(ModelTraining, pk=pk)
    if training.status != "completed":
        return redirect("core:training_progress", pk=training.id)

    metrics = training.metrics or {}
    plots = training.plots or {}
    params = training.params or {}

    # Prepare metrics for display
    primary_metrics = {}
    secondary_metrics = {}

    if training.dataset.problem_type == "regression":
        for key in ("r2", "rmse", "mae", "mape", "explained_variance"):
            if key in metrics:
                primary_metrics[key] = metrics[key]
    else:
        for key in ("accuracy", "precision", "recall", "f1_score", "roc_auc"):
            if key in metrics:
                primary_metrics[key] = metrics[key]

    if "cv_mean" in metrics:
        secondary_metrics["cv_mean"] = metrics["cv_mean"]
    if "cv_std" in metrics:
        secondary_metrics["cv_std"] = metrics["cv_std"]

    # Auto-select comparison data
    auto_comparison = params.get("auto_comparison", {})
    auto_winner = params.get("auto_winner", "")

    context = {
        "training": training,
        "dataset": training.dataset,
        "metrics": metrics,
        "primary_metrics": primary_metrics,
        "secondary_metrics": secondary_metrics,
        "plots": plots,
        "params": params,
        "feature_importance": metrics.get("feature_importance", {}),
        "confusion_matrix": metrics.get("confusion_matrix"),
        "class_labels": metrics.get("class_labels", []),
        "classification_report": metrics.get("classification_report", {}),
        "cv_scores": metrics.get("cv_scores", []),
        "predictions_sample": metrics.get("predictions_sample", {}),
        "best_params": metrics.get("best_params", {}),
        "auto_comparison": auto_comparison,
        "auto_winner": auto_winner,
        "is_auto": params.get("auto_select", False),
    }
    return render(request, "core/pages/training_results.html", context)


# ---------------------------------------------------------------------------
# Training delete
# ---------------------------------------------------------------------------

def training_delete(request, pk):
    training = get_object_or_404(ModelTraining, pk=pk)
    dataset_pk = training.dataset.pk
    if request.method == "POST":
        try:
            if training.model_file:
                training.model_file.delete(save=False)
        except Exception:
            pass
        training.delete()
        if request.htmx:
            return HttpResponse(
                headers={"HX-Redirect": reverse("core:dataset_detail", kwargs={"pk": dataset_pk})}
            )
        return redirect("core:dataset_detail", pk=dataset_pk)
    return redirect("core:dataset_detail", pk=dataset_pk)
