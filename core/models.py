from django.db import models
from django.utils import timezone


PROBLEM_TYPES = [
    ("classification", "Classification"),
    ("regression", "Regression"),
    ("other", "Other"),
]

DATASET_STATUS = [
    ("pending", "Pending Analysis"),
    ("analyzing", "Analyzing"),
    ("ready", "Ready"),
    ("failed", "Analysis Failed"),
]

TRAINING_STATUS = [
    ("pending", "Pending"),
    ("preprocessing", "Preprocessing"),
    ("training", "Training"),
    ("evaluating", "Evaluating"),
    ("completed", "Completed"),
    ("failed", "Failed"),
]

CLASSIFICATION_ALGORITHMS = [
    ("Auto", "Auto (Best Model)"),
    ("RandomForest", "Random Forest"),
    ("GradientBoosting", "Gradient Boosting"),
    ("XGBoost", "XGBoost"),
    ("LogisticRegression", "Logistic Regression"),
    ("SVM", "Support Vector Machine"),
    ("KNN", "K-Nearest Neighbors"),
    ("DecisionTree", "Decision Tree"),
    ("NaiveBayes", "Naive Bayes"),
    ("AdaBoost", "AdaBoost"),
]

REGRESSION_ALGORITHMS = [
    ("Auto", "Auto (Best Model)"),
    ("RandomForest", "Random Forest"),
    ("GradientBoosting", "Gradient Boosting"),
    ("XGBoost", "XGBoost"),
    ("LinearRegression", "Linear Regression"),
    ("Ridge", "Ridge Regression"),
    ("Lasso", "Lasso Regression"),
    ("SVR", "Support Vector Regression"),
    ("KNN", "K-Nearest Neighbors"),
    ("DecisionTree", "Decision Tree"),
    ("AdaBoost", "AdaBoost"),
]

ALL_ALGORITHMS = list(dict(CLASSIFICATION_ALGORITHMS + REGRESSION_ALGORITHMS).items())


class Dataset(models.Model):
    name = models.CharField(max_length=255)
    description = models.TextField(blank=True, default="")
    file = models.FileField(upload_to="datasets/")
    uploaded_at = models.DateTimeField(auto_now_add=True)
    file_size = models.BigIntegerField(null=True, blank=True)
    status = models.CharField(max_length=32, choices=DATASET_STATUS, default="pending")
    rows_count = models.IntegerField(null=True, blank=True)
    columns_count = models.IntegerField(null=True, blank=True)
    column_info = models.JSONField(null=True, blank=True)
    problem_type = models.CharField(max_length=32, choices=PROBLEM_TYPES, default="other")
    summary_stats = models.JSONField(null=True, blank=True)
    missing_values = models.JSONField(null=True, blank=True)
    preview_data = models.JSONField(null=True, blank=True)
    target_column = models.CharField(max_length=128, blank=True, default="")
    error_message = models.TextField(blank=True, default="")

    class Meta:
        ordering = ["-uploaded_at"]

    def __str__(self):
        return self.name

    @property
    def status_color(self):
        return {
            "pending": "secondary",
            "analyzing": "warning",
            "ready": "success",
            "failed": "danger",
        }.get(self.status, "secondary")

    @property
    def status_icon(self):
        return {
            "pending": "bi-hourglass-split",
            "analyzing": "bi-arrow-repeat",
            "ready": "bi-check-circle-fill",
            "failed": "bi-x-circle-fill",
        }.get(self.status, "bi-question-circle")

    @property
    def file_size_display(self):
        size = self.file_size
        if not size:
            try:
                size = self.file.size
            except Exception:
                return "-"
        if size < 1024:
            return f"{size} B"
        if size < 1024 * 1024:
            return f"{size / 1024:.1f} KB"
        return f"{size / (1024 * 1024):.1f} MB"

    @property
    def column_names(self):
        if self.column_info:
            return list(self.column_info.keys())
        return []


class ModelTraining(models.Model):
    dataset = models.ForeignKey(Dataset, on_delete=models.CASCADE, related_name="trainings")
    algorithm = models.CharField(max_length=128, default="RandomForest")
    target_column = models.CharField(max_length=128, blank=True)
    status = models.CharField(max_length=32, choices=TRAINING_STATUS, default="pending")
    created_at = models.DateTimeField(auto_now_add=True)
    started_at = models.DateTimeField(null=True, blank=True)
    completed_at = models.DateTimeField(null=True, blank=True)
    model_file = models.FileField(upload_to="models/", null=True, blank=True)
    metrics = models.JSONField(null=True, blank=True)
    plots = models.JSONField(null=True, blank=True)
    params = models.JSONField(null=True, blank=True)
    tuned = models.BooleanField(default=False)
    selected_features = models.JSONField(null=True, blank=True)
    error_message = models.TextField(blank=True, default="")
    test_size = models.FloatField(default=0.2)

    class Meta:
        ordering = ["-created_at"]

    def get_progress(self):
        progress_map = {
            "pending": 0,
            "preprocessing": 20,
            "training": 50,
            "evaluating": 80,
            "completed": 100,
            "failed": 0,
        }
        base = progress_map.get(self.status, 0)
        if self.status == "training" and self.started_at:
            elapsed = (timezone.now() - self.started_at).seconds
            extra = min(int((elapsed / 60) * 30), 29)
            return base + extra
        return base

    @property
    def status_color(self):
        return {
            "pending": "secondary",
            "preprocessing": "info",
            "training": "warning",
            "evaluating": "primary",
            "completed": "success",
            "failed": "danger",
        }.get(self.status, "secondary")

    @property
    def status_icon(self):
        return {
            "pending": "bi-hourglass-split",
            "preprocessing": "bi-gear-wide-connected",
            "training": "bi-cpu",
            "evaluating": "bi-graph-up",
            "completed": "bi-check-circle-fill",
            "failed": "bi-x-circle-fill",
        }.get(self.status, "bi-question-circle")

    @property
    def duration(self):
        if self.started_at and self.completed_at:
            seconds = (self.completed_at - self.started_at).total_seconds()
            if seconds < 60:
                return f"{seconds:.1f}s"
            return f"{seconds / 60:.1f}m"
        return "-"

    @property
    def primary_metric(self):
        if not self.metrics:
            return None
        if self.dataset.problem_type == "regression":
            val = self.metrics.get("r2")
            if val is not None:
                return {"name": "R² Score", "value": f"{val:.4f}"}
            val = self.metrics.get("rmse")
            if val is not None:
                return {"name": "RMSE", "value": f"{val:.4f}"}
        else:
            val = self.metrics.get("accuracy")
            if val is not None:
                return {"name": "Accuracy", "value": f"{val:.4f}"}
        return None

    @property
    def algorithm_display(self):
        algo_map = dict(CLASSIFICATION_ALGORITHMS + REGRESSION_ALGORITHMS)
        return algo_map.get(self.algorithm, self.algorithm)

    def __str__(self):
        return f"Training {self.pk} - {self.algorithm} on {self.dataset.name}"
