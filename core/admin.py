from django.contrib import admin
from .models import Dataset, ModelTraining


@admin.register(Dataset)
class DatasetAdmin(admin.ModelAdmin):
    list_display = ("id", "name", "status", "rows_count", "columns_count", "problem_type", "uploaded_at")
    list_filter = ("status", "problem_type")
    search_fields = ("name",)
    readonly_fields = ("uploaded_at", "file_size", "column_info", "summary_stats", "missing_values", "preview_data")


@admin.register(ModelTraining)
class ModelTrainingAdmin(admin.ModelAdmin):
    list_display = ("id", "dataset", "algorithm", "target_column", "status", "tuned", "created_at", "duration")
    list_filter = ("status", "algorithm", "tuned")
    search_fields = ("dataset__name",)
    readonly_fields = ("created_at", "started_at", "completed_at", "metrics", "plots", "selected_features")

    @admin.display(description="Duration")
    def duration(self, obj):
        return obj.duration
