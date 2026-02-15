from django.urls import path

from . import views

app_name = "core"

urlpatterns = [
    # Dashboard
    path("", views.DatasetListView.as_view(), name="dataset_list"),

    # Dataset
    path("dataset/upload/", views.DatasetUploadView.as_view(), name="dataset_upload"),
    path("dataset/<int:pk>/", views.dataset_detail, name="dataset_detail"),
    path("dataset/<int:pk>/status/", views.dataset_status, name="dataset_status"),
    path("dataset/<int:pk>/delete/", views.dataset_delete, name="dataset_delete"),

    # Training
    path("dataset/<int:pk>/configure/", views.training_config, name="training_config"),
    path("training/<int:pk>/progress/", views.training_progress, name="training_progress"),
    path("training/<int:pk>/results/", views.training_results, name="training_results"),
    path("training/<int:pk>/delete/", views.training_delete, name="training_delete"),
]
