from django.test import TestCase, override_settings
from django.core.files.uploadedfile import SimpleUploadedFile

from .models import Dataset, ModelTraining
from .tasks import analyze_dataset, train_model


@override_settings(MEDIA_ROOT="/tmp/ml_platform_test_media", CELERY_TASK_ALWAYS_EAGER=True)
class CoreTasksTest(TestCase):
    def setUp(self):
        # Classification dataset with enough samples for stratified split
        csv = (
            b"feat1,feat2,feat3,target\n"
            b"1.0,2.0,0.5,0\n"
            b"2.0,1.0,0.3,1\n"
            b"3.0,3.0,0.8,0\n"
            b"4.0,5.0,0.2,1\n"
            b"5.0,2.0,0.6,0\n"
            b"6.0,3.0,0.9,1\n"
            b"7.0,4.0,0.4,0\n"
            b"8.0,1.0,0.7,1\n"
            b"9.0,6.0,0.1,0\n"
            b"10.0,2.0,0.5,1\n"
            b"1.5,3.0,0.3,0\n"
            b"2.5,4.0,0.8,1\n"
            b"3.5,5.0,0.2,0\n"
            b"4.5,6.0,0.6,1\n"
            b"5.5,1.0,0.9,0\n"
            b"6.5,2.0,0.4,1\n"
            b"7.5,3.0,0.7,0\n"
            b"8.5,4.0,0.1,1\n"
            b"9.5,5.0,0.5,0\n"
            b"10.5,6.0,0.3,1\n"
        )
        self.clf_file = SimpleUploadedFile("clf.csv", csv, content_type="text/csv")

        # Regression dataset
        reg_csv = (
            b"feat1,feat2,price\n"
            b"1.0,2.0,10.5\n"
            b"2.0,3.0,20.3\n"
            b"3.0,4.0,30.1\n"
            b"4.0,5.0,40.7\n"
            b"5.0,6.0,50.2\n"
            b"6.0,7.0,60.8\n"
            b"7.0,8.0,70.4\n"
            b"8.0,9.0,80.6\n"
            b"9.0,10.0,90.1\n"
            b"10.0,11.0,100.3\n"
            b"11.0,12.0,110.5\n"
            b"12.0,13.0,120.7\n"
        )
        self.reg_file = SimpleUploadedFile("reg.csv", reg_csv, content_type="text/csv")

    def test_analyze_dataset(self):
        ds = Dataset.objects.create(name="test_clf", file=self.clf_file)
        analyze_dataset(ds.id)
        ds.refresh_from_db()
        self.assertEqual(ds.status, "ready")
        self.assertEqual(ds.rows_count, 20)
        self.assertEqual(ds.columns_count, 4)
        self.assertIsNotNone(ds.column_info)
        self.assertIsNotNone(ds.preview_data)
        self.assertEqual(ds.problem_type, "classification")

    def test_train_classification_model(self):
        ds = Dataset.objects.create(
            name="clf_train", file=self.clf_file, problem_type="classification",
            column_info={"feat1": "float64", "feat2": "float64", "feat3": "float64", "target": "int64"},
            target_column="target", status="ready",
        )
        mt = ModelTraining.objects.create(
            dataset=ds, algorithm="RandomForest", target_column="target", status="pending",
        )
        train_model(mt.id)
        mt.refresh_from_db()
        self.assertEqual(mt.status, "completed", msg=mt.error_message)
        self.assertIsNotNone(mt.metrics)
        self.assertIn("accuracy", mt.metrics)
        self.assertIn("precision", mt.metrics)
        self.assertIn("f1_score", mt.metrics)
        self.assertIn("confusion_matrix", mt.metrics)

    def test_train_regression_model(self):
        ds = Dataset.objects.create(
            name="reg_train", file=self.reg_file, problem_type="regression",
            column_info={"feat1": "float64", "feat2": "float64", "price": "float64"},
            target_column="price", status="ready",
        )
        mt = ModelTraining.objects.create(
            dataset=ds, algorithm="RandomForest", target_column="price", status="pending",
        )
        train_model(mt.id)
        mt.refresh_from_db()
        self.assertEqual(mt.status, "completed", msg=mt.error_message)
        self.assertIsNotNone(mt.metrics)
        self.assertIn("r2", mt.metrics)
        self.assertIn("rmse", mt.metrics)
        self.assertIn("mae", mt.metrics)

    def test_train_with_tuning(self):
        ds = Dataset.objects.create(
            name="tuned", file=self.clf_file, problem_type="classification",
            column_info={"feat1": "float64", "feat2": "float64", "feat3": "float64", "target": "int64"},
            target_column="target", status="ready",
        )
        mt = ModelTraining.objects.create(
            dataset=ds, algorithm="LogisticRegression", target_column="target",
            status="pending", tuned=True,
        )
        train_model(mt.id)
        mt.refresh_from_db()
        self.assertEqual(mt.status, "completed", msg=mt.error_message)
        self.assertIn("best_params", mt.metrics)

    def test_multiple_algorithms(self):
        """Test that various algorithms complete without error."""
        algos = ["RandomForest", "GradientBoosting", "DecisionTree", "KNN"]
        for algo in algos:
            ds = Dataset.objects.create(
                name=f"test_{algo}", file=self.clf_file, problem_type="classification",
                column_info={"feat1": "float64", "feat2": "float64", "feat3": "float64", "target": "int64"},
                target_column="target", status="ready",
            )
            mt = ModelTraining.objects.create(
                dataset=ds, algorithm=algo, target_column="target", status="pending",
            )
            train_model(mt.id)
            mt.refresh_from_db()
            self.assertEqual(mt.status, "completed", msg=f"{algo} failed: {mt.error_message}")
