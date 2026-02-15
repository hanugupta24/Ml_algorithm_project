import io
import os
import pickle
import traceback
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from celery import shared_task
from django.core.files.base import ContentFile
from django.core.files.storage import default_storage
from django.utils import timezone
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.feature_selection import SelectKBest, mutual_info_classif, mutual_info_regression
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, mean_squared_error,
    mean_absolute_error, r2_score, explained_variance_score, roc_auc_score, roc_curve
)
from sklearn.model_selection import RandomizedSearchCV, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from .models import Dataset, ModelTraining


def _sanitize_for_json(obj):
    """Convert any object to JSON-serializable format."""
    if obj is None:
        return None
    if isinstance(obj, (str, bool)):
        return obj
    if isinstance(obj, (int, np.integer, np.int64, np.int32)):
        return int(obj)
    if isinstance(obj, (float, np.floating, np.float64, np.float32)):
        if not np.isfinite(obj):
            return None
        return float(obj)
    if isinstance(obj, dict):
        return {str(k): _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(item) for item in obj]
    if isinstance(obj, (pd.Timestamp, pd.DatetimeIndex)):
        return str(obj)
    # For any other type, convert to string
    return str(obj)


def _read_datafile(path):
    ext = os.path.splitext(path)[1].lower()
    if ext in (".xlsx", ".xls"):
        return pd.read_excel(path)
    return pd.read_csv(path)


def _get_model(algorithm, problem_type):
    if algorithm == "XGBoost":
        try:
            from xgboost import XGBClassifier, XGBRegressor
            return XGBRegressor(n_estimators=100, verbosity=0, random_state=42) if problem_type == "regression" else XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric="logloss", verbosity=0, random_state=42)
        except Exception:
            algorithm = "GradientBoosting"

    if problem_type == "regression":
        mapping = {
            "RandomForest": RandomForestRegressor(n_estimators=100, random_state=42),
            "GradientBoosting": GradientBoostingRegressor(n_estimators=100, random_state=42),
            "LinearRegression": LinearRegression(),
            "Ridge": Ridge(),
            "Lasso": Lasso(),
            "SVR": SVR(),
            "KNN": KNeighborsRegressor(),
            "DecisionTree": DecisionTreeRegressor(random_state=42),
        }
    else:
        mapping = {
            "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42),
            "GradientBoosting": GradientBoostingClassifier(n_estimators=100, random_state=42),
            "LogisticRegression": LogisticRegression(max_iter=1000),
            "SVM": SVC(probability=True),
            "KNN": KNeighborsClassifier(),
            "DecisionTree": DecisionTreeClassifier(random_state=42),
            "NaiveBayes": GaussianNB(),
        }
    return mapping.get(algorithm, mapping.get("RandomForest"))


def _get_param_grid(algorithm, problem_type):
    """Return a small param grid for tuning."""
    grids = {
        "RandomForest": {"n_estimators": [50, 100, 200], "max_depth": [None, 5, 10]},
        "GradientBoosting": {"n_estimators": [50, 100], "max_depth": [3, 5], "learning_rate": [0.01, 0.1]},
        "LogisticRegression": {"C": [0.01, 0.1, 1, 10]},
        "KNN": {"n_neighbors": [3, 5, 7]},
        "XGBoost": {"n_estimators": [50, 100], "max_depth": [3, 5], "learning_rate": [0.01, 0.1]},
    }
    return grids.get(algorithm, {})


NEEDS_SCALING = {"LogisticRegression", "SVM", "SVR", "KNN", "Ridge", "Lasso", "LinearRegression"}
AUTO_CANDIDATES_CLF = ["RandomForest", "GradientBoosting", "LogisticRegression", "KNN", "DecisionTree"]
AUTO_CANDIDATES_REG = ["RandomForest", "GradientBoosting", "Ridge", "KNN", "DecisionTree"]


def _auto_select_best(X_train, y_train, problem_type):
    scoring = "accuracy" if problem_type != "regression" else "r2"
    candidates = AUTO_CANDIDATES_CLF if problem_type != "regression" else AUTO_CANDIDATES_REG
    cv_folds = min(3, max(2, len(X_train) // 10))
    results = {}
    best_algo = None
    best_score = -float("inf")
    for algo in candidates:
        try:
            model = _get_model(algo, problem_type)
            if algo in NEEDS_SCALING:
                scaler = StandardScaler()
                Xs = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns, index=X_train.index)
            else:
                Xs = X_train
            scores = cross_val_score(model, Xs, y_train, cv=cv_folds, scoring=scoring, n_jobs=1)
            mean_score = float(scores.mean())
            results[algo] = {"mean_score": round(mean_score, 4), "std_score": round(float(scores.std()), 4), "scores": [round(float(s), 4) for s in scores]}
            if mean_score > best_score:
                best_score = mean_score
                best_algo = algo
        except Exception:
            results[algo] = {"mean_score": None, "error": True}
    if best_algo is None:
        best_algo = "RandomForest"
    return best_algo, results


def _auto_select_best_with_sample(X_train, y_train, problem_type, sample_size=None):
    if sample_size and isinstance(sample_size, int) and 0 < sample_size < len(X_train):
        rs = np.random.RandomState(42)
        idx = rs.choice(len(X_train), sample_size, replace=False)
        Xs = X_train.iloc[idx]
        ys = pd.Series(y_train).iloc[idx]
    else:
        Xs = X_train
        ys = y_train
    return _auto_select_best(Xs, ys, problem_type)


def _sanitize_params(params_obj):
    from django.core.serializers.json import DjangoJSONEncoder
    def _clean(o):
        if o is None:
            return None
        if isinstance(o, (str, bool, int)):
            return o
        if isinstance(o, float):
            if not np.isfinite(o):
                return None
            return float(o)
        if isinstance(o, (np.integer, np.int64, np.int32)):
            return int(o)
        if isinstance(o, (np.floating, np.float64, np.float32)):
            if not np.isfinite(o):
                return None
            return float(o)
        if isinstance(o, dict):
            return {str(k): _clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [_clean(x) for x in o]
        return str(o)
    if not params_obj:
        return None
    cleaned = _clean(params_obj)
    json.dumps(cleaned, cls=DjangoJSONEncoder, allow_nan=False)
    return cleaned


def _compute_metrics(y_true, y_pred, model, X_test, problem_type, class_labels=None):
    metrics = {}
    if problem_type == "regression":
        metrics["r2"] = round(float(r2_score(y_true, y_pred)), 4)
        metrics["rmse"] = round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4)
        metrics["mae"] = round(float(mean_absolute_error(y_true, y_pred)), 4)
        metrics["explained_variance"] = round(float(explained_variance_score(y_true, y_pred)), 4)
        nonzero = y_true != 0
        if nonzero.any():
            mape = float(np.mean(np.abs((y_true[nonzero] - y_pred[nonzero]) / y_true[nonzero])))
            metrics["mape"] = round(mape, 4)
    else:
        metrics["accuracy"] = round(float(accuracy_score(y_true, y_pred)), 4)
        avg = "binary" if len(set(y_true)) == 2 else "weighted"
        metrics["precision"] = round(float(precision_score(y_true, y_pred, average=avg, zero_division=0)), 4)
        metrics["recall"] = round(float(recall_score(y_true, y_pred, average=avg, zero_division=0)), 4)
        metrics["f1_score"] = round(float(f1_score(y_true, y_pred, average=avg, zero_division=0)), 4)
        try:
            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(X_test)
                if len(set(y_true)) == 2:
                    metrics["roc_auc"] = round(float(roc_auc_score(y_true, proba[:, 1])), 4)
                else:
                    metrics["roc_auc"] = round(float(roc_auc_score(y_true, proba, multi_class="ovr", average="weighted")), 4)
        except Exception:
            pass
        cm = confusion_matrix(y_true, y_pred)
        metrics["confusion_matrix"] = cm.tolist()
        if class_labels and len(class_labels) == cm.shape[0]:
            report = classification_report(y_true, y_pred, target_names=class_labels, output_dict=True, zero_division=0)
        else:
            report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
        report_clean = {}
        for k, v in report.items():
            if isinstance(v, dict):
                report_clean[k] = {sub_k: round(float(sub_v), 4) if isinstance(sub_v, (float, np.floating)) else sub_v for sub_k, sub_v in v.items()}
            else:
                if isinstance(v, (float, np.floating)):
                    report_clean[k] = round(float(v), 4)
                else:
                    report_clean[k] = v
        metrics["classification_report"] = report_clean
        if class_labels:
            metrics["class_labels"] = class_labels
    if hasattr(model, "feature_importances_"):
        try:
            fi = model.feature_importances_
            fi_dict = {f"Feature {i}": round(float(v), 4) for i, v in enumerate(fi)}
            metrics["feature_importance"] = fi_dict
        except Exception:
            pass
    elif hasattr(model, "coef_"):
        try:
            coef = model.coef_
            if coef.ndim == 1:
                fi_dict = {f"Feature {i}": round(float(v), 4) for i, v in enumerate(coef)}
            else:
                fi_dict = {f"Feature {i}": round(float(np.mean(np.abs(coef[:, i]))), 4) for i in range(coef.shape[1])}
            metrics["feature_importance"] = fi_dict
        except Exception:
            pass
    sample_size = min(10, len(y_true))
    predictions_sample = {"actual": [float(v) for v in y_true[:sample_size]], "predicted": [float(v) for v in y_pred[:sample_size]]}
    metrics["predictions_sample"] = predictions_sample
    return metrics


def _generate_plots(model, X_test, y_test, y_pred, problem_type, training_id, class_labels, feature_names):
    plots = {}
    try:
        if hasattr(model, "feature_importances_"):
            fi = model.feature_importances_
            indices = np.argsort(fi)[::-1][:20]
            labels = [feature_names[i] if i < len(feature_names) else f"Feature {i}" for i in indices]
            plt.figure(figsize=(10, 6))
            plt.title("Feature Importance (Top 20)")
            plt.bar(range(len(indices)), fi[indices], tick_label=labels)
            plt.xticks(rotation=45, ha="right")
            plt.tight_layout()
            buf = io.BytesIO()
            plt.savefig(buf, format="png", dpi=100)
            buf.seek(0)
            path = f"plots/feature_importance_{training_id}.png"
            default_storage.save(path, ContentFile(buf.read()))
            plots["feature_importance"] = path
            plt.close()
        elif hasattr(model, "coef_"):
            coef = model.coef_
            if coef.ndim == 1:
                coef_vals = coef
            else:
                coef_vals = np.mean(np.abs(coef), axis=0)
            indices = np.argsort(np.abs(coef_vals))[::-1][:20]
            labels = [feature_names[i] if i < len(feature_names) else f"Feature {i}" for i in indices]
            plt.figure(figsize=(10, 6))
            plt.title("Feature Coefficients (Top 20)")
            plt.bar(range(len(indices)), coef_vals[indices], tick_label=labels)
            plt.xticks(rotation=45, ha="right")
            plt.tight_layout()
            buf = io.BytesIO()
            plt.savefig(buf, format="png", dpi=100)
            buf.seek(0)
            path = f"plots/feature_importance_{training_id}.png"
            default_storage.save(path, ContentFile(buf.read()))
            plots["feature_importance"] = path
            plt.close()
    except Exception:
        pass
    if problem_type == "regression":
        try:
            plt.figure(figsize=(8, 6))
            plt.scatter(y_test, y_pred, alpha=0.5, edgecolors="k", linewidths=0.5)
            plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--", lw=2)
            plt.xlabel("Actual")
            plt.ylabel("Predicted")
            plt.title("Predicted vs Actual")
            plt.tight_layout()
            buf = io.BytesIO()
            plt.savefig(buf, format="png", dpi=100)
            buf.seek(0)
            path = f"plots/predicted_vs_actual_{training_id}.png"
            default_storage.save(path, ContentFile(buf.read()))
            plots["predicted_vs_actual"] = path
            plt.close()
        except Exception:
            pass
        try:
            residuals = y_test - y_pred
            plt.figure(figsize=(8, 6))
            plt.scatter(y_pred, residuals, alpha=0.5, edgecolors="k", linewidths=0.5)
            plt.axhline(0, color="r", linestyle="--", lw=2)
            plt.xlabel("Predicted")
            plt.ylabel("Residuals")
            plt.title("Residual Plot")
            plt.tight_layout()
            buf = io.BytesIO()
            plt.savefig(buf, format="png", dpi=100)
            buf.seek(0)
            path = f"plots/residuals_{training_id}.png"
            default_storage.save(path, ContentFile(buf.read()))
            plots["residuals"] = path
            plt.close()
        except Exception:
            pass
    else:
        try:
            cm = confusion_matrix(y_test, y_pred)
            labels_display = class_labels if class_labels and len(class_labels) == cm.shape[0] else [str(i) for i in range(cm.shape[0])]
            plt.figure(figsize=(8, 6))
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels_display, yticklabels=labels_display)
            plt.xlabel("Predicted")
            plt.ylabel("Actual")
            plt.title("Confusion Matrix")
            plt.tight_layout()
            buf = io.BytesIO()
            plt.savefig(buf, format="png", dpi=100)
            buf.seek(0)
            path = f"plots/confusion_matrix_{training_id}.png"
            default_storage.save(path, ContentFile(buf.read()))
            plots["confusion_matrix"] = path
            plt.close()
        except Exception:
            pass
        if hasattr(model, "predict_proba") and len(set(y_test)) == 2:
            try:
                proba = model.predict_proba(X_test)[:, 1]
                fpr, tpr, _ = roc_curve(y_test, proba)
                auc = roc_auc_score(y_test, proba)
                plt.figure(figsize=(8, 6))
                plt.plot(fpr, tpr, label=f"AUC = {auc:.2f}", lw=2)
                plt.plot([0, 1], [0, 1], "k--", lw=2)
                plt.xlabel("False Positive Rate")
                plt.ylabel("True Positive Rate")
                plt.title("ROC Curve")
                plt.legend()
                plt.tight_layout()
                buf = io.BytesIO()
                plt.savefig(buf, format="png", dpi=100)
                buf.seek(0)
                path = f"plots/roc_curve_{training_id}.png"
                default_storage.save(path, ContentFile(buf.read()))
                plots["roc_curve"] = path
                plt.close()
            except Exception:
                pass
    return plots


@shared_task(bind=True)
def analyze_dataset(self, dataset_id):
    """Analyze dataset and extract metadata."""
    try:
        dataset = Dataset.objects.get(pk=dataset_id)
        dataset.status = "analyzing"
        dataset.save()
        
        file_path = dataset.file.path
        df = _read_datafile(file_path)
        
        dataset.rows_count = len(df)
        dataset.columns_count = len(df.columns)
        dataset.file_size = os.path.getsize(file_path)
        
        column_info = {}
        for col in df.columns:
            dtype = str(df[col].dtype)
            nunique = int(df[col].nunique())
            null_count = int(df[col].isnull().sum())
            column_info[str(col)] = {
                "dtype": dtype,
                "nunique": nunique,
                "null_count": null_count,
                "null_pct": round(100 * null_count / len(df), 2) if len(df) > 0 else 0
            }
        dataset.column_info = _sanitize_for_json(column_info)
        
        # Determine problem type based on target column
        if dataset.target_column and dataset.target_column in df.columns:
            target_col = dataset.target_column
            target_nunique = df[target_col].nunique()
            if df[target_col].dtype in ['int64', 'float64'] and target_nunique > 10:
                dataset.problem_type = "regression"
            else:
                dataset.problem_type = "classification"
        
        # Generate summary statistics
        summary_stats = {}
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        for col in numeric_cols:
            col_stats = {
                "mean": float(df[col].mean()) if not pd.isna(df[col].mean()) else None,
                "std": float(df[col].std()) if not pd.isna(df[col].std()) else None,
                "min": float(df[col].min()) if not pd.isna(df[col].min()) else None,
                "max": float(df[col].max()) if not pd.isna(df[col].max()) else None,
            }
            summary_stats[str(col)] = {k: round(v, 4) if v is not None else None for k, v in col_stats.items()}
        dataset.summary_stats = _sanitize_for_json(summary_stats)
        
        # Missing values
        missing_values = {}
        for col in df.columns:
            null_count = int(df[col].isnull().sum())
            if null_count > 0:
                missing_values[str(col)] = {
                    "count": null_count,
                    "pct": round(100 * null_count / len(df), 2)
                }
        dataset.missing_values = _sanitize_for_json(missing_values)
        
        # Preview data - ensure JSON serializable
        preview = df.head(10)
        preview_list = []
        for _, row in preview.iterrows():
            row_dict = {}
            for col in preview.columns:
                val = row[col]
                # Convert to JSON-serializable types
                if pd.isna(val):
                    row_dict[str(col)] = None
                elif isinstance(val, (np.integer, np.int64, np.int32)):
                    row_dict[str(col)] = int(val)
                elif isinstance(val, (np.floating, np.float64, np.float32)):
                    if np.isnan(val) or np.isinf(val):
                        row_dict[str(col)] = None
                    else:
                        row_dict[str(col)] = float(val)
                elif isinstance(val, (bool, np.bool_)):
                    row_dict[str(col)] = bool(val)
                else:
                    row_dict[str(col)] = str(val)
            preview_list.append(row_dict)
        dataset.preview_data = preview_list
        
        dataset.status = "ready"
        dataset.error_message = ""
        dataset.save()
        
    except Exception as e:
        dataset.status = "failed"
        dataset.error_message = f"{type(e).__name__}: {str(e)}\n{traceback.format_exc()}"
        dataset.save()


@shared_task(bind=True)
def train_model(self, training_id):
    """Train a machine learning model."""
    try:
        training = ModelTraining.objects.get(pk=training_id)
        training.status = "preprocessing"
        training.started_at = timezone.now()
        training.save()
        
        dataset = training.dataset
        file_path = dataset.file.path
        df = _read_datafile(file_path)
        target_col = training.target_column
        
        if target_col not in df.columns:
            raise ValueError(f"Target column '{target_col}' not found")
        
        X = df.drop(columns=[target_col])
        y = df[target_col]
        
        # Determine problem type
        if y.dtype == "object" or y.dtype.name == "category" or y.nunique() < 10:
            problem_type = "classification"
        else:
            problem_type = "regression"
        
        # Handle missing values
        numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()
        
        for col in numeric_cols:
            if X[col].isnull().any():
                X[col] = X[col].fillna(X[col].median())
        
        for col in categorical_cols:
            if X[col].isnull().any():
                mode = X[col].mode()
                X[col] = X[col].fillna(mode[0] if len(mode) > 0 else "missing")
        
        if y.isnull().any():
            mask = y.notna()
            X = X.loc[mask]
            y = y.loc[mask]
        
        # Encode categorical variables
        label_encoders = {}
        for col in categorical_cols:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
            label_encoders[col] = le
        
        # Encode target if classification
        target_le = None
        class_labels = None
        if problem_type == "classification":
            if y.dtype == "object" or y.dtype.name == "category":
                target_le = LabelEncoder()
                y = pd.Series(target_le.fit_transform(y.astype(str)), index=y.index)
                class_labels = list(target_le.classes_)
            else:
                class_labels = [str(c) for c in sorted(y.unique())]
        
        # Feature selection
        select_k = None
        if training.params and isinstance(training.params, dict):
            select_k = training.params.get("select_k")
        
        feature_names = list(X.columns)
        if select_k and isinstance(select_k, int) and 0 < select_k < X.shape[1]:
            try:
                score_func = mutual_info_regression if problem_type == "regression" else mutual_info_classif
                selector = SelectKBest(score_func=score_func, k=select_k)
                selector.fit(X, y)
                selected_mask = selector.get_support()
                feature_names = [f for f, s in zip(feature_names, selected_mask) if s]
                X = X[feature_names]
                training.selected_features = feature_names
                training.save()
            except Exception:
                pass
        
        # Train-test split
        test_size = training.test_size or 0.2
        stratify = y if problem_type == "classification" and y.nunique() > 1 and y.value_counts().min() >= 2 else None
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42, stratify=stratify)
        
        # Algorithm selection
        algo = training.algorithm or "RandomForest"
        auto_comparison = None
        
        if algo == "Auto":
            training.status = "training"
            training.save()
            
            sample_size = None
            try:
                sample_size = int(training.params.get("auto_sample")) if training.params and "auto_sample" in training.params else None
            except Exception:
                sample_size = None
            
            best_algo, auto_comparison = _auto_select_best_with_sample(X_train, y_train, problem_type, sample_size=sample_size)
            algo = best_algo
            training.algorithm = algo
            training.params = training.params or {}
            training.params["auto_select"] = True
            training.params["auto_comparison"] = auto_comparison
            training.params["auto_winner"] = algo
            
            try:
                training.params = _sanitize_params(training.params)
            except Exception:
                training.params = None
            
            training.save()
        
        # Scaling
        scaler = None
        if algo in NEEDS_SCALING:
            scaler = StandardScaler()
            X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns, index=X_train.index)
            X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns, index=X_test.index)
        else:
            X_train_scaled = X_train
            X_test_scaled = X_test
        
        # Training
        training.status = "training"
        training.save()
        
        model = _get_model(algo, problem_type)
        best_params = None
        
        if training.tuned:
            param_grid = _get_param_grid(algo, problem_type)
            if param_grid:
                try:
                    n_iter = min(8, max(1, sum(len(v) for v in param_grid.values())))
                    cv_folds = min(3, max(2, len(X_train) // 10))
                    search = RandomizedSearchCV(
                        model, param_grid, n_iter=n_iter, cv=cv_folds, 
                        random_state=42, n_jobs=1, 
                        scoring="r2" if problem_type == "regression" else "accuracy"
                    )
                    search.fit(X_train_scaled, y_train)
                    model = search.best_estimator_
                    best_params = search.best_params_
                except Exception:
                    model.fit(X_train_scaled, y_train)
            else:
                model.fit(X_train_scaled, y_train)
        else:
            model.fit(X_train_scaled, y_train)
        
        # Evaluation
        training.status = "evaluating"
        training.save()
        
        y_pred = model.predict(X_test_scaled)
        metrics = _compute_metrics(y_test, y_pred, model, X_test_scaled, problem_type, class_labels)
        
        # Cross-validation
        try:
            cv_folds = min(5, max(2, len(X_train) // 10))
            scoring = "r2" if problem_type == "regression" else "accuracy"
            cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=cv_folds, scoring=scoring)
            metrics["cv_scores"] = [round(float(s), 4) for s in cv_scores]
            metrics["cv_mean"] = round(float(cv_scores.mean()), 4) if len(cv_scores) else None
            metrics["cv_std"] = round(float(np.std(cv_scores)), 4) if len(cv_scores) else None
        except Exception:
            pass
        
        if best_params:
            metrics["best_params"] = {k: str(v) for k, v in best_params.items()}
        
        # Generate plots
        plots = _generate_plots(model, X_test_scaled, y_test, y_pred, problem_type, training.id, class_labels, feature_names)
        
        # Save model
        model_data = {
            "model": model,
            "scaler": scaler,
            "label_encoders": label_encoders,
            "target_encoder": target_le,
            "feature_names": feature_names,
            "target_column": target_col,
            "problem_type": problem_type
        }
        
        buf = io.BytesIO()
        pickle.dump(model_data, buf)
        buf.seek(0)
        training.model_file.save(f"model_{training.id}.pkl", ContentFile(buf.read()))
        
        # Update training object
        training.metrics = metrics
        training.plots = plots
        training.selected_features = feature_names
        training.params = training.params or {}
        
        if best_params:
            training.params["best_params"] = best_params
        
        training.params["problem_type"] = problem_type
        training.params["test_size"] = test_size
        training.params["n_train_samples"] = len(X_train)
        training.params["n_test_samples"] = len(X_test)
        training.params["n_features"] = len(feature_names)
        training.params["scaling_applied"] = algo in NEEDS_SCALING
        
        training.status = "completed"
        training.completed_at = timezone.now()
        training.error_message = ""
        training.save()
        
    except Exception as e:
        training.status = "failed"
        training.error_message = "{}: {}\n{}".format(type(e).__name__, str(e), traceback.format_exc())
        training.completed_at = timezone.now()
        training.save()