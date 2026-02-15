# ML Platform

A world-class machine learning platform built with **Django**, **HTMX**, **Alpine.js**, and **scikit-learn**. Upload datasets, automatically detect problem types, train models with 12+ algorithms, and visualize results — all from a beautiful modern UI.

## Features

- **Dataset Management** — Upload CSV/Excel files, auto-detect column types, problem type, and target column
- **12+ ML Algorithms** — Random Forest, XGBoost, Gradient Boosting, Logistic Regression, SVM, KNN, Decision Tree, Naive Bayes, AdaBoost, Linear/Ridge/Lasso Regression, SVR
- **Auto Problem Detection** — Automatically identifies classification vs regression tasks
- **Comprehensive Metrics** — Accuracy, Precision, Recall, F1, ROC AUC, R², RMSE, MAE, MAPE, cross-validation scores
- **Rich Visualizations** — Interactive Chart.js charts + matplotlib plots (confusion matrix, ROC curve, feature importance, predicted vs actual, residuals)
- **Hyperparameter Tuning** — Optional RandomizedSearchCV with algorithm-specific parameter grids
- **Feature Selection** — Optional SelectKBest with mutual information scoring
- **Real-time Progress** — HTMX-powered live progress tracking during training
- **Background Processing** — Celery tasks for non-blocking training (falls back to synchronous in dev)
- **Modern UI** — Beautiful, responsive design with Bootstrap 5, custom CSS, Alpine.js interactivity

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Backend | Django 4.2, Celery, Redis |
| Frontend | HTMX, Alpine.js, Bootstrap 5, Chart.js |
| ML | scikit-learn, XGBoost, pandas, numpy |
| Visualization | Chart.js (interactive), matplotlib + seaborn (static plots) |
| Database | PostgreSQL (production) / SQLite (development) |
| Deployment | Docker, Docker Compose, Gunicorn, WhiteNoise |

## Quick Start (Development)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run migrations
python manage.py migrate

# 3. Start the server
python manage.py runserver
```

Visit **http://127.0.0.1:8000/** — that's it! No Redis or Celery needed for development (tasks run synchronously via `CELERY_TASK_ALWAYS_EAGER=True`).

## Quick Start (Docker)

```bash
# Copy env file
cp .env.example .env

# Start all services
docker compose up --build
```

This starts Django, Celery worker, Redis, and PostgreSQL.

## Usage

1. **Upload** — Go to `/dataset/upload/` and upload a CSV or Excel file
2. **Analyze** — The system automatically analyzes the dataset (column types, statistics, problem type)
3. **Configure** — Choose target column, algorithm, and training options
4. **Train** — Click "Start Training" and watch real-time progress
5. **Results** — View comprehensive metrics, interactive charts, and download the trained model

## Project Structure

```
ml_platform/          # Django project settings + Celery config
core/                 # Main app
  models.py           # Dataset, ModelTraining models
  views.py            # All views (CBV + FBV, HTMX-aware)
  tasks.py            # Celery tasks (analyze_dataset, train_model)
  forms.py            # Dynamic forms with algorithm filtering
  urls.py             # URL patterns
  templates/core/     # All templates (pages + HTMX partials)
  templatetags/       # Custom template filters
static/css/           # Custom design system CSS
media/                # Uploaded files, trained models, plots
```

## Supported Algorithms

### Classification
Random Forest, Gradient Boosting, XGBoost, Logistic Regression, SVM, KNN, Decision Tree, Naive Bayes, AdaBoost

### Regression
Random Forest, Gradient Boosting, XGBoost, Linear Regression, Ridge, Lasso, SVR, KNN, Decision Tree, AdaBoost

## Running Tests

```bash
python manage.py test core -v2
```
