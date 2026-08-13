# Machine Maintenance Predictor

## Overview

Machine Maintenance Predictor is an Intermediate AI/ML + Web Integration Mini Project combining a persisted scikit-learn model, Flask backend, Jinja template, and interactive Vanilla JavaScript dashboard.

## Problem Statement

The model predicts whether synthetic machine telemetry indicates **Normal Operation** or **Maintenance Recommended**. It is a technical demonstration only.

## Dataset

`data/machine_telemetry.csv` contains 300 deterministic synthetic records: 180 normal and 120 maintenance samples. It contains no missing values, duplicates, real company/equipment telemetry, or personal data.

## Features and Target

Features: `temperature_c`, `vibration_mm_s`, `operating_hours`, `load_percentage`, and `error_count_30d`.

Target: `maintenance_required`, where `0` means Normal Operation and `1` means Maintenance Recommended.

## Machine Learning Workflow

```text
machine_telemetry.csv -> train.py -> Stratified Train/Test Split
-> Random Forest Pipeline -> Evaluation -> joblib -> Flask
-> Web Dashboard -> Prediction
```

## Model

The single model is a Random Forest Classifier with 150 trees and `random_state=42`. It supports nonlinear tabular patterns and `predict_proba`. Scaling is unnecessary for this tree-based baseline.

## Training

```powershell
python train.py
```

Training is deliberately separate from serving; the dashboard never trains the model.

## Evaluation Metrics

Latest verified held-out results:

| Metric | Value |
| --- | ---: |
| Accuracy | 0.7500 |
| Precision | 0.8000 |
| Recall | 0.5000 |
| F1 Score | 0.6154 |

## Model Persistence

`artifacts/maintenance_model.joblib` contains the complete trained sklearn Pipeline and is loaded once during Flask startup.

## Web Architecture

```text
Browser -> Flask/Jinja -> Vanilla JavaScript fetch -> POST /predict
        -> loaded model -> JSON -> dashboard result and temporary history
```

## Endpoints

- `GET /`
- `POST /predict`
- `GET /api/model-info`

## Prediction Request

```json
{
  "temperature_c": 96,
  "vibration_mm_s": 9.2,
  "operating_hours": 4200,
  "load_percentage": 93,
  "error_count_30d": 9
}
```

## Prediction Response

Actual response from the latest runtime verification:

```json
{
  "prediction": "maintenance_required",
  "label": "Maintenance Recommended",
  "confidence": 0.8733,
  "message": "Prediction completed successfully."
}
```

## Confidence

Confidence is the fitted model's `predict_proba` value for the predicted class. It is not guaranteed correctness.

## Prediction History

Recent predictions exist only in a browser-memory array, are capped at five entries, and clear on page reload. No database, Flask session, `localStorage`, or `sessionStorage` is used.

## Model Information

The dashboard fetches model metadata and actual metrics from `/api/model-info`. Flask reads them once from `artifacts/metrics.json` at startup.

## Project Structure

```text
machine-maintenance-prediction-dashboard/
├── app/
│   ├── __init__.py
│   ├── routes.py
│   ├── predictor.py
│   └── validation.py
├── templates/index.html
├── static/
│   ├── css/styles.css
│   └── js/dashboard.js
├── data/machine_telemetry.csv
├── artifacts/
│   ├── maintenance_model.joblib
│   └── metrics.json
├── tests/
│   ├── conftest.py
│   ├── test_api.py
│   ├── test_training.py
│   └── test_dashboard.py
├── screenshots/.gitkeep
├── train.py
├── run.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Testing

```powershell
pytest -q
```

The latest verified run passed 21 tests.

## Getting Started

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python train.py
python run.py
```

Open `http://127.0.0.1:5000`. If port 5000 is unavailable:

```powershell
$env:PORT=5055
python run.py
```

## Screenshots

### Dashboard Overview

![Dashboard Overview](./screenshots/dashboard-overview.png)

### Maintenance Prediction

![Maintenance Prediction](./screenshots/maintenance-result.png)

### Prediction History

![Prediction History](./screenshots/prediction-history.png)

No fake screenshots are included; these paths are prepared for manual captures.

## Limitations

- Synthetic, small dataset and a single baseline model
- No live sensors or real industrial calibration
- Predictions may be incorrect
- No persistent prediction history
- Not intended for real safety-critical maintenance decisions

## Project Scope

The Mini Project intentionally excludes authentication, databases, persistent history, frontend frameworks, advanced ML, model explainability, and deployment.

This project uses synthetic telemetry and is intended only for machine-learning and web-integration practice. It should not be used as a real industrial safety or maintenance decision system.
