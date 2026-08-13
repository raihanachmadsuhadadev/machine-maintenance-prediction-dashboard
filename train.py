"""Train and persist the machine-maintenance classifier."""

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "machine_telemetry.csv"
MODEL_PATH = ROOT / "artifacts" / "maintenance_model.joblib"
METRICS_PATH = ROOT / "artifacts" / "metrics.json"
FEATURES = ["temperature_c", "vibration_mm_s", "operating_hours", "load_percentage", "error_count_30d"]
TARGET = "maintenance_required"
REQUIRED_COLUMNS = [*FEATURES, TARGET]


def load_and_validate_dataset(path=DATA_PATH):
    data = pd.read_csv(path)
    if list(data.columns) != REQUIRED_COLUMNS:
        raise ValueError(f"Dataset columns must be exactly: {', '.join(REQUIRED_COLUMNS)}")
    if data.isna().any().any():
        raise ValueError("Dataset must not contain missing values.")
    if data.duplicated().any():
        raise ValueError("Dataset must not contain duplicate rows.")
    if set(data[TARGET]) != {0, 1}:
        raise ValueError("Target must contain both binary classes 0 and 1 only.")
    return data


def build_pipeline():
    return Pipeline([("classifier", RandomForestClassifier(n_estimators=150, random_state=42, class_weight=None))])


def calculate_metrics(actual, predicted):
    return {
        "accuracy": float(accuracy_score(actual, predicted)),
        "precision": float(precision_score(actual, predicted, zero_division=0)),
        "recall": float(recall_score(actual, predicted, zero_division=0)),
        "f1_score": float(f1_score(actual, predicted, zero_division=0)),
    }


def main():
    print("=" * 40 + "\nMACHINE MAINTENANCE MODEL TRAINING\n" + "=" * 40)
    data = load_and_validate_dataset()
    counts = data[TARGET].value_counts()
    print(f"\n[1] Loading Dataset\nRows    : {len(data)}\nColumns : {len(data.columns)}")
    print(f"\nClass Distribution:\nNormal Operation         : {counts[0]}\nMaintenance Recommended : {counts[1]}")
    X_train, X_test, y_train, y_test = train_test_split(
        data[FEATURES], data[TARGET], test_size=0.2, random_state=42, stratify=data[TARGET]
    )
    print(f"\n[2] Splitting Dataset\nTraining samples : {len(X_train)}\nTesting samples  : {len(X_test)}")
    print("\n[3] Training Model")
    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)
    print("Model: Random Forest Classifier\nTraining completed.")
    metrics = calculate_metrics(y_test, pipeline.predict(X_test))
    print("\n[4] Model Evaluation")
    print(f"Accuracy  : {metrics['accuracy']:.4f}\nPrecision : {metrics['precision']:.4f}\nRecall    : {metrics['recall']:.4f}\nF1 Score  : {metrics['f1_score']:.4f}")
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    payload = {
        "model": "Random Forest Classifier", "dataset": "Synthetic Machine Telemetry Dataset",
        "dataset_rows": len(data), **{key: round(value, 6) for key, value in metrics.items()},
        "training_samples": len(X_train), "testing_samples": len(X_test),
    }
    METRICS_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    loaded = joblib.load(MODEL_PATH)
    sample = pd.DataFrame([[96, 9.2, 4200, 93, 9]], columns=FEATURES)
    loaded.predict(sample); loaded.predict_proba(sample)
    print("\n[5] Saving Artifacts\nSaved: artifacts/maintenance_model.joblib\nSaved: artifacts/metrics.json")
    print("Artifact reload, predict, and predict_proba verified.\n\nTraining completed successfully.")


if __name__ == "__main__":
    main()
