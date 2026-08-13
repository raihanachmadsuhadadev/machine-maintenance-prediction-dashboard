import json

import joblib
import pandas as pd
import pytest

from app import create_app
from train import FEATURES, build_pipeline


@pytest.fixture(scope="session")
def test_artifacts(tmp_path_factory):
    root = tmp_path_factory.mktemp("artifacts")
    X = pd.DataFrame([
        [60, 2, 500, 40, 0], [65, 2.5, 800, 45, 1], [70, 3, 1200, 55, 2],
        [75, 4, 1800, 60, 3], [92, 8, 3500, 85, 7], [96, 9, 4200, 93, 9],
        [102, 10, 4600, 95, 11], [106, 11, 4800, 98, 12],
    ], columns=FEATURES)
    y = [0, 0, 0, 0, 1, 1, 1, 1]
    model_path = root / "model.joblib"
    metrics_path = root / "metrics.json"
    joblib.dump(build_pipeline().fit(X, y), model_path)
    metrics_path.write_text(json.dumps({
        "model": "Random Forest Classifier", "dataset": "Synthetic Machine Telemetry Dataset",
        "dataset_rows": 8, "accuracy": .75, "precision": .8, "recall": .7,
        "f1_score": .7467, "training_samples": 6, "testing_samples": 2,
    }))
    return model_path, metrics_path


@pytest.fixture()
def app(test_artifacts):
    model_path, metrics_path = test_artifacts
    return create_app({"TESTING": True, "MODEL_PATH": model_path, "METRICS_PATH": metrics_path})


@pytest.fixture()
def client(app):
    return app.test_client()


@pytest.fixture()
def valid_payload():
    return {"temperature_c": 65, "vibration_mm_s": 2.0, "operating_hours": 900, "load_percentage": 45, "error_count_30d": 0}
