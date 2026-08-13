"""Persisted Random Forest pipeline loading and inference."""

from pathlib import Path

import joblib
import pandas as pd

from app.validation import FEATURES

LABELS = {0: ("normal", "Normal Operation"), 1: ("maintenance_required", "Maintenance Recommended")}


class MaintenancePredictor:
    def __init__(self, model_path):
        path = Path(model_path)
        if not path.is_file():
            raise RuntimeError("Model artifact not found. Run `python train.py` before starting the dashboard.")
        self.pipeline = joblib.load(path)
        if not all(hasattr(self.pipeline, name) for name in ("predict", "predict_proba", "classes_")):
            raise RuntimeError("Model artifact does not support required prediction operations.")

    def predict(self, features):
        frame = pd.DataFrame([features], columns=FEATURES)
        predicted_class = int(self.pipeline.predict(frame)[0])
        classes = list(self.pipeline.classes_)
        probabilities = self.pipeline.predict_proba(frame)[0]
        prediction, label = LABELS[predicted_class]
        return {
            "class": predicted_class, "prediction": prediction, "label": label,
            "confidence": float(probabilities[classes.index(predicted_class)]),
        }
