"""Flask application factory."""

import json
from pathlib import Path

from flask import Flask

from app.predictor import MaintenancePredictor
from app.routes import dashboard

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def create_app(test_config=None):
    app = Flask(__name__, template_folder=str(PROJECT_ROOT / "templates"), static_folder=str(PROJECT_ROOT / "static"))
    app.config.from_mapping(
        MODEL_PATH=PROJECT_ROOT / "artifacts" / "maintenance_model.joblib",
        METRICS_PATH=PROJECT_ROOT / "artifacts" / "metrics.json",
    )
    if test_config:
        app.config.update(test_config)
    metrics_path = Path(app.config["METRICS_PATH"])
    if not metrics_path.is_file():
        raise RuntimeError("Metrics artifact not found. Run `python train.py` before starting the dashboard.")
    app.extensions["maintenance_predictor"] = MaintenancePredictor(app.config["MODEL_PATH"])
    app.extensions["model_metrics"] = json.loads(metrics_path.read_text(encoding="utf-8"))
    app.register_blueprint(dashboard)
    return app
