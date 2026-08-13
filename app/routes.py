"""Dashboard and JSON endpoints."""

from flask import Blueprint, current_app, jsonify, render_template, request

from app.validation import FEATURES, validate_telemetry

dashboard = Blueprint("dashboard", __name__)


@dashboard.get("/")
def index():
    return render_template("index.html")


@dashboard.post("/predict")
def predict():
    if not request.is_json:
        return jsonify(error="Invalid JSON request."), 400
    try:
        payload = request.get_json()
    except Exception:
        return jsonify(error="Invalid JSON request."), 400
    values, error = validate_telemetry(payload)
    if error:
        status = 400 if error == "Invalid JSON request." else 422
        return jsonify(error=error), status
    result = current_app.extensions["maintenance_predictor"].predict(values)
    return jsonify(
        prediction=result["prediction"], label=result["label"],
        confidence=round(result["confidence"], 4),
        message="Prediction completed successfully.",
    )


@dashboard.get("/api/model-info")
def model_info():
    metrics = current_app.extensions["model_metrics"]
    return jsonify(
        model=metrics["model"], dataset=metrics["dataset"],
        dataset_rows=metrics["dataset_rows"], features=FEATURES,
        target="maintenance_required",
        metrics={key: metrics[key] for key in ("accuracy", "precision", "recall", "f1_score")},
    )
