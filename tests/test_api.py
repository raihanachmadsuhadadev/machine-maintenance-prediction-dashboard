import pytest


def test_index_returns_200(client):
    assert client.get("/").status_code == 200


def test_valid_prediction_contract(client, valid_payload):
    response = client.post("/predict", json=valid_payload)
    body = response.get_json()
    assert response.status_code == 200
    assert body["prediction"] in {"normal", "maintenance_required"}
    assert body["label"] in {"Normal Operation", "Maintenance Recommended"}
    assert isinstance(body["confidence"], float) and 0 <= body["confidence"] <= 1
    assert body["message"] == "Prediction completed successfully."


@pytest.mark.parametrize("kwargs", [{}, {"json": []}, {"data": "{", "content_type": "application/json"}])
def test_invalid_json(client, kwargs):
    response = client.post("/predict", **kwargs)
    assert response.status_code == 400
    assert response.get_json() == {"error": "Invalid JSON request."}


def test_missing_required_field(client, valid_payload):
    valid_payload.pop("temperature_c")
    response = client.post("/predict", json=valid_payload)
    assert response.status_code == 422
    assert response.get_json() == {"error": "temperature_c is required."}


def test_non_numeric_and_boolean_rejected(client, valid_payload):
    valid_payload["temperature_c"] = True
    assert client.post("/predict", json=valid_payload).get_json() == {"error": "temperature_c must be a number."}


@pytest.mark.parametrize("field,value", [("temperature_c", 44), ("vibration_mm_s", 12.1), ("load_percentage", 101)])
def test_out_of_range_values(client, valid_payload, field, value):
    valid_payload[field] = value
    assert client.post("/predict", json=valid_payload).status_code == 422


def test_non_integer_error_count(client, valid_payload):
    valid_payload["error_count_30d"] = 2.5
    response = client.post("/predict", json=valid_payload)
    assert response.get_json() == {"error": "error_count_30d must be an integer."}


def test_unknown_fields_sorted(client, valid_payload):
    valid_payload.update({"zeta": 1, "alpha": 2})
    response = client.post("/predict", json=valid_payload)
    assert response.get_json() == {"error": "Unknown fields: alpha, zeta."}


def test_model_info_contract(client):
    response = client.get("/api/model-info")
    body = response.get_json()
    assert response.status_code == 200
    assert body["model"] == "Random Forest Classifier"
    assert body["features"] == ["temperature_c", "vibration_mm_s", "operating_hours", "load_percentage", "error_count_30d"]
    assert set(body["metrics"]) == {"accuracy", "precision", "recall", "f1_score"}
