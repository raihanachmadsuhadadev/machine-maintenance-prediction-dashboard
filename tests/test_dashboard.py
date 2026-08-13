def test_dashboard_contains_required_interface(client):
    html = client.get("/").get_data(as_text=True)
    required = [
        "MACHINE HEALTH", 'id="telemetry-form"', 'id="temperature_c"', 'id="vibration_mm_s"',
        'id="operating_hours"', 'id="load_percentage"', 'id="error_count_30d"',
        "RUN PREDICTION", "Prediction Result", "Recent Predictions", "Model Information",
        "dashboard.js", "styles.css",
    ]
    assert all(value in html for value in required)
