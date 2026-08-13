"""Strict JSON validation for machine telemetry."""

import math

FEATURES = [
    "temperature_c", "vibration_mm_s", "operating_hours",
    "load_percentage", "error_count_30d",
]
RANGES = {
    "temperature_c": (45, 110), "vibration_mm_s": (0.5, 12),
    "operating_hours": (100, 5000), "load_percentage": (20, 100),
    "error_count_30d": (0, 12),
}


def validate_telemetry(payload):
    if not isinstance(payload, dict):
        return None, "Invalid JSON request."
    unknown = sorted(set(payload) - set(FEATURES))
    if unknown:
        return None, f"Unknown fields: {', '.join(unknown)}."
    for field in FEATURES:
        if field not in payload:
            return None, f"{field} is required."

    normalized = {}
    for field in FEATURES:
        value = payload[field]
        if field == "error_count_30d":
            if isinstance(value, bool) or not isinstance(value, int):
                return None, f"{field} must be an integer."
        elif isinstance(value, bool) or not isinstance(value, (int, float)):
            return None, f"{field} must be a number."
        if not math.isfinite(float(value)):
            return None, f"{field} must be a finite number."
        minimum, maximum = RANGES[field]
        if not minimum <= value <= maximum:
            return None, f"{field} must be between {minimum} and {maximum}."
        normalized[field] = int(value) if field == "error_count_30d" else float(value)
    return normalized, None
