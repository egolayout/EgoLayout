"""Versioned participant controls; historical trial records stay unchanged."""
DEFAULT_LIMITS = {"practice": None, "A": 300, "B": 300, "C": 300, "D": 300}
RATING_KEYS = ("mental", "physical", "temporal", "performance")
RATING_SCHEMA = "adapted-four-items-0-10-v1"
UI_REVISION = "2026-10-23-anchored-bilingual-v1"

def validate_limits(value):
    if not isinstance(value, dict) or set(value) != set(DEFAULT_LIMITS):
        raise ValueError("Provide one practice limit and four condition limits.")
    if any(v is not None and (type(v) is not int or not 1 <= v <= 7200) for v in value.values()):
        raise ValueError("Time limits must be null (unlimited) or 1–7200 seconds.")
    return dict(value)
