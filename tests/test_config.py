import pytest
from pydantic import ValidationError

from app.config import Settings


def test_example_settings_load() -> None:
    settings = Settings(_env_file=".env.example")

    assert settings.groq_api_keys[0].weight == 1
    assert settings.read_timeout_seconds == 30


def test_cache_threshold_defaults_to_the_measured_value() -> None:
    assert Settings(_env_file=".env.example").cache_threshold == 0.95


def test_zero_cache_threshold_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CACHE_THRESHOLD", "0")

    with pytest.raises(ValidationError, match="cache_threshold"):
        Settings(_env_file=".env.example")


def test_zero_weight_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_API_KEYS", '[{"key":"test-key","weight":0}]')

    with pytest.raises(ValidationError, match="weight"):
        Settings(_env_file=".env.example")
