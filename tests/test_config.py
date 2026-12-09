import pytest
from pydantic import ValidationError

from app.config import Settings


def test_example_settings_load() -> None:
    settings = Settings(_env_file=".env.example")

    assert settings.groq_api_keys[0].weight == 1
    assert settings.read_timeout_seconds == 30


def test_zero_weight_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_API_KEYS", '[{"key":"test-key","weight":0}]')

    with pytest.raises(ValidationError, match="weight"):
        Settings(_env_file=".env.example")
