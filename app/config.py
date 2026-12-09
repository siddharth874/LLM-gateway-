from functools import lru_cache

from pydantic import BaseModel, Field, PositiveFloat, PositiveInt, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class ProviderKey(BaseModel):
    key: SecretStr = Field(min_length=1)
    weight: PositiveInt = 1


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", extra="ignore", hide_input_in_errors=True
    )

    gemini_api_keys: list[ProviderKey] = Field(min_length=1)
    groq_api_keys: list[ProviderKey] = Field(min_length=1)

    gemini_simple_model: str
    gemini_complex_model: str
    groq_simple_model: str
    groq_complex_model: str

    connect_timeout_seconds: PositiveFloat = 5
    read_timeout_seconds: PositiveFloat = 30
    # Measured on 24 prompt pairs: 0.95 gave no wrong hits, 0.92 gave two.
    cache_threshold: PositiveFloat = 0.95

    redis_url: SecretStr
    database_url: SecretStr


@lru_cache
def get_settings() -> Settings:
    return Settings()
