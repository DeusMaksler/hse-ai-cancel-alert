"""Application settings loaded from the environment (pydantic-settings)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

SERVICE_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Runtime configuration; every field can be overridden via env vars."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    model_path: Path = SERVICE_ROOT / "artifacts" / "model.joblib"
    meta_path: Path = SERVICE_ROOT / "artifacts" / "model_meta.json"
    threshold: float = 0.5


@lru_cache
def get_settings() -> Settings:
    """Return the cached settings instance."""
    return Settings()
