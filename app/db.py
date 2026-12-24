from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session


class DatabaseSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", hide_input_in_errors=True)
    database_url: str = "sqlite:///./cancel.db"


class Settings(DatabaseSettings):
    jwt_secret: SecretStr
    access_token_minutes: int = Field(default=30, ge=1, le=1440)

    model_path: Path = Path("artifacts/model.joblib")
    meta_path: Path = Path("artifacts/model_meta.json")
    threshold: float = Field(default=0.5, gt=0, lt=1)
    risk_medium: float = Field(default=0.3, gt=0, lt=1)
    risk_high: float = Field(default=0.6, gt=0, lt=1)

    @field_validator("jwt_secret")
    @classmethod
    def validate_key(cls, key: SecretStr):
        if len(key.get_secret_value().strip()) < 32:
            raise ValueError("JWT_SECRET must contain at least 32 characters")
        return key

    @model_validator(mode="after")
    def risk_thresholds_ordered(self):
        if self.risk_medium >= self.risk_high:
            raise ValueError("RISK_MEDIUM must be below RISK_HIGH")
        return self


@lru_cache
def settings():
    return Settings()


def build_engine(url: str):
    engine = create_engine(url, pool_pre_ping=True, hide_parameters=True)
    if engine.dialect.name == "sqlite":

        @event.listens_for(engine, "connect")
        def enable_foreign_keys(connection, _):
            connection.execute("PRAGMA foreign_keys=ON")

    return engine


@lru_cache
def get_engine():
    # Alembic needs only the database configuration, never the JWT signing key.
    return build_engine(DatabaseSettings().database_url)


def get_db():
    with Session(get_engine()) as session:
        yield session
