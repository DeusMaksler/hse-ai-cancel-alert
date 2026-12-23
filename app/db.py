from functools import lru_cache

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    database_url: str = "sqlite:///./cancel.db"
    jwt_secret: SecretStr
    access_token_minutes: int = Field(default=30, ge=1, le=1440)

    @field_validator("jwt_secret")
    @classmethod
    def validate_key(cls, key: SecretStr):
        if len(key.get_secret_value().strip()) < 32:
            raise ValueError("JWT_SECRET must contain at least 32 characters")
        return key


@lru_cache
def settings():
    return Settings()


def build_engine(url: str):
    engine = create_engine(url, pool_pre_ping=True)
    if engine.dialect.name == "sqlite":

        @event.listens_for(engine, "connect")
        def enable_foreign_keys(connection, _):
            connection.execute("PRAGMA foreign_keys=ON")

    return engine


@lru_cache
def get_engine():
    return build_engine(settings().database_url)


def get_db():
    with Session(get_engine()) as session:
        yield session
