import secrets

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient

from app.db import get_engine, settings
from app.main import app


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    """Run the actual app against a migrated, disposable database per test module."""
    with pytest.MonkeyPatch.context() as mp:
        url = "sqlite:///" + (tmp_path_factory.mktemp("db") / "tests.db").as_posix()
        mp.setenv("DATABASE_URL", url)
        mp.setenv("JWT_SECRET", secrets.token_hex(32))
        mp.setenv("RISK_MEDIUM", "0.3")
        mp.setenv("RISK_HIGH", "0.6")
        settings.cache_clear()
        get_engine.cache_clear()
        config = Config("alembic.ini")
        try:
            command.upgrade(config, "head")
            command.check(config)
            with TestClient(app) as session:
                yield session
            command.downgrade(config, "base")
        finally:
            get_engine().dispose()
            get_engine.cache_clear()
            settings.cache_clear()


@pytest.fixture(scope="module")
def signup(client):
    def register(name):
        data = {"username": name, "password": secrets.token_hex(16)}
        assert client.post("/auth/register", json=data).status_code == 201
        login = client.post("/auth/login", json=data)
        assert login.status_code == 200
        return {"Authorization": "Bearer " + login.json()["access_token"]}

    return register
