import secrets
from datetime import UTC, datetime

import jwt
import pytest
from alembic import command
from alembic.config import Config
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel

from app.auth import DB, CurrentUser
from app.db import get_engine, settings
from app.history import save_prediction
from app.main import app
from app.schemas import Forecast


class Booking(BaseModel):
    lead_time: int


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    with pytest.MonkeyPatch.context() as mp:
        url = "sqlite:///" + (tmp_path_factory.mktemp("db") / "tests.db").as_posix()
        mp.setenv("DATABASE_URL", url)
        mp.setenv("JWT_SECRET", secrets.token_hex(32))
        settings.cache_clear()
        get_engine.cache_clear()
        config = Config("alembic.ini")
        command.upgrade(config, "head")
        command.check(config)
        api = FastAPI()

        @api.post("/test-predict")
        def predict(booking: Booking, db: DB, user: CurrentUser):
            result = Forecast(
                cancel_probability=0.7 if booking.lead_time else 0.1,
                thresholds={"medium": 0.3, "high": 0.7},
                model_version="test-v1",
            )
            return save_prediction(db, user, booking, result)

        api.mount("/", app)
        with TestClient(api) as session:
            yield session
        command.downgrade(config, "base")
        get_engine().dispose()
        get_engine.cache_clear()
        settings.cache_clear()


def signup(client, name):
    data = {"username": name, "password": "test-pass-123"}
    res = client.post("/auth/register", json=data)
    assert res.status_code == 201
    assert set(res.json()) == {"username", "id"}
    assert client.post("/auth/register", json=data).status_code == 409
    token = client.post("/auth/login", json=data).json()["access_token"]
    headers = {"Authorization": "Bearer " + token}
    assert client.get("/auth/me", headers=headers).json() == res.json()
    return headers


def test_auth(client):
    assert client.get("/history").status_code == 401
    assert client.delete("/history/1").status_code == 401
    assert client.post("/auth/register", json={}).status_code == 422
    signup(client, "manager")
    assert (
        client.post(
            "/auth/login", json={"username": "manager", "password": "wrong-pass"}
        ).status_code
        == 401
    )
    now = int(datetime.now(UTC).timestamp())
    key = settings().jwt_secret.get_secret_value()
    for secret, expiry in [(key, now - 30), (secrets.token_hex(32), now + 300)]:
        token = jwt.encode(
            {"sub": "1", "iat": now - 60, "exp": expiry}, secret, algorithm="HS256"
        )
        assert (
            client.get(
                "/history", headers={"Authorization": "Bearer " + token}
            ).status_code
            == 401
        )


def test_history(client):
    owner = signup(client, "alice")
    other = signup(client, "bob")
    for days in [0, 5]:
        res = client.post("/test-predict", json={"lead_time": days}, headers=owner)
        assert res.status_code == 200
    row = res.json()
    assert row["risk_level"] == "high"
    assert row["input_data"] == {"lead_time": 5}
    assert client.get("/history?limit=1", headers=owner).json() == {
        "total": 2,
        "items": [row],
    }
    assert (
        client.get("/history?offset=1", headers=owner).json()["items"][0]["risk_level"]
        == "low"
    )
    assert (
        client.get(
            "/history?risk_level=high&model_version=test-v1", headers=owner
        ).json()["total"]
        == 1
    )
    assert (
        client.get("/history?model_version=absent", headers=owner).json()["total"] == 0
    )
    assert client.get("/history?limit=0", headers=owner).status_code == 422
    assert client.get("/history", headers=other).json() == {"total": 0, "items": []}
    url = f"/history/{row['id']}"
    assert client.delete(url, headers=other).status_code == 404
    assert client.delete(url, headers=owner).status_code == 204
    assert client.delete(url, headers=owner).status_code == 404
    assert client.get("/history", headers=owner).json()["total"] == 1


def test_validation_does_not_echo_password(client):
    response = client.post(
        "/auth/register", json={"username": "user", "password": "p4ss!"}
    )
    assert response.status_code == 422
    assert "p4ss!" not in response.text


def test_openapi():
    paths = app.openapi()["paths"]
    assert paths["/history"]["get"]["security"]
    assert "/test-predict" not in paths


@pytest.mark.parametrize(
    ("probability", "expected"),
    [(0, "low"), (0.3, "medium"), (0.69, "medium"), (0.7, "high"), (1, "high")],
)
def test_thresholds(probability, expected):
    result = Forecast(
        cancel_probability=probability,
        model_version="example",
        thresholds={"medium": 0.3, "high": 0.7},
    )
    assert result.risk_level == expected


def test_demo_isolation(client):
    from scripts.seed_demo import seed_demo

    password = seed_demo("demo_test")
    assert password
    assert seed_demo("demo_test") is None
    data = {"username": "demo_test", "password": password}
    token = client.post("/auth/login", json=data).json()["access_token"]
    rows = client.get("/history", headers={"Authorization": "Bearer " + token}).json()[
        "items"
    ]
    assert [row["risk_level"] for row in rows] == ["high", "medium", "low"]
    assert all(row["model_version"] == "demo-synthetic-v1" for row in rows)


def test_failed_save_rolls_back(client):
    from pydantic import ValidationError
    from sqlalchemy import select
    from sqlalchemy.orm import Session

    from app.models import Prediction, User

    class InvalidBooking(BaseModel):
        nested: Booking

    headers = signup(client, "rollback_user")
    with Session(get_engine()) as db:
        user = db.scalar(select(User).where(User.username == "rollback_user"))
        forecast = Forecast(
            cancel_probability=0.25,
            model_version="demo",
            thresholds={"medium": 0.3, "high": 0.7},
        )
        with pytest.raises(ValidationError):
            save_prediction(
                db, user, InvalidBooking(nested=Booking(lead_time=7)), forecast
            )
        assert (
            db.scalar(select(Prediction).where(Prediction.user_id == user.id)) is None
        )
        save_prediction(db, user, Booking(lead_time=12), forecast)
    assert client.get("/history", headers=headers).json()["total"] == 1


def test_inactive_user(client):
    from sqlalchemy import select
    from sqlalchemy.orm import Session

    from app.models import User

    headers = signup(client, "disabled_user")
    with Session(get_engine()) as db:
        user = db.scalar(select(User).where(User.username == "disabled_user"))
        user.is_active = False
        db.commit()
    assert client.get("/history", headers=headers).status_code == 401
    assert (
        client.post(
            "/auth/login",
            json={"username": "disabled_user", "password": "test-pass-123"},
        ).status_code
        == 401
    )
