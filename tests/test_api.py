"""Exercise the public API without replacing its model or authentication."""

import secrets

import pytest
from argon2 import PasswordHasher
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db import Settings, get_engine
from app.models import Prediction, User
from app.schemas import BookingInput


@pytest.fixture
def booking():
    return BookingInput.model_json_schema()["example"]


@pytest.fixture(scope="module")
def headers(signup):
    return signup("validation_user")


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("lead_time", -1),
        ("lead_time", True),
        ("lead_time", 2**64),
        ("adults", 0),
        ("children", -1),
        ("stays_in_week_nights", 1.5),
        ("arrival_date", "2026-02-29"),
        ("hotel", "Unknown"),
        ("country", "portugal"),
        ("adr", -0.01),
        ("adr", 1000.01),
        ("agent", "12a"),
        ("agent", str(2**63)),
        ("agent", "1" * 23),
        ("is_canceled", 1),
        ("reservation_status", "Canceled"),
        ("reservation_status_date", "2015-07-01"),
        ("assigned_room_type", "B"),
        ("booking_changes", 2),
        ("days_in_waiting_list", 1),
        ("user_id", 1),
        ("cancel_probability", 0.9),
    ],
)
def test_invalid_booking_is_not_saved(client, headers, booking, field, value):
    booking[field] = value
    response = client.post("/forward", headers=headers, json=booking)
    assert response.status_code == 422
    error = response.json()["detail"][0]
    assert error["loc"] == (["body"] if field == "adults" else ["body", field])
    assert "input" not in error
    assert client.get("/history", headers=headers).json() == {"total": 0, "items": []}


def test_missing_field(client, booking, headers):
    del booking["arrival_date"]
    response = client.post("/forward", headers=headers, json=booking)
    assert response.status_code == 422
    assert response.json()["detail"][0]["type"] == "missing"


@pytest.mark.parametrize("query", ["limit=101", "offset=-1", "model_version=", "risk_level=bad"])
def test_invalid_filters(client, headers, query):
    assert client.get("/history?" + query, headers=headers).status_code == 422


@pytest.mark.parametrize("auth", [None, "Bearer invalid"])
def test_private_endpoints_require_jwt(client, booking, auth):
    headers = {"Authorization": auth} if auth else {}
    for response in (
        client.get("/auth/me", headers=headers),
        client.post("/forward", headers=headers, json=booking),
        client.get("/history", headers=headers),
        client.delete("/history/1", headers=headers),
    ):
        assert response.status_code == 401
        assert response.headers["www-authenticate"] == "Bearer"


def test_disabled_account_cannot_use_an_existing_token(client, signup, booking):
    headers = signup("inactive_owner")
    saved = client.post("/forward", headers=headers, json=booking)
    assert saved.status_code == 200
    prediction_id = saved.json()["id"]
    uid = client.get("/auth/me", headers=headers).json()["id"]
    with Session(get_engine()) as db:
        db.get(User, uid).is_active = False
        db.commit()

    for response in (
        client.get("/auth/me", headers=headers),
        client.post("/forward", headers=headers, json=booking),
        client.get("/history", headers=headers),
        client.delete(f"/history/{prediction_id}", headers=headers),
    ):
        assert response.status_code == 403
        assert response.json() == {"detail": "Учётная запись отключена"}
        assert "www-authenticate" not in response.headers

    with Session(get_engine()) as db:
        ids = db.scalars(select(Prediction.id).where(Prediction.user_id == uid)).all()
        assert ids == [prediction_id]


def test_registration_stores_only_password_hash(client):
    password = secrets.token_hex(16)
    data = {"username": "hash_check", "password": password}
    response = client.post("/auth/register", json=data)
    assert response.status_code == 201
    assert set(response.json()) == {"id", "username"}
    with Session(get_engine()) as db:
        stored = db.scalar(select(User.password_hash).where(User.username == data["username"]))
        assert stored != password
        assert PasswordHasher().verify(stored, password)


def test_prediction_lifecycle(client, booking, signup):
    owner = signup("booking_owner")
    other = signup("other_guest")
    items = []
    for adr in (0, 1000):
        response = client.post("/forward", headers=owner, json=dict(booking, adr=adr, agent="123"))
        assert response.status_code == 200
        items.append(response.json())
    first, last = items
    assert last["id"] != first["id"]
    page = client.get("/history?offset=1&limit=1", headers=owner).json()
    assert page == {"total": 2, "items": [first]}
    filters = {field: last[field] for field in ("risk_level", "model_version")}
    filtered = client.get("/history", headers=owner, params=filters).json()
    expected = [item for item in reversed(items) if item["risk_level"] == last["risk_level"]]
    assert filtered == {"total": len(expected), "items": expected}

    url = f"/history/{last['id']}"
    assert client.get("/history", headers=other).json() == {"total": 0, "items": []}
    assert client.delete(url, headers=other).status_code == 404
    assert client.delete(url, headers=owner).status_code == 204
    assert client.delete(url, headers=owner).status_code == 404
    assert client.get("/history", headers=owner).json() == {"total": 1, "items": [first]}


def test_openapi_contract(client):
    assert client.get("/docs").status_code == 200
    paths = client.get("/openapi.json").json()["paths"]
    for path in ("/health", "/info"):
        assert not paths[path]["get"].get("security")
    assert "503" in paths["/health"]["get"]["responses"]
    protected = [
        ("/auth/me", "get"),
        ("/forward", "post"),
        ("/history", "get"),
        ("/history/{prediction_id}", "delete"),
    ]
    for path, method in protected:
        operation = paths[path][method]
        assert operation["security"] == [{"HTTPBearer": []}]
        assert "401" in operation["responses"]
        assert "403" in operation["responses"]
    assert client.get("/info").json()["description"]


def test_reject_short_jwt_secret_without_printing_it():
    short = secrets.token_hex(8)
    with pytest.raises(ValidationError) as error:
        Settings(jwt_secret=short)
    assert "JWT_SECRET" in str(error.value)
    assert short not in str(error.value)
