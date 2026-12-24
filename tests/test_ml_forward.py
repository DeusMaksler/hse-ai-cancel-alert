"""End-to-end ML tests: real ``artifacts/model.joblib`` from Git, no skips.

Covers ``POST /forward`` (JWT-protected, returns ``HistoryItem``), ``GET /info``,
country "Unknown", and prediction consistency between ``PredictionService`` and the
persisted pipeline on 200 real rows;
a few have country, agent or company blanked on purpose.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.db import get_engine, settings
from app.main import app
from app.ml.features import build_features
from app.schemas import BookingInput
from app.services.prediction import PredictionService

SAMPLE = Path(__file__).with_name("data") / "hotels_sample.csv"

BOOKING = {
    "hotel": "Resort Hotel",
    "arrival_date": "2015-07-01",
    "lead_time": 342,
    "stays_in_week_nights": 4,
    "stays_in_weekend_nights": 0,
    "adults": 2,
    "children": 0,
    "babies": 0,
    "meal": "BB",
    "country": "PRT",
    "market_segment": "Direct",
    "distribution_channel": "Direct",
    "is_repeated_guest": 0,
    "previous_cancellations": 0,
    "previous_bookings_not_canceled": 0,
    "reserved_room_type": "A",
    "agent": None,
    "customer_type": "Transient",
    "adr": 120.0,
    "total_of_special_requests": 1,
    "has_company": False,
    "was_in_waiting_list": False,
}


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    import pytest

    with pytest.MonkeyPatch.context() as mp:
        url = "sqlite:///" + (tmp_path_factory.mktemp("db") / "tests.db").as_posix()
        mp.setenv("DATABASE_URL", url)
        mp.setenv("JWT_SECRET", "x" * 40)
        settings.cache_clear()
        get_engine.cache_clear()
        config = Config("alembic.ini")
        command.upgrade(config, "head")
        command.check(config)
        with TestClient(app) as session:
            yield session
        command.downgrade(config, "base")
        get_engine().dispose()
        get_engine.cache_clear()
        settings.cache_clear()


def signup(client, name):
    data = {"username": name, "password": "test-pass-123"}
    res = client.post("/auth/register", json=data)
    assert res.status_code == 201
    token = client.post("/auth/login", json=data).json()["access_token"]
    return {"Authorization": "Bearer " + token}


def test_info_endpoint(client):
    res = client.get("/info")
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["name"] == "cancel-alert-random-forest"
    assert body["version"] == "1.0.0"
    assert set(body["validation_metrics"]) == {"roc_auc", "pr_auc"}
    assert body["thresholds"] == {"medium": 0.3, "high": 0.6}
    assert "первых 60%" in body["training_scope"] or "first 60%" in body["training_scope"]
    assert body["limitations"]


def test_forward_and_history(client):
    headers = signup(client, "ml_user")
    res = client.post("/forward", json=BOOKING, headers=headers)
    assert res.status_code == 200, res.text
    item = res.json()
    assert set(item) >= {
        "id",
        "input_data",
        "cancel_probability",
        "risk_level",
        "model_version",
        "thresholds",
        "created_at",
    }
    assert item["input_data"]["country"] == "PRT"
    assert item["model_version"] == "1.0.0"
    assert item["risk_level"] in {"low", "medium", "high"}
    assert 0 <= item["cancel_probability"] <= 1

    history = client.get("/history", headers=headers).json()
    assert history["total"] == 1
    assert history["items"][0]["id"] == item["id"]

    res = client.post("/forward", json=BOOKING, headers={})
    assert res.status_code == 401


def test_forward_unknown_country(client):
    headers = signup(client, "unknown_user")
    payload = dict(BOOKING, country="Unknown")
    res = client.post("/forward", json=payload, headers=headers)
    assert res.status_code == 200, res.text
    assert res.json()["input_data"]["country"] == "Unknown"


def _to_booking(row) -> BookingInput:
    _MONTHS = {
        "January": 1,
        "February": 2,
        "March": 3,
        "April": 4,
        "May": 5,
        "June": 6,
        "July": 7,
        "August": 8,
        "September": 9,
        "October": 10,
        "November": 11,
        "December": 12,
    }
    month = _MONTHS[row["arrival_date_month"]]
    day = int(row["arrival_date_day_of_month"])
    arrival = f"{int(row['arrival_date_year'])}-{int(month):02d}-{day:02d}"
    return BookingInput(
        hotel=row["hotel"],
        arrival_date=arrival,
        lead_time=int(row["lead_time"]),
        stays_in_week_nights=int(row["stays_in_week_nights"]),
        stays_in_weekend_nights=int(row["stays_in_weekend_nights"]),
        adults=int(row["adults"]),
        children=int(row["children"]) if pd.notna(row["children"]) else 0,
        babies=int(row["babies"]) if pd.notna(row["babies"]) else 0,
        meal=row["meal"],
        country="Unknown" if pd.isna(row["country"]) else str(row["country"]),
        market_segment=row["market_segment"],
        distribution_channel=row["distribution_channel"],
        is_repeated_guest=int(row["is_repeated_guest"]),
        previous_cancellations=int(row["previous_cancellations"]),
        previous_bookings_not_canceled=int(row["previous_bookings_not_canceled"]),
        reserved_room_type=row["reserved_room_type"],
        agent=None if pd.isna(row["agent"]) else str(int(row["agent"])),
        customer_type=row["customer_type"],
        adr=float(row["adr"]),
        total_of_special_requests=int(row["total_of_special_requests"]),
        has_company=bool(pd.notna(row["company"])),
        was_in_waiting_list=bool(row["days_in_waiting_list"] > 0),
    )


def test_predict_consistency_on_real_sample():
    """Service predictions must match the persisted pipeline exactly (1e-9)."""
    cfg = settings()
    service = PredictionService.load(cfg.model_path, cfg.meta_path, cfg.risk_medium, cfg.risk_high)
    model = joblib.load(cfg.model_path)

    df = pd.read_csv(SAMPLE)
    valid = df.loc[
        (df["adults"] + df["children"].fillna(0) + df["babies"].fillna(0))
        .gt(0) & df["adr"].between(0, 1000)
    ].copy()
    assert len(valid) > 0, "sample has no valid rows"

    features = build_features(valid)
    probas = model.predict_proba(features)[:, 1]

    matched = 0
    for prob, (_, row) in zip(probas, valid.iterrows(), strict=False):
        try:
            booking = _to_booking(row)
        except ValidationError:
            continue
        forecast = service.predict(booking)
        assert abs(forecast.cancel_probability - prob) <= 1e-9
        matched += 1
    assert matched == len(valid), f"only {matched}/{len(valid)} rows converted to BookingInput"
