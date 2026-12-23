"""Tests: train/serve consistency and API request validation."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.main import app
from app.ml.features import MONTHS, build_features
from app.schemas.prediction import BookingInput
from app.services.prediction import PredictionService

SERVICE_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = SERVICE_ROOT / "data" / "hotels.csv"
MODEL_PATH = SERVICE_ROOT / "artifacts" / "model.joblib"
META_PATH = SERVICE_ROOT / "artifacts" / "model_meta.json"

requires_artifacts = pytest.mark.skipif(
    not (MODEL_PATH.exists() and META_PATH.exists() and DATA_PATH.exists()),
    reason="artifacts or data are missing; run `python -m app.ml.train` first",
)


@pytest.fixture()
def client() -> TestClient:
    with TestClient(app) as test_client:
        yield test_client


def _arrival_date(row: pd.Series) -> dt.date:
    return dt.date(
        int(row["arrival_date_year"]),
        MONTHS[row["arrival_date_month"]],
        int(row["arrival_date_day_of_month"]),
    )


def _booking_from_row(row: pd.Series) -> BookingInput:
    agent = row["agent"]
    agent_str = None if pd.isna(agent) else str(int(agent))
    children = row["children"]
    return BookingInput(
        hotel=row["hotel"],
        arrival_date=_arrival_date(row),
        lead_time=int(row["lead_time"]),
        stays_in_week_nights=int(row["stays_in_week_nights"]),
        stays_in_weekend_nights=int(row["stays_in_weekend_nights"]),
        adults=int(row["adults"]),
        children=0 if pd.isna(children) else int(children),
        babies=int(row["babies"]),
        meal=row["meal"],
        country=row["country"],
        market_segment=row["market_segment"],
        distribution_channel=row["distribution_channel"],
        is_repeated_guest=int(row["is_repeated_guest"]),
        previous_cancellations=int(row["previous_cancellations"]),
        previous_bookings_not_canceled=int(row["previous_bookings_not_canceled"]),
        reserved_room_type=row["reserved_room_type"],
        agent=agent_str,
        customer_type=row["customer_type"],
        adr=float(row["adr"]),
        total_of_special_requests=int(row["total_of_special_requests"]),
        has_company=not pd.isna(row["company"]),
        was_in_waiting_list=bool(row["days_in_waiting_list"] > 0),
    )


@requires_artifacts
def test_train_serve_consistency() -> None:
    """Direct pipeline call and PredictionService must agree to 1e-9."""
    raw = pd.read_csv(DATA_PATH)
    features = build_features(raw)
    pipeline = joblib.load(MODEL_PATH)
    service = PredictionService.load(MODEL_PATH, META_PATH, threshold=0.5)

    picked: list[tuple[int, BookingInput]] = []
    for idx in features.index:
        row = raw.loc[idx]
        if pd.isna(row["country"]):
            continue
        try:
            picked.append((idx, _booking_from_row(row)))
        except ValidationError:
            continue
        if len(picked) == 200:
            break
    assert len(picked) == 200

    expected = pipeline.predict_proba(features.loc[[i for i, _ in picked]])[:, 1]
    for (_, booking), proba in zip(picked, expected, strict=True):
        result = service.predict(booking)
        assert abs(result.probability_cancel - float(proba)) <= 1e-9


@requires_artifacts
def test_info_endpoint(client: TestClient) -> None:
    response = client.get("/info")
    assert response.status_code == 200
    body = response.json()
    expected_keys = {
        "name",
        "version",
        "training_date",
        "features",
        "validation_metrics",
        "limitations",
    }
    assert expected_keys <= set(body)
    assert len(body["features"]) == 22


def _valid_payload() -> dict[str, object]:
    return {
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


@requires_artifacts
def test_forward_ok(client: TestClient) -> None:
    response = client.post("/forward", json=_valid_payload())
    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["probability_cancel"] <= 1.0
    assert isinstance(body["predicted_cancel"], bool)
    assert body["predicted_cancel"] == (body["probability_cancel"] >= body["threshold"])
    assert body["model_version"]


@requires_artifacts
def test_zero_guests_gives_422(client: TestClient) -> None:
    payload = _valid_payload()
    payload.update({"adults": 0, "children": 0, "babies": 0})
    assert client.post("/forward", json=payload).status_code == 422


@requires_artifacts
def test_negative_lead_time_gives_422(client: TestClient) -> None:
    payload = _valid_payload()
    payload["lead_time"] = -1
    assert client.post("/forward", json=payload).status_code == 422


@requires_artifacts
def test_unknown_hotel_gives_422(client: TestClient) -> None:
    payload = _valid_payload()
    payload["hotel"] = "Hostel"
    assert client.post("/forward", json=payload).status_code == 422
