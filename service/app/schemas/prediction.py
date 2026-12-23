"""Pydantic schemas for the Cancel Alert API."""

from __future__ import annotations

import datetime as dt
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class BookingInput(BaseModel):
    """A confirmed hotel booking as known at booking time."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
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
        }
    )

    hotel: Literal["Resort Hotel", "City Hotel"]
    arrival_date: dt.date
    lead_time: int = Field(ge=0)
    stays_in_week_nights: int = Field(ge=0)
    stays_in_weekend_nights: int = Field(ge=0)
    adults: int = Field(ge=0)
    children: int = Field(default=0, ge=0)
    babies: int = Field(default=0, ge=0)
    meal: Literal["BB", "FB", "HB", "SC", "Undefined"]
    country: str = Field(pattern=r"^[A-Z]{2,3}$")
    market_segment: Literal[
        "Online TA",
        "Offline TA/TO",
        "Groups",
        "Direct",
        "Corporate",
        "Complementary",
        "Aviation",
        "Undefined",
    ]
    distribution_channel: Literal["TA/TO", "Direct", "Corporate", "GDS", "Undefined"]
    is_repeated_guest: Literal[0, 1]
    previous_cancellations: int = Field(ge=0)
    previous_bookings_not_canceled: int = Field(ge=0)
    reserved_room_type: Literal["A", "B", "C", "D", "E", "F", "G", "H", "L", "P"]
    agent: str | None = Field(default=None, pattern=r"^\d+$")
    customer_type: Literal["Transient", "Contract", "Transient-Party", "Group"]
    adr: float = Field(ge=0, le=1000)
    total_of_special_requests: int = Field(ge=0)
    has_company: bool
    was_in_waiting_list: bool = False

    @model_validator(mode="after")
    def _check_guests(self) -> BookingInput:
        if self.adults + self.children + self.babies == 0:
            raise ValueError("booking must have at least one guest")
        return self


class PredictionResult(BaseModel):
    """Single booking cancellation risk."""

    probability_cancel: float = Field(ge=0, le=1)
    predicted_cancel: bool
    threshold: float
    model_version: str


class PredictionOut(PredictionResult):
    """Response schema of ``POST /forward``."""


class ValidationMetrics(BaseModel):
    """Model quality on the chronological validation slice."""

    roc_auc: float
    pr_auc: float


class InfoOut(BaseModel):
    """Response schema of ``GET /info``."""

    name: str
    version: str
    training_date: str
    features: list[str]
    validation_metrics: ValidationMetrics
    limitations: list[str]
