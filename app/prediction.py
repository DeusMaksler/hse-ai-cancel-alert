"""Prediction API: ``POST /forward`` and ``GET /info``.

``POST /forward`` is protected by the same JWT dependency as the rest of the
app (``CurrentUser`` via ``Depends``). It validates the booking, runs the model,
persists the forecast through ``history.save_prediction`` and returns the
``HistoryItem``. If the model raises, nothing is saved.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Request

from .auth import DB, CurrentUser
from .history import save_prediction
from .schemas import BookingInput, HistoryItem, InfoOut
from .services.prediction import PredictionService

router = APIRouter(tags=["Прогнозы"])


def get_service(request: Request) -> PredictionService:
    """Return the service loaded once at startup (lifespan)."""
    return request.app.state.prediction_service


@router.get("/info", response_model=InfoOut, summary="Model metadata")
def info(service: Annotated[PredictionService, Depends(get_service)]) -> InfoOut:
    """Return model metadata plus risk thresholds (not tuned)."""
    return service.info()


@router.post(
    "/forward",
    response_model=HistoryItem,
    responses={401: {"description": "Нужен JWT"}},
    summary="Predict cancellation risk for one booking",
)
def forward(
    booking: BookingInput,
    db: DB,
    user: CurrentUser,
    service: Annotated[PredictionService, Depends(get_service)],
) -> HistoryItem:
    """Validate ``booking``, predict and persist; return the stored HistoryItem."""
    forecast = service.predict(booking)
    return save_prediction(db, user, booking, forecast)
