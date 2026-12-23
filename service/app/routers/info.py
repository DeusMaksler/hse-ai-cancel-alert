"""GET /info — model metadata endpoint (no authorization required)."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.schemas.prediction import InfoOut
from app.services.prediction import PredictionService, get_prediction_service

router = APIRouter(tags=["info"])


@router.get(
    "/info",
    response_model=InfoOut,
    summary="Model metadata",
    description="Название, версия, дата обучения, признаки, метрики и ограничения.",
)
def get_info(service: PredictionService = Depends(get_prediction_service)) -> InfoOut:
    return service.info()
