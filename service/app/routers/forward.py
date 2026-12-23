"""POST /forward — cancellation risk prediction (protected by get_current_user)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastapi import APIRouter, Depends

from app.core.security import CurrentUser, get_current_user
from app.db.history_repo import add_prediction
from app.db.session import get_db
from app.schemas.prediction import BookingInput, PredictionOut
from app.services.prediction import PredictionService, get_prediction_service

if TYPE_CHECKING:
    from sqlalchemy.orm import Session

router = APIRouter(tags=["predictions"])


@router.post(
    "/forward",
    response_model=PredictionOut,
    status_code=200,
    summary="Predict cancellation risk",
    description="Возвращает вероятность отмены брони и предсказание по порогу из окружения.",
)
def forward(
    booking: BookingInput,
    user: CurrentUser = Depends(get_current_user),
    db: Session | None = Depends(get_db),
    service: PredictionService = Depends(get_prediction_service),
) -> PredictionOut:
    result = service.predict(booking)
    add_prediction(db, user.id, booking, result)
    return PredictionOut(**result.model_dump())
