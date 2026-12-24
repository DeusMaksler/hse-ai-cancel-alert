from typing import cast

from fastapi import APIRouter, HTTPException, Path, Query
from pydantic import BaseModel
from sqlalchemy import delete, func, select
from sqlalchemy.engine import CursorResult
from sqlalchemy.orm import Session

from .auth import DB, CurrentUser
from .models import Prediction, User
from .schemas import Forecast, HistoryItem, HistoryPage, Risk

router = APIRouter(
    prefix="/history", tags=["История"], responses={401: {"description": "Нужен JWT"}}
)


def build_prediction(user: User, booking: BaseModel, forecast: Forecast) -> Prediction:

    return Prediction(
        user_id=user.id,
        input_data=booking.model_dump(mode="json"),
        risk_level=forecast.risk_level,
        **forecast.model_dump(mode="json"),
    )


def save_prediction(db: Session, user: User, booking: BaseModel, forecast: Forecast) -> HistoryItem:
    """Commit a validated booking and server-generated forecast together."""
    row = build_prediction(user, booking, forecast)
    db.add(row)
    try:
        db.flush()
        item = HistoryItem.model_validate(row)
        db.commit()
        return item
    except Exception:
        db.rollback()
        raise


@router.get("")
def history(
    db: DB,
    user: CurrentUser,
    risk_level: Risk | None = None,
    model_version: str | None = Query(None, min_length=1, max_length=128),
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0, le=2147483647),
) -> HistoryPage:
    filters = [Prediction.user_id == user.id]
    if risk_level:
        filters.append(Prediction.risk_level == risk_level)
    if model_version:
        filters.append(Prediction.model_version == model_version)
    total = db.scalar(select(func.count()).select_from(Prediction).where(*filters)) or 0
    rows = db.scalars(
        select(Prediction)
        .where(*filters)
        .order_by(Prediction.id.desc())
        .offset(offset)
        .limit(limit)
    )
    return HistoryPage(total=total, items=[HistoryItem.model_validate(row) for row in rows])


@router.delete(
    "/{prediction_id}",
    status_code=204,
    responses={404: {"description": "Запись не найдена"}},
)
def remove_prediction(db: DB, user: CurrentUser, prediction_id: int = Path(ge=1, le=2147483647)):
    result = cast(
        CursorResult,
        db.execute(
            delete(Prediction).where(Prediction.id == prediction_id, Prediction.user_id == user.id)
        ),
    )
    if not result.rowcount:
        raise HTTPException(404, "Запись не найдена")
    db.commit()
