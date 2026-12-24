from typing import Annotated

from fastapi import APIRouter, Depends, Request, Response, status
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from .db import get_db
from .models import Prediction
from .schemas import HealthOut

router = APIRouter(tags=["Состояние сервиса"])


@router.get(
    "/health",
    summary="Готовность модели и базы данных",
    responses={503: {"model": HealthOut, "description": "Сервис не готов"}},
)
def health(
    request: Request, response: Response, db: Annotated[Session, Depends(get_db)]
) -> HealthOut:
    model = getattr(request.app.state, "prediction_service", None) is not None
    try:
        # Check the migrated schema as well as the connection, even with no predictions.
        db.execute(select(Prediction.id).limit(1))
        database = True
    except SQLAlchemyError:
        database = False

    if not (database and model):
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return HealthOut(status="unavailable", database=database, model=model)
    return HealthOut(status="ok", database=True, model=True)
