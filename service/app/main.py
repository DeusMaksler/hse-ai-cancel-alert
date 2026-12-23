"""FastAPI application: lifespan model loading, router wiring."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.core.config import get_settings
from app.routers import forward, info
from app.services.prediction import PredictionService

logger = logging.getLogger("cancel_alert")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model once at startup; release nothing at shutdown."""
    settings = get_settings()
    service: PredictionService | None = None
    try:
        service = PredictionService.load(
            settings.model_path, settings.meta_path, settings.threshold
        )
        logger.info(
            "Model loaded: %s v%s from %s",
            service.name,
            service.version,
            settings.model_path,
        )
    except Exception:  # pragma: no cover - startup failure path
        logger.exception("Failed to load model; /info and /forward return 503")
    app.state.prediction_service = service
    yield


app = FastAPI(
    title="Cancel Alert",
    description="Сервис оценки вероятности отмены гостиничного бронирования.",
    version="0.1.0",
    lifespan=lifespan,
)

app.include_router(info.router)
app.include_router(forward.router)
