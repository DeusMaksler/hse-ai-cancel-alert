"""PredictionService: loads the model once and exposes predict()/info().

The model and metadata are loaded from disk (joblib / json) and the service is
constructed once at startup (lifespan) and injected via ``Depends``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, TypedDict

import joblib
import pandas as pd
from fastapi import HTTPException, Request
from sklearn.pipeline import Pipeline

from app.ml.features import build_features
from app.schemas.prediction import BookingInput, InfoOut, PredictionResult, ValidationMetrics

LIMITATIONS: list[str] = [
    "Threshold 0.5 was not tuned; predicted_cancel = probability_cancel >= threshold.",
    "adr and total_of_special_requests must be known at booking time.",
    "The model was trained on two Portuguese hotels (2015-2017) only.",
]


class ModelMeta(TypedDict):
    name: str
    version: str
    training_date: str
    features: list[str]
    validation_metrics: dict[str, float]
    training_rows: int
    model_file_size_bytes: int
    model_path: str


def _load_meta(meta_path: Path) -> ModelMeta:
    data: dict[str, Any] = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    return ModelMeta(**data)  # type: ignore[typeddict-item]


class PredictionService:
    """Infers cancellation risk for a booking using the persisted pipeline."""

    def __init__(self, model: Pipeline, meta: ModelMeta, threshold: float) -> None:
        self._model = model
        self._meta = meta
        self._threshold = threshold

    @property
    def name(self) -> str:
        return self._meta["name"]

    @property
    def version(self) -> str:
        return self._meta["version"]

    @classmethod
    def load(cls, model_path: Path, meta_path: Path, threshold: float) -> PredictionService:
        """Load the persisted pipeline and metadata."""
        model = joblib.load(model_path)
        meta = _load_meta(meta_path)
        return cls(model, meta, threshold)

    def predict(self, booking: BookingInput) -> PredictionResult:
        """Predict the cancellation probability for one booking."""
        frame = pd.DataFrame([booking.model_dump()])
        features = build_features(frame)
        probability = float(self._model.predict_proba(features)[0, 1])
        return PredictionResult(
            probability_cancel=probability,
            predicted_cancel=probability >= self._threshold,
            threshold=self._threshold,
            model_version=self._meta["version"],
        )

    def info(self) -> InfoOut:
        """Return model metadata for ``GET /info``."""
        return InfoOut(
            name=self._meta["name"],
            version=self._meta["version"],
            training_date=self._meta["training_date"],
            features=list(self._meta["features"]),
            validation_metrics=ValidationMetrics(**self._meta["validation_metrics"]),
            limitations=LIMITATIONS,
        )


def get_prediction_service(request: Request) -> PredictionService:
    """FastAPI dependency returning the service stored on ``app.state``."""
    service = getattr(request.app.state, "prediction_service", None)
    if service is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")
    return service
