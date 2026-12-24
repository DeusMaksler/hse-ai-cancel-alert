"""PredictionService: loads the model once and exposes predict()/info().

The model and metadata are loaded from disk (joblib / json) and the service is
constructed once at startup (lifespan) and reused for every request.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, TypedDict

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from app.ml.features import build_features
from app.schemas import BookingInput, Forecast, InfoOut, Thresholds, ValidationMetrics

LIMITATIONS: list[str] = [
    "Пороги риска заданы в настройках и не оптимизировались на данных.",
    "adr и total_of_special_requests должны быть известны на момент бронирования.",
    "Модель обучена на двух португальских отелях (2015-2017 годы).",
]

TRAINING_SCOPE = (
    "validation metrics are from a model trained on the first 60% of bookings "
    "by booking date; the served model is trained on all data"
)


class ModelMeta(TypedDict):
    name: str
    version: str
    training_date: str
    features: list[str]
    validation_metrics: dict[str, float]
    training_rows: int
    model_file_size_bytes: int
    model_path: str


class PredictionService:
    """Infers cancellation risk for a booking using the persisted pipeline."""

    def __init__(
        self,
        model: Pipeline,
        meta: ModelMeta,
        thresholds: Thresholds,
    ) -> None:
        self._model = model
        self._meta = meta
        self._thresholds = thresholds

    @property
    def name(self) -> str:
        return self._meta["name"]

    @property
    def version(self) -> str:
        return self._meta["version"]

    @classmethod
    def load(
        cls,
        model_path: Path,
        meta_path: Path,
        risk_medium: float,
        risk_high: float,
    ) -> PredictionService:
        """Load the persisted pipeline and metadata."""
        model = joblib.load(model_path)
        raw: dict[str, Any] = json.loads(Path(meta_path).read_text(encoding="utf-8"))
        meta: ModelMeta = ModelMeta(
            name=str(raw["name"]),
            version=str(raw["version"]),
            training_date=str(raw["training_date"]),
            features=[str(item) for item in raw["features"]],
            validation_metrics={
                str(key): float(value) for key, value in raw["validation_metrics"].items()
            },
            training_rows=int(raw["training_rows"]),
            model_file_size_bytes=int(raw["model_file_size_bytes"]),
            model_path=str(raw["model_path"]),
        )
        thresholds = Thresholds(medium=risk_medium, high=risk_high)
        return cls(model, meta, thresholds)

    def predict(self, booking: BookingInput) -> Forecast:
        """Predict the cancellation risk for one booking."""
        frame = pd.DataFrame([booking.model_dump()])
        features = build_features(frame)
        probability = float(self._model.predict_proba(features)[0, 1])
        return Forecast(
            cancel_probability=probability,
            model_version=self._meta["version"],
            thresholds=self._thresholds,
        )

    def info(self) -> InfoOut:
        """Return model metadata for ``GET /info``."""
        return InfoOut(
            description="Модель случайного леса оценивает вероятность отмены брони отеля.",
            name=self._meta["name"],
            version=self._meta["version"],
            training_date=self._meta["training_date"],
            features=list(self._meta["features"]),
            validation_metrics=ValidationMetrics(**self._meta["validation_metrics"]),
            thresholds=self._thresholds,
            training_scope=TRAINING_SCOPE,
            limitations=LIMITATIONS,
        )
