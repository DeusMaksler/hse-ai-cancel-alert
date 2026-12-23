"""Model training for the Cancel Alert service.

Usage::

    python -m app.ml.train              # fit on all cleaned rows
    python -m app.ml.train --fit-on train   # fit on the chronological train part

Trains a scikit-learn :class:`~sklearn.pipeline.Pipeline` (ColumnTransformer
with one-hot encoding for categories + :class:`~sklearn.ensemble.RandomForestClassifier`),
evaluates ROC-AUC / PR-AUC on a chronological validation slice, and persists
``artifacts/model.joblib`` and ``artifacts/model_meta.json``.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from app.ml.features import CATEGORICAL_FEATURES, FEATURE_COLUMNS, arrival_dates, build_features

SERVICE_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = SERVICE_ROOT / "data" / "hotels.csv"
DATA_URL = (
    "https://raw.githubusercontent.com/rfordatascience/tidytuesday/"
    "main/data/2020/2020-02-11/hotels.csv"
)
ARTIFACTS_DIR = SERVICE_ROOT / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "model.joblib"
META_PATH = ARTIFACTS_DIR / "model_meta.json"

TRAIN_SHARE = 0.6
VAL_SHARE = 0.2

MODEL_VERSION = "1.0.0"
MODEL_NAME = "cancel-alert-random-forest"

EXPECTED_ROWS = 119_208


def ensure_data() -> Path:
    """Download hotels.csv once into ``service/data`` if missing."""
    if DATA_PATH.exists():
        return DATA_PATH
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    import urllib.request

    print(f"Скачиваю {DATA_URL} ...")
    urllib.request.urlretrieve(DATA_URL, DATA_PATH)
    print(f"Сохранено: {DATA_PATH} ({DATA_PATH.stat().st_size} байт)")
    return DATA_PATH


def make_model() -> Pipeline:
    """Build the model pipeline exactly as specified in the requirements."""
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=50,
                    sparse_output=True,
                ),
                list(CATEGORICAL_FEATURES),
            ),
        ],
        remainder="passthrough",
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=100,
                    max_depth=12,
                    min_samples_leaf=5,
                    max_features="sqrt",
                    n_jobs=-1,
                    random_state=42,
                ),
            ),
        ]
    )


def chronological_split(
    booking_dates: pd.Series, arrival_dates_: pd.Series
) -> tuple[pd.Series, pd.Series]:
    """Return boolean masks for train / validation slices.

    Train = bookings created before the validation boundary whose arrival date
    is also before that boundary; validation = the next 20 % by booking date.
    """
    order = booking_dates.sort_values(kind="stable").index
    sorted_dates = booking_dates.loc[order]
    n = len(sorted_dates)
    val_start = sorted_dates.iloc[int(n * TRAIN_SHARE)]

    train_mask = (booking_dates < val_start) & (arrival_dates_ < val_start)
    val_mask = (booking_dates >= val_start) & (
        booking_dates < sorted_dates.iloc[int(n * (TRAIN_SHARE + VAL_SHARE))]
    )
    return train_mask, val_mask


def train(fit_on: str = "all") -> dict:
    raw = pd.read_csv(ensure_data())
    print(f"Исходный размер: {raw.shape}")

    features = build_features(raw)
    if len(features) != EXPECTED_ROWS:
        raise SystemExit(
            f"Ожидалось {EXPECTED_ROWS} строк после очистки, получено {len(features)}"
        )

    y = raw.loc[features.index, "is_canceled"].astype(int)
    arrival = arrival_dates(raw.loc[features.index])
    booking = arrival - pd.to_timedelta(raw.loc[features.index, "lead_time"], unit="D")

    # The random forest bootstraps rows, so the training result depends on the
    # row order: sort by booking date (stable sort keeps the original order
    # for ties), matching the reference implementation.
    order = booking.sort_values(kind="stable").index
    features = features.loc[order]
    y = y.loc[order]
    booking = booking.loc[order]
    arrival = arrival.loc[order]

    train_mask, val_mask = chronological_split(booking, arrival)
    X_train, y_train = features.loc[train_mask], y.loc[train_mask]
    X_val, y_val = features.loc[val_mask], y.loc[val_mask]

    print(f"train: {len(X_train)} строк, validation: {len(X_val)} строк")

    val_model = make_model().fit(X_train, y_train)
    val_proba = val_model.predict_proba(X_val)[:, 1]
    roc_auc = float(roc_auc_score(y_val, val_proba))
    pr_auc = float(average_precision_score(y_val, val_proba))
    print(f"validation ROC-AUC: {roc_auc:.4f}, PR-AUC: {pr_auc:.4f}")

    if fit_on == "train":
        final_model = val_model
        training_rows = int(train_mask.sum())
    else:
        final_model = make_model().fit(features, y)
        training_rows = int(len(features))

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, MODEL_PATH)
    meta = {
        "name": MODEL_NAME,
        "version": MODEL_VERSION,
        "training_date": _dt.datetime.now().isoformat(timespec="seconds"),
        "features": list(FEATURE_COLUMNS),
        "validation_metrics": {"roc_auc": roc_auc, "pr_auc": pr_auc},
        "training_rows": training_rows,
        "model_file_size_bytes": int(MODEL_PATH.stat().st_size),
        "model_path": str(MODEL_PATH.name),
    }
    META_PATH.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Сохранена модель: {MODEL_PATH} ({meta['model_file_size_bytes']} байт)")
    print(f"Метаданные: {META_PATH}")
    print(f"Обучено на {training_rows} строках (fit_on={fit_on})")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Обучает модель Cancel Alert")
    parser.add_argument(
        "--fit-on",
        choices=["all", "train"],
        default="all",
        help="Данные обучения: all (все строки) или train (train хронологического сплита).",
    )
    args = parser.parse_args()
    train(args.fit_on)


if __name__ == "__main__":
    main()
