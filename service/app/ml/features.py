"""Feature engineering for the Cancel Alert model.

Source of truth: ``ml/ml_random_forest_knn.ipynb`` (``prepare_dataset`` cell).
Both training (:mod:`app.ml.train`) and inference
(:class:`app.services.prediction.PredictionService`) call
:func:`build_features`; the feature logic must not be duplicated elsewhere.
"""

from __future__ import annotations

import pandas as pd

MONTHS: dict[str, int] = {
    "January": 1,
    "February": 2,
    "March": 3,
    "April": 4,
    "May": 5,
    "June": 6,
    "July": 7,
    "August": 8,
    "September": 9,
    "October": 10,
    "November": 11,
    "December": 12,
}

CATEGORICAL_FEATURES: tuple[str, ...] = (
    "hotel",
    "meal",
    "country",
    "market_segment",
    "distribution_channel",
    "reserved_room_type",
    "agent",
    "customer_type",
)

NUMERIC_FEATURES: tuple[str, ...] = (
    "lead_time",
    "adults",
    "children",
    "babies",
    "is_repeated_guest",
    "previous_cancellations",
    "previous_bookings_not_canceled",
    "adr",
    "total_of_special_requests",
    "has_company",
    "arrival_month",
    "arrival_dow",
    "total_nights",
    "was_in_waiting_list",
)

FEATURE_COLUMNS: tuple[str, ...] = CATEGORICAL_FEATURES + NUMERIC_FEATURES


def arrival_dates(df: pd.DataFrame) -> pd.Series:
    """Return the arrival date for every row.

    Accepts either a ready ``arrival_date`` column (API requests) or the raw
    ``arrival_date_year`` / ``arrival_date_month`` / ``arrival_date_day_of_month``
    columns (hotels.csv).
    """
    if "arrival_date" in df.columns:
        return pd.to_datetime(df["arrival_date"])
    month = df["arrival_date_month"].map(MONTHS)
    return pd.to_datetime(
        dict(
            year=df["arrival_date_year"],
            month=month,
            day=df["arrival_date_day_of_month"],
        )
    )


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build the 22 model features with a single, fixed column order.

    Accepts either the raw hotels dataset or a dataframe assembled from
    :class:`app.schemas.prediction.BookingInput` fields. Rows with zero guests
    or out-of-range ``adr`` are dropped, matching the cleaning rules from EDA.
    The index of the input frame is preserved so callers can align auxiliary
    columns (booking date, target) with the returned features.
    """
    out = df.copy()

    if "arrival_date" in out.columns:
        arrival = arrival_dates(out)
    else:
        arrival = arrival_dates(out)
    out["arrival_month"] = arrival.dt.month.astype(int)
    out["arrival_dow"] = arrival.dt.dayofweek.astype(int)

    out["children"] = out["children"].fillna(0).astype(int)
    out["country"] = out["country"].fillna("Unknown").astype(str)

    agent_missing = out["agent"].isna()
    out["agent"] = out["agent"].astype("Int64").astype(str)
    out.loc[agent_missing, "agent"] = "No agent"

    if "company" in out.columns:
        out["has_company"] = out["company"].notna().astype(int)
    else:
        out["has_company"] = out["has_company"].astype(int)

    if "days_in_waiting_list" in out.columns:
        out["was_in_waiting_list"] = (out["days_in_waiting_list"] > 0).astype(int)
    else:
        out["was_in_waiting_list"] = out["was_in_waiting_list"].astype(int)

    out["total_nights"] = (
        out["stays_in_week_nights"] + out["stays_in_weekend_nights"]
    ).astype(int)

    zero_guests = (
        (out["adults"] == 0) & (out["children"] == 0) & (out["babies"] == 0)
    )
    invalid_adr = (out["adr"] < 0) | (out["adr"] > 1000)
    out = out.loc[~(zero_guests | invalid_adr)]

    return out.loc[:, list(FEATURE_COLUMNS)].copy()
