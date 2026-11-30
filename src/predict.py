"""Generate a forward demand forecast for one (product_id, store_id) series
using the persisted, selected model — ML (recursive multi-step) or a
classical baseline — plus the most recent known history.
"""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import MODEL_PATH, SERIES_COLS, TARGET_COL
from src.baselines import (
    holt_winters_forecast,
    moving_average_forecast,
    naive_forecast,
    seasonal_naive_forecast,
)
from src.features import add_calendar_features, add_lag_and_rolling_features


class ModelNotFoundError(FileNotFoundError):
    """Raised when the persisted model artifact is missing."""


class SeriesNotFoundError(ValueError):
    """Raised when the requested product/store combination has no history."""


def load_model_artifact(path: Path = MODEL_PATH) -> dict:
    if not Path(path).exists():
        raise ModelNotFoundError(
            f"No trained model found at {path}. Run `python train.py` first."
        )
    return joblib.load(path)


def _recursive_ml_forecast(
    history_df: pd.DataFrame,
    pipeline,
    feature_columns: list[str],
    horizon: int,
) -> np.ndarray:
    """Recursively forecast `horizon` steps ahead with the fitted ML pipeline.

    Each predicted value is fed back in as if it were observed, so later
    lag/rolling features see the model's own prior predictions. This is the
    standard way to extend a one-step-ahead model to a multi-step horizon,
    and its known limitation (errors can compound over the horizon) is
    documented in the project README.
    """
    working = history_df.sort_values("date").copy()
    last_date = working["date"].max()
    last_price = working["price"].iloc[-1]
    product_id = working["product_id"].iloc[-1]
    store_id = working["store_id"].iloc[-1]

    predictions = []
    for step in range(1, horizon + 1):
        next_date = last_date + pd.Timedelta(days=step)
        new_row = pd.DataFrame(
            [
                {
                    "date": next_date,
                    "product_id": product_id,
                    "store_id": store_id,
                    "category": working["category"].iloc[-1],
                    "price": last_price,  # assumption: price held at last known value
                    "promo_flag": 0,  # assumption: no future promotions unless specified
                    "stockout_flag": 0,
                    TARGET_COL: np.nan,
                }
            ]
        )
        extended = pd.concat([working, new_row], ignore_index=True)
        featured = add_calendar_features(extended)
        featured = add_lag_and_rolling_features(featured, group_cols=SERIES_COLS)
        feature_row = featured.iloc[[-1]][feature_columns]
        pred = float(np.clip(pipeline.predict(feature_row)[0], 0, None))
        predictions.append(pred)

        new_row[TARGET_COL] = pred
        working = pd.concat([working, new_row], ignore_index=True)

    return np.array(predictions)


def forecast_series(
    history_df: pd.DataFrame,
    product_id: str,
    store_id: str,
    horizon: int,
    artifact: dict | None = None,
) -> dict:
    """Forecast `horizon` future days for one product/store series.

    `history_df` must be the full raw demand history (as returned by
    `src.data_loading.load_raw_data`). Returns a dict with forecast dates,
    values, and which model/method actually produced them.
    """
    artifact = artifact or load_model_artifact()
    series = history_df[
        (history_df["product_id"] == product_id) & (history_df["store_id"] == store_id)
    ].sort_values("date")
    if series.empty:
        raise SeriesNotFoundError(
            f"No history found for product_id={product_id!r}, store_id={store_id!r}"
        )

    last_date = series["date"].max()
    forecast_dates = [last_date + pd.Timedelta(days=i) for i in range(1, horizon + 1)]

    if artifact["is_ml_model"]:
        values = _recursive_ml_forecast(
            series, artifact["pipeline"], artifact["feature_columns"], horizon
        )
        method = artifact["selected_model_name"]
    else:
        history = series[TARGET_COL].to_numpy(dtype=float)
        name = artifact["selected_model_name"]
        if name == "naive":
            values = naive_forecast(history, horizon)
        elif name == "seasonal_naive":
            values = seasonal_naive_forecast(history, horizon)
        elif name == "moving_average":
            values = moving_average_forecast(history, horizon)
        elif name == "holt_winters":
            values, _impl = holt_winters_forecast(history, horizon)
        else:  # pragma: no cover - defensive, should not happen
            raise ValueError(f"Unknown baseline model name in artifact: {name}")
        method = name

    return {
        "product_id": product_id,
        "store_id": store_id,
        "horizon": horizon,
        "method": method,
        "forecast_dates": [d.strftime("%Y-%m-%d") for d in forecast_dates],
        "forecast_values": [round(float(v), 2) for v in values],
    }
