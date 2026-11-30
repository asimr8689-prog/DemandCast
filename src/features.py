"""Feature engineering for the global (multi-series) forecasting model.

All lag and rolling-window features are computed per (product_id, store_id)
series and are shifted so that the feature for row t only uses information
available strictly before t's own `units_sold` value — i.e. no leakage of
the target into its own features.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import LAG_DAYS, ROLLING_WINDOWS, TARGET_COL

# Same fixed-date holidays used by the data generator (category-agnostic
# here — the model just gets a binary "is a known holiday" signal and a
# "days until/since nearest holiday" signal, and learns the rest).
HOLIDAY_DATES = {
    (1, 1), (2, 14), (5, 27), (7, 4), (9, 2),
    (11, 28), (11, 29), (12, 24), (12, 25), (12, 31),
}


def add_calendar_features(df: pd.DataFrame, date_col: str = "date") -> pd.DataFrame:
    df = df.copy()
    dt = df[date_col]
    df["dayofweek"] = dt.dt.dayofweek
    df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)
    df["month"] = dt.dt.month
    df["day"] = dt.dt.day
    df["weekofyear"] = dt.dt.isocalendar().week.astype(int)
    df["dayofyear"] = dt.dt.dayofyear
    df["is_holiday"] = dt.apply(lambda d: (d.month, d.day) in HOLIDAY_DATES).astype(int)
    # Smooth yearly-seasonality signal (same family of feature the generator uses).
    df["year_sin"] = np.sin(2 * np.pi * df["dayofyear"] / 365.25)
    df["year_cos"] = np.cos(2 * np.pi * df["dayofyear"] / 365.25)
    return df


def add_lag_and_rolling_features(
    df: pd.DataFrame,
    group_cols: list[str],
    target_col: str = TARGET_COL,
    lags: list[int] = LAG_DAYS,
    windows: list[int] = ROLLING_WINDOWS,
) -> pd.DataFrame:
    """Add lag_<n> and rolling mean/std features, grouped per series.

    Rolling windows are computed on the series shifted by 1 day, so a
    rolling feature for day t never includes day t's own target.
    """
    df = df.sort_values([*group_cols, "date"]).copy()
    grouped = df.groupby(group_cols, sort=False)[target_col]

    for lag in lags:
        df[f"lag_{lag}"] = grouped.shift(lag)

    shifted = grouped.shift(1)
    df["_shifted_target"] = shifted
    for window in windows:
        roll = df.groupby(group_cols, sort=False)["_shifted_target"].transform(
            lambda s, w=window: s.rolling(window=w, min_periods=max(2, w // 2)).mean()
        )
        df[f"rolling_mean_{window}"] = roll
        roll_std = df.groupby(group_cols, sort=False)["_shifted_target"].transform(
            lambda s, w=window: s.rolling(window=w, min_periods=max(2, w // 2)).std()
        )
        df[f"rolling_std_{window}"] = roll_std
    df = df.drop(columns=["_shifted_target"])
    return df


def build_feature_frame(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    """Full feature pipeline: calendar + lag/rolling features, in one call."""
    df = add_calendar_features(df)
    df = add_lag_and_rolling_features(df, group_cols=group_cols)
    return df


def feature_columns(df: pd.DataFrame) -> list[str]:
    """Column names the ML model trains on (numeric/engineered + categorical ids)."""
    engineered = [c for c in df.columns if c.startswith(("lag_", "rolling_mean_", "rolling_std_"))]
    calendar = [
        "dayofweek", "is_weekend", "month", "day", "weekofyear",
        "dayofyear", "is_holiday", "year_sin", "year_cos",
    ]
    exogenous = ["price", "promo_flag"]
    categorical = ["product_id", "store_id"]
    return categorical + calendar + exogenous + engineered
