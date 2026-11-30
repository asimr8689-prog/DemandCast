from __future__ import annotations

import numpy as np
import pandas as pd

from src.data_loading import load_raw_data
from src.features import (
    add_calendar_features,
    add_lag_and_rolling_features,
    build_feature_frame,
    feature_columns,
)


def test_add_calendar_features_adds_expected_columns(tmp_csv):
    df = load_raw_data(tmp_csv)
    out = add_calendar_features(df)
    for col in ["dayofweek", "is_weekend", "month", "is_holiday", "year_sin", "year_cos"]:
        assert col in out.columns
    assert set(out["is_weekend"].unique()) <= {0, 1}


def test_add_calendar_features_flags_known_holiday():
    df = pd.DataFrame({"date": pd.to_datetime(["2025-07-04", "2025-07-05"])})
    out = add_calendar_features(df)
    assert out.loc[0, "is_holiday"] == 1
    assert out.loc[1, "is_holiday"] == 0


def test_lag_features_do_not_leak_future_values(tmp_csv):
    df = load_raw_data(tmp_csv)
    out = add_lag_and_rolling_features(df, group_cols=["product_id", "store_id"])
    mask = (out["product_id"] == "SKU-TEST1") & (out["store_id"] == "STORE-T1")
    one_series = out[mask].sort_values("date")
    one_series = one_series.reset_index(drop=True)
    # lag_1 at row i should equal units_sold at row i-1 for the same series.
    for i in range(1, 10):
        assert one_series.loc[i, "lag_1"] == one_series.loc[i - 1, "units_sold"]


def test_rolling_mean_excludes_current_day(tmp_csv):
    df = load_raw_data(tmp_csv)
    out = add_lag_and_rolling_features(df, group_cols=["product_id", "store_id"])
    mask = (out["product_id"] == "SKU-TEST1") & (out["store_id"] == "STORE-T1")
    one_series = out[mask].sort_values("date")
    one_series = one_series.reset_index(drop=True)
    row = 20
    expected_window = one_series.loc[row - 7 : row - 1, "units_sold"].mean()
    assert np.isclose(one_series.loc[row, "rolling_mean_7"], expected_window)


def test_lag_features_are_nan_for_insufficient_history(tmp_csv):
    df = load_raw_data(tmp_csv)
    out = add_lag_and_rolling_features(df, group_cols=["product_id", "store_id"])
    mask = (out["product_id"] == "SKU-TEST1") & (out["store_id"] == "STORE-T1")
    one_series = out[mask].sort_values("date")
    assert one_series["lag_28"].iloc[0:28].isna().all()


def test_build_feature_frame_and_feature_columns_consistent(tmp_csv):
    df = load_raw_data(tmp_csv)
    full = build_feature_frame(df, group_cols=["product_id", "store_id"])
    cols = feature_columns(full)
    assert set(cols).issubset(set(full.columns))
    assert "product_id" in cols and "store_id" in cols
    assert any(c.startswith("lag_") for c in cols)
    assert any(c.startswith("rolling_mean_") for c in cols)
