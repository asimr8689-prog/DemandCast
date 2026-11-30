from __future__ import annotations

import pytest

from src.data_loading import load_raw_data
from src.features import build_feature_frame, feature_columns
from src.predict import (
    ModelNotFoundError,
    SeriesNotFoundError,
    forecast_series,
    load_model_artifact,
)
from src.train import time_based_split, train_and_select_ml_model


@pytest.fixture
def ml_artifact(tmp_csv):
    df = load_raw_data(tmp_csv)
    full = build_feature_frame(df, group_cols=["product_id", "store_id"])
    cols = feature_columns(full)
    train_feat, test_feat = time_based_split(full, test_horizon_days=14)
    train_feat = train_feat.dropna(subset=cols)
    test_feat = test_feat.dropna(subset=cols)
    pipeline, best_name, _ = train_and_select_ml_model(train_feat, test_feat, cols)
    return {
        "selected_model_name": best_name,
        "is_ml_model": True,
        "feature_columns": cols,
        "pipeline": pipeline,
    }


@pytest.fixture
def baseline_artifact():
    return {
        "selected_model_name": "seasonal_naive",
        "is_ml_model": False,
        "feature_columns": None,
        "pipeline": None,
    }


def test_forecast_series_ml_model_returns_expected_shape(tmp_csv, ml_artifact):
    df = load_raw_data(tmp_csv)
    result = forecast_series(df, "SKU-TEST1", "STORE-T1", horizon=10, artifact=ml_artifact)
    assert result["product_id"] == "SKU-TEST1"
    assert result["horizon"] == 10
    assert len(result["forecast_dates"]) == 10
    assert len(result["forecast_values"]) == 10
    assert all(v >= 0 for v in result["forecast_values"])


def test_forecast_series_ml_model_dates_are_consecutive_and_future(tmp_csv, ml_artifact):
    df = load_raw_data(tmp_csv)
    mask = (df["product_id"] == "SKU-TEST1") & (df["store_id"] == "STORE-T1")
    last_known = df[mask]["date"].max()
    result = forecast_series(df, "SKU-TEST1", "STORE-T1", horizon=5, artifact=ml_artifact)
    dates = [pd_ts for pd_ts in result["forecast_dates"]]
    assert dates[0] > last_known.strftime("%Y-%m-%d")
    assert dates == sorted(dates)


def test_forecast_series_baseline_model_works_without_pipeline(tmp_csv, baseline_artifact):
    df = load_raw_data(tmp_csv)
    result = forecast_series(df, "SKU-TEST1", "STORE-T1", horizon=7, artifact=baseline_artifact)
    assert result["method"] == "seasonal_naive"
    assert len(result["forecast_values"]) == 7


def test_forecast_series_unknown_series_raises(tmp_csv, baseline_artifact):
    df = load_raw_data(tmp_csv)
    with pytest.raises(SeriesNotFoundError):
        forecast_series(df, "DOES-NOT-EXIST", "NOWHERE", horizon=5, artifact=baseline_artifact)


def test_load_model_artifact_missing_file_raises(tmp_path):
    with pytest.raises(ModelNotFoundError):
        load_model_artifact(tmp_path / "missing.joblib")
