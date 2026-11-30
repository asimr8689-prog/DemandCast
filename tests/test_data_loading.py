from __future__ import annotations

import pandas as pd
import pytest

from src.data_loading import DataValidationError, load_raw_data, series_keys


def test_load_raw_data_round_trips(tmp_csv, sample_raw_df):
    df = load_raw_data(tmp_csv)
    assert len(df) == len(sample_raw_df)
    assert pd.api.types.is_datetime64_any_dtype(df["date"])


def test_load_raw_data_missing_file_raises(tmp_path):
    with pytest.raises(DataValidationError, match="not found"):
        load_raw_data(tmp_path / "does_not_exist.csv")


def test_load_raw_data_empty_file_raises(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text("date,product_id,store_id,category,price,promo_flag,stockout_flag,units_sold\n")
    with pytest.raises(DataValidationError, match="empty"):
        load_raw_data(path)


def test_load_raw_data_missing_columns_raises(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"date": ["2025-01-01"], "units_sold": [5]}).to_csv(path, index=False)
    with pytest.raises(DataValidationError, match="Missing required columns"):
        load_raw_data(path)


def test_load_raw_data_negative_sales_raises(tmp_path, sample_raw_df):
    df = sample_raw_df.copy()
    df.loc[0, "units_sold"] = -5
    path = tmp_path / "negative.csv"
    df.to_csv(path, index=False)
    with pytest.raises(DataValidationError, match="negative"):
        load_raw_data(path)


def test_load_raw_data_duplicate_rows_raises(tmp_path, sample_raw_df):
    df = pd.concat([sample_raw_df, sample_raw_df.iloc[[0]]], ignore_index=True)
    path = tmp_path / "dupes.csv"
    df.to_csv(path, index=False)
    with pytest.raises(DataValidationError, match="Duplicate"):
        load_raw_data(path)


def test_series_keys_returns_distinct_sorted_pairs(tmp_csv):
    df = load_raw_data(tmp_csv)
    keys = series_keys(df)
    assert keys == sorted(set(keys))
    assert ("SKU-TEST1", "STORE-T1") in keys
    assert ("SKU-TEST2", "STORE-T1") in keys
    assert len(keys) == 2
