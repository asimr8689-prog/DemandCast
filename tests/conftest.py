from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def sample_raw_df() -> pd.DataFrame:
    """A small, hand-built two-series demand history with a clear weekly pattern.

    120 days is enough to exercise the full lag/rolling (max lag 28) and
    burn-in logic without the cost of the full 2-year generated dataset.
    """
    rng = np.random.default_rng(0)
    dates = pd.date_range("2025-01-01", periods=120, freq="D")
    rows = []
    series_defs = [("SKU-TEST1", "STORE-T1", 50), ("SKU-TEST2", "STORE-T1", 20)]
    for product_id, store_id, base in series_defs:
        for i, d in enumerate(dates):
            weekend_boost = 10 if d.dayofweek >= 5 else 0
            units = max(0, int(base + weekend_boost + rng.normal(0, 3)))
            rows.append(
                {
                    "date": d,
                    "product_id": product_id,
                    "store_id": store_id,
                    "category": "test_category",
                    "price": 10.0,
                    "promo_flag": 1 if i % 30 == 0 else 0,
                    "stockout_flag": 0,
                    "units_sold": units,
                }
            )
    return pd.DataFrame(rows)


@pytest.fixture
def tmp_csv(tmp_path, sample_raw_df):
    path = tmp_path / "demand_history.csv"
    sample_raw_df.to_csv(path, index=False)
    return path
