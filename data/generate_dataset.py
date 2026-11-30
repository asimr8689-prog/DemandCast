"""Generate a synthetic but realistic daily product-demand history.

No internet access was available while building this project, so a real
public retail-demand dataset (e.g. Kaggle's "Store Item Demand Forecasting"
or M5) could not be downloaded. This script generates a **synthetic**
dataset with the same shape and the same kinds of signal a real retail
demand series has, so the forecasting pipeline has genuine structure to
learn (trend, weekly/yearly seasonality, promotions, price elasticity,
holidays, and realistic noise/stockouts) rather than pure randomness.

Run directly to (re)generate data/demand_history.csv:
    python data/generate_dataset.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import HISTORY_DAYS, RANDOM_SEED, RAW_DATA_PATH, STORES

# Per-product characteristics: base daily demand, yearly growth rate,
# price elasticity (negative = higher price reduces demand), seasonal
# category (affects which holidays spike demand), and base unit price.
PRODUCT_PROFILES = {
    "SKU-A101": {
        "base": 42, "trend_per_year": 0.18, "elasticity": -0.6,
        "category": "electronics", "price": 59.99,
    },
    "SKU-B202": {
        "base": 65, "trend_per_year": -0.05, "elasticity": -0.3,
        "category": "grocery", "price": 4.49,
    },
    "SKU-C303": {
        "base": 28, "trend_per_year": 0.35, "elasticity": -0.9,
        "category": "apparel", "price": 34.99,
    },
    "SKU-D404": {
        "base": 50, "trend_per_year": 0.02, "elasticity": -0.4,
        "category": "grocery", "price": 7.99,
    },
    "SKU-E505": {
        "base": 20, "trend_per_year": 0.5, "elasticity": -1.1,
        "category": "electronics", "price": 129.99,
    },
}

STORE_MULTIPLIER = {"STORE-01": 1.15, "STORE-02": 1.0, "STORE-03": 0.75}

# Fixed-date US-style holidays used to inject demand spikes/dips. Dates are
# (month, day); "thanksgiving"/"black_friday" are approximated as fixed
# late-November dates for simplicity (synthetic data, not calendar-exact).
HOLIDAYS = {
    (1, 1): "new_year",
    (2, 14): "valentines",
    (5, 27): "memorial_day",
    (7, 4): "independence_day",
    (9, 2): "labor_day",
    (11, 28): "thanksgiving",
    (11, 29): "black_friday",
    (12, 24): "christmas_eve",
    (12, 25): "christmas",
    (12, 31): "new_years_eve",
}

HOLIDAY_EFFECT = {
    "electronics": {"black_friday": 3.2, "christmas": 1.6, "christmas_eve": 1.3, "new_year": 0.6},
    "apparel": {"black_friday": 2.6, "christmas": 1.4, "valentines": 1.3, "new_year": 0.7},
    "grocery": {
        "thanksgiving": 1.8,
        "christmas_eve": 2.0,
        "christmas": 0.4,
        "independence_day": 1.4,
        "memorial_day": 1.2,
        "labor_day": 1.2,
        "new_years_eve": 1.5,
    },
}


def _yearly_seasonality(day_of_year: np.ndarray, category: str) -> np.ndarray:
    """Smooth sinusoidal seasonal multiplier, category-dependent phase."""
    phase = {"electronics": 0.0, "apparel": 0.35, "grocery": 0.15}[category]
    amplitude = {"electronics": 0.25, "apparel": 0.3, "grocery": 0.12}[category]
    return 1.0 + amplitude * np.sin(2 * np.pi * (day_of_year / 365.25 + phase))


def _weekly_seasonality(dayofweek: np.ndarray, category: str) -> np.ndarray:
    """Weekday multiplier; grocery peaks on weekends, electronics/apparel too but milder."""
    weekend_boost = {"electronics": 0.25, "apparel": 0.35, "grocery": 0.45}[category]
    is_weekend = (dayofweek >= 5).astype(float)
    return 1.0 + weekend_boost * is_weekend


def generate(seed: int = RANDOM_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(end=pd.Timestamp.today().normalize(), periods=HISTORY_DAYS, freq="D")

    rows = []
    for product_id, profile in PRODUCT_PROFILES.items():
        category = profile["category"]
        # Smooth random-walk price around the base price, bounded to +/-15%.
        price_walk = profile["price"] * (
            1 + np.clip(np.cumsum(rng.normal(0, 0.004, size=len(dates))), -0.15, 0.15)
        )
        # ~4% of days are promotion days (randomly placed, in short 3-5 day blocks).
        promo_flag = np.zeros(len(dates), dtype=int)
        n_promos = max(1, int(len(dates) * 0.04 / 4))
        promo_starts = rng.choice(len(dates) - 5, size=n_promos, replace=False)
        for start in promo_starts:
            promo_flag[start : start + rng.integers(3, 6)] = 1
        promo_price = np.where(promo_flag == 1, price_walk * 0.8, price_walk)

        for store_id in STORES:
            store_mult = STORE_MULTIPLIER[store_id]
            t_years = np.arange(len(dates)) / 365.25
            trend = 1.0 + profile["trend_per_year"] * t_years

            day_of_year = dates.dayofyear.values
            yearly = _yearly_seasonality(day_of_year, category)
            weekly = _weekly_seasonality(dates.dayofweek.values, category)

            # Price elasticity: demand changes relative to the base price.
            price_ratio = promo_price / profile["price"]
            price_effect = price_ratio ** profile["elasticity"]

            holiday_mult = np.ones(len(dates))
            for i, d in enumerate(dates):
                key = (d.month, d.day)
                if key in HOLIDAYS:
                    name = HOLIDAYS[key]
                    holiday_mult[i] = HOLIDAY_EFFECT.get(category, {}).get(name, 1.0)

            expected = (
                profile["base"]
                * store_mult
                * trend
                * yearly
                * weekly
                * price_effect
                * holiday_mult
                * (1 + 0.5 * promo_flag)  # extra promo lift beyond price effect
            )
            expected = np.clip(expected, 0.5, None)

            # Poisson noise around the expected demand (count data, realistic for units sold).
            units_sold = rng.poisson(expected)

            # ~1.5% of days: a stockout zeroes actual sales regardless of expected demand.
            stockout = rng.random(len(dates)) < 0.015
            units_sold = np.where(stockout, 0, units_sold)

            rows.append(
                pd.DataFrame(
                    {
                        "date": dates,
                        "product_id": product_id,
                        "store_id": store_id,
                        "category": category,
                        "price": np.round(promo_price, 2),
                        "promo_flag": promo_flag,
                        "stockout_flag": stockout.astype(int),
                        "units_sold": units_sold,
                    }
                )
            )

    df = pd.concat(rows, ignore_index=True).sort_values(["product_id", "store_id", "date"])
    df = df.reset_index(drop=True)
    return df


def main() -> None:
    df = generate()
    RAW_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(RAW_DATA_PATH, index=False)
    print(f"Wrote {len(df):,} rows across {df['product_id'].nunique()} products x "
          f"{df['store_id'].nunique()} stores x {df['date'].nunique()} days to {RAW_DATA_PATH}")


if __name__ == "__main__":
    main()
