"""Load and validate the raw demand-history CSV."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = [
    "date",
    "product_id",
    "store_id",
    "category",
    "price",
    "promo_flag",
    "stockout_flag",
    "units_sold",
]


class DataValidationError(ValueError):
    """Raised when the raw demand data fails a schema/sanity check."""


def load_raw_data(path: str | Path) -> pd.DataFrame:
    """Load the raw CSV, validate its schema, and return a clean DataFrame.

    Raises DataValidationError on missing columns, an empty file, negative
    sales, or non-parseable dates, instead of failing further downstream
    with a confusing error.
    """
    path = Path(path)
    if not path.exists():
        raise DataValidationError(
            f"Data file not found at {path}. Run `python data/generate_dataset.py` first."
        )

    df = pd.read_csv(path)

    if df.empty:
        raise DataValidationError("Data file is empty.")

    missing = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing:
        raise DataValidationError(f"Missing required columns: {sorted(missing)}")

    try:
        df["date"] = pd.to_datetime(df["date"])
    except (ValueError, TypeError) as exc:
        raise DataValidationError(f"Could not parse 'date' column: {exc}") from exc

    if (df["units_sold"] < 0).any():
        raise DataValidationError("'units_sold' contains negative values.")

    if df[["date", "product_id", "store_id"]].duplicated().any():
        raise DataValidationError("Duplicate (date, product_id, store_id) rows found.")

    df = df.sort_values(["product_id", "store_id", "date"]).reset_index(drop=True)
    return df


def series_keys(df: pd.DataFrame) -> list[tuple[str, str]]:
    """Return the sorted list of distinct (product_id, store_id) series in the data."""
    return sorted(set(zip(df["product_id"], df["store_id"], strict=True)))
