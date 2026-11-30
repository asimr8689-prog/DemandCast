from __future__ import annotations

from data.generate_dataset import PRODUCT_PROFILES, STORES, generate


def test_generate_produces_expected_shape():
    df = generate(seed=0)
    n_days = df["date"].nunique()
    assert len(df) == len(PRODUCT_PROFILES) * len(STORES) * n_days
    assert set(df["product_id"].unique()) == set(PRODUCT_PROFILES.keys())
    assert set(df["store_id"].unique()) == set(STORES)


def test_generate_has_no_missing_values():
    df = generate(seed=0)
    assert df.isna().sum().sum() == 0


def test_generate_units_sold_nonnegative_integers():
    df = generate(seed=0)
    assert (df["units_sold"] >= 0).all()
    assert (df["units_sold"] == df["units_sold"].astype(int)).all()


def test_generate_is_reproducible_with_same_seed():
    df1 = generate(seed=123)
    df2 = generate(seed=123)
    assert df1["units_sold"].tolist() == df2["units_sold"].tolist()


def test_generate_different_seeds_differ():
    df1 = generate(seed=1)
    df2 = generate(seed=2)
    assert df1["units_sold"].tolist() != df2["units_sold"].tolist()


def test_generate_includes_some_promo_and_stockout_days():
    df = generate(seed=0)
    assert df["promo_flag"].sum() > 0
    assert df["stockout_flag"].sum() > 0
