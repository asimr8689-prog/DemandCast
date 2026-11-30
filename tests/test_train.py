from __future__ import annotations

from src.data_loading import load_raw_data
from src.features import build_feature_frame, feature_columns
from src.train import evaluate_baselines, time_based_split, train_and_select_ml_model


def test_time_based_split_respects_horizon(tmp_csv):
    df = load_raw_data(tmp_csv)
    train, test = time_based_split(df, test_horizon_days=14)
    assert train["date"].max() < test["date"].min()
    assert (test["date"].max() - test["date"].min()).days == 13
    assert len(train) + len(test) == len(df)


def test_time_based_split_is_per_row_not_per_series(tmp_csv):
    df = load_raw_data(tmp_csv)
    train, test = time_based_split(df, test_horizon_days=10)
    # Both series present in the raw data should appear on both sides.
    assert set(train["product_id"].unique()) == set(df["product_id"].unique())
    assert set(test["product_id"].unique()) == set(df["product_id"].unique())


def test_evaluate_baselines_returns_all_methods_with_metrics(tmp_csv):
    df = load_raw_data(tmp_csv)
    train, test = time_based_split(df, test_horizon_days=14)
    results = evaluate_baselines(df, train, test)
    for method in ["naive", "seasonal_naive", "moving_average", "holt_winters"]:
        assert method in results
        assert "mae" in results[method]
        assert results[method]["mae"] >= 0


def test_train_and_select_ml_model_returns_fitted_pipeline_and_metrics(tmp_csv):
    df = load_raw_data(tmp_csv)
    full = build_feature_frame(df, group_cols=["product_id", "store_id"])
    cols = feature_columns(full)
    train_feat, test_feat = time_based_split(full, test_horizon_days=14)
    train_feat = train_feat.dropna(subset=cols)
    test_feat = test_feat.dropna(subset=cols)

    pipeline, best_name, comparison = train_and_select_ml_model(train_feat, test_feat, cols)

    assert best_name in comparison
    assert set(comparison.keys()) == {"Ridge Regression", "Random Forest", "Gradient Boosting"}
    for metrics in comparison.values():
        assert metrics["mae"] >= 0
        assert "best_params" in metrics

    preds = pipeline.predict(test_feat[cols])
    assert len(preds) == len(test_feat)


def test_train_and_select_ml_model_picks_lowest_smape(tmp_csv):
    df = load_raw_data(tmp_csv)
    full = build_feature_frame(df, group_cols=["product_id", "store_id"])
    cols = feature_columns(full)
    train_feat, test_feat = time_based_split(full, test_horizon_days=14)
    train_feat = train_feat.dropna(subset=cols)
    test_feat = test_feat.dropna(subset=cols)

    _pipeline, best_name, comparison = train_and_select_ml_model(train_feat, test_feat, cols)
    best_smape = comparison[best_name]["smape"]
    assert all(best_smape <= m["smape"] for m in comparison.values())
