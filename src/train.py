"""End-to-end training: load data, build features, compare baseline and ML
forecasting approaches on a held-out time window, select the best by sMAPE,
and persist the winning model + a full evaluation report.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import (
    EVALUATION_REPORT_PATH,
    METADATA_PATH,
    MODEL_PATH,
    RANDOM_SEED,
    RAW_DATA_PATH,
    SERIES_COLS,
    TARGET_COL,
    TEST_HORIZON_DAYS,
)
from src.baselines import (
    holt_winters_forecast,
    moving_average_forecast,
    naive_forecast,
    seasonal_naive_forecast,
)
from src.data_loading import load_raw_data, series_keys
from src.evaluate import all_metrics
from src.features import build_feature_frame, feature_columns


def time_based_split(df: pd.DataFrame, test_horizon_days: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    cutoff = df["date"].max() - pd.Timedelta(days=test_horizon_days - 1)
    train = df[df["date"] < cutoff].copy()
    test = df[df["date"] >= cutoff].copy()
    return train, test


def evaluate_baselines(
    full_df: pd.DataFrame, train: pd.DataFrame, test: pd.DataFrame
) -> dict[str, dict]:
    """Run each baseline per series over the test horizon and pool results."""
    methods = ["naive", "seasonal_naive", "moving_average", "holt_winters"]
    predictions: dict[str, list[float]] = {m: [] for m in methods}
    actuals: list[float] = []
    hw_impl_counts: dict[str, int] = {}

    for product_id, store_id in series_keys(full_df):
        series_train = train[
            (train["product_id"] == product_id) & (train["store_id"] == store_id)
        ].sort_values("date")
        series_test = test[
            (test["product_id"] == product_id) & (test["store_id"] == store_id)
        ].sort_values("date")
        if series_train.empty or series_test.empty:
            continue

        history = series_train[TARGET_COL].to_numpy(dtype=float)
        horizon = len(series_test)
        actual = series_test[TARGET_COL].to_numpy(dtype=float)
        actuals.extend(actual.tolist())

        predictions["naive"].extend(naive_forecast(history, horizon).tolist())
        predictions["seasonal_naive"].extend(seasonal_naive_forecast(history, horizon).tolist())
        predictions["moving_average"].extend(moving_average_forecast(history, horizon).tolist())
        hw_forecast, impl = holt_winters_forecast(history, horizon)
        predictions["holt_winters"].extend(hw_forecast.tolist())
        hw_impl_counts[impl] = hw_impl_counts.get(impl, 0) + 1

    actuals_arr = np.array(actuals)
    results = {}
    for method in methods:
        preds_arr = np.array(predictions[method])
        results[method] = all_metrics(actuals_arr, preds_arr)
    results["_holt_winters_implementation_counts"] = hw_impl_counts
    return results


def build_ml_pipeline(model, categorical_cols: list[str], numeric_cols: list[str]) -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
            ("num", "passthrough", numeric_cols),
        ]
    )
    return Pipeline([("preprocess", preprocessor), ("model", model)])


def train_and_select_ml_model(
    train: pd.DataFrame, test: pd.DataFrame, feature_cols: list[str]
) -> tuple[Pipeline, str, dict]:
    categorical_cols = ["product_id", "store_id"]
    numeric_cols = [c for c in feature_cols if c not in categorical_cols]

    X_train, y_train = train[feature_cols], train[TARGET_COL].to_numpy(dtype=float)
    X_test, y_test = test[feature_cols], test[TARGET_COL].to_numpy(dtype=float)

    candidates = {
        "Ridge Regression": (
            build_ml_pipeline(Ridge(random_state=RANDOM_SEED), categorical_cols, numeric_cols),
            {"model__alpha": [0.5, 1.0, 5.0]},
        ),
        "Random Forest": (
            build_ml_pipeline(
                RandomForestRegressor(random_state=RANDOM_SEED, n_jobs=-1),
                categorical_cols,
                numeric_cols,
            ),
            {"model__n_estimators": [150, 300], "model__max_depth": [None, 10]},
        ),
        "Gradient Boosting": (
            build_ml_pipeline(
                GradientBoostingRegressor(random_state=RANDOM_SEED), categorical_cols, numeric_cols
            ),
            {"model__n_estimators": [100, 200], "model__learning_rate": [0.05, 0.1]},
        ),
    }

    tscv = TimeSeriesSplit(n_splits=3)
    comparison = {}
    fitted = {}
    for name, (pipeline, grid) in candidates.items():
        search = GridSearchCV(
            pipeline, grid, cv=tscv, scoring="neg_mean_absolute_error", n_jobs=-1
        )
        search.fit(X_train, y_train)
        best_pipeline = search.best_estimator_
        preds = np.clip(best_pipeline.predict(X_test), 0, None)
        metrics = all_metrics(y_test, preds)
        metrics["cv_mae"] = float(-search.best_score_)
        metrics["best_params"] = search.best_params_
        comparison[name] = metrics
        fitted[name] = best_pipeline

    best_name = min(comparison, key=lambda n: comparison[n]["smape"])
    return fitted[best_name], best_name, comparison


def main() -> None:
    start = time.time()
    print(f"Loading data from {RAW_DATA_PATH} ...")
    raw = load_raw_data(RAW_DATA_PATH)

    print("Building features ...")
    full = build_feature_frame(raw, group_cols=SERIES_COLS)
    feature_cols = feature_columns(full)

    train_raw, test_raw = time_based_split(raw, TEST_HORIZON_DAYS)
    train_feat, test_feat = time_based_split(full, TEST_HORIZON_DAYS)

    # Drop burn-in rows where lag/rolling features are still NaN.
    train_feat_clean = train_feat.dropna(subset=feature_cols).copy()
    test_feat_clean = test_feat.dropna(subset=feature_cols).copy()
    print(
        f"Train rows: {len(train_feat_clean):,} (after burn-in drop) | "
        f"Test rows: {len(test_feat_clean):,} | Features: {len(feature_cols)}"
    )

    print("Evaluating baseline methods ...")
    baseline_results = evaluate_baselines(raw, train_raw, test_raw)

    print("Training and comparing ML models (GridSearchCV, 3-fold time-series CV) ...")
    best_ml_pipeline, best_ml_name, ml_results = train_and_select_ml_model(
        train_feat_clean, test_feat_clean, feature_cols
    )

    all_results = {**baseline_results, **ml_results}
    all_results.pop("_holt_winters_implementation_counts", None)
    overall_best_name = min(all_results, key=lambda n: all_results[n]["smape"])
    is_ml_best = overall_best_name in ml_results

    baseline_only = {k: v for k, v in baseline_results.items() if not k.startswith("_")}
    best_baseline_name = min(baseline_only, key=lambda n: baseline_only[n]["smape"])
    print(f"Best baseline-family model: {best_baseline_name}")
    print(f"Best ML model: {best_ml_name} (sMAPE={ml_results[best_ml_name]['smape']:.2f}%)")
    print(
        f"Overall selected model: {overall_best_name} "
        f"(sMAPE={all_results[overall_best_name]['smape']:.2f}%)"
    )

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    EVALUATION_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    artifact = {
        "selected_model_name": overall_best_name,
        "is_ml_model": is_ml_best,
        "feature_columns": feature_cols,
        "pipeline": best_ml_pipeline if is_ml_best else None,
    }
    joblib.dump(artifact, MODEL_PATH)

    metadata = {
        "selected_model_name": overall_best_name,
        "is_ml_model": is_ml_best,
        "best_ml_model_name": best_ml_name,
        "feature_columns": feature_cols,
        "test_horizon_days": TEST_HORIZON_DAYS,
        "n_series": len(series_keys(raw)),
        "n_train_rows": len(train_feat_clean),
        "n_test_rows": len(test_feat_clean),
        "training_seconds": round(time.time() - start, 2),
    }
    with open(METADATA_PATH, "w") as f:
        json.dump(metadata, f, indent=2, default=str)

    evaluation_report = {
        "baseline_results": {k: v for k, v in baseline_results.items() if not k.startswith("_")},
        "holt_winters_implementation_used": baseline_results.get(
            "_holt_winters_implementation_counts", {}
        ),
        "ml_results": ml_results,
        "overall_best_model": overall_best_name,
        "metadata": metadata,
    }
    with open(EVALUATION_REPORT_PATH, "w") as f:
        json.dump(evaluation_report, f, indent=2, default=str)

    print(f"Saved model artifact to {MODEL_PATH}")
    print(f"Saved evaluation report to {EVALUATION_REPORT_PATH}")
    print(f"Done in {time.time() - start:.1f}s")


if __name__ == "__main__":
    main()
