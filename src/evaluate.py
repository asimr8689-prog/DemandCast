"""Forecast accuracy metrics."""

from __future__ import annotations

import numpy as np


def mae(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.mean(np.abs(actual - predicted)))


def rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.sqrt(np.mean((actual - predicted) ** 2)))


def smape(actual: np.ndarray, predicted: np.ndarray, epsilon: float = 1e-6) -> float:
    """Symmetric MAPE, bounded 0-200%. Robust to actual values of 0, unlike plain MAPE."""
    denom = (np.abs(actual) + np.abs(predicted)) / 2 + epsilon
    return float(np.mean(np.abs(actual - predicted) / denom) * 100)


def mape(actual: np.ndarray, predicted: np.ndarray, epsilon: float = 1.0) -> float:
    """Plain MAPE. `epsilon` floors the denominator to avoid division-by-zero
    on zero-demand/stockout days; reported alongside sMAPE, which handles
    zeros more gracefully and is the metric used for model selection.
    """
    denom = np.clip(np.abs(actual), epsilon, None)
    return float(np.mean(np.abs(actual - predicted) / denom) * 100)


def all_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    return {
        "mae": mae(actual, predicted),
        "rmse": rmse(actual, predicted),
        "smape": smape(actual, predicted),
        "mape": mape(actual, predicted),
    }
