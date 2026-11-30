"""Baseline and classical statistical forecasting methods, evaluated per series.

Includes a pure numpy/pandas Holt-Winters (triple exponential smoothing)
implementation used automatically whenever `statsmodels` is not installed,
so this module works either way. When `statsmodels` *is* available, its
battle-tested `ExponentialSmoothing` is used instead and the metadata
records which implementation actually ran.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

try:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    _STATSMODELS_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised only when statsmodels is missing
    _STATSMODELS_AVAILABLE = False


def naive_forecast(history: np.ndarray, horizon: int) -> np.ndarray:
    """Forecast = last observed value, repeated for the whole horizon."""
    return np.full(horizon, history[-1], dtype=float)


def seasonal_naive_forecast(
    history: np.ndarray, horizon: int, season_length: int = 7
) -> np.ndarray:
    """Forecast = value from exactly one season ago, tiled across the horizon."""
    if len(history) < season_length:
        return naive_forecast(history, horizon)
    season = history[-season_length:]
    reps = int(np.ceil(horizon / season_length))
    return np.tile(season, reps)[:horizon]


def moving_average_forecast(history: np.ndarray, horizon: int, window: int = 7) -> np.ndarray:
    """Forecast = flat mean of the last `window` observed values."""
    window = min(window, len(history))
    avg = float(np.mean(history[-window:]))
    return np.full(horizon, avg, dtype=float)


def _manual_holt_winters(history: np.ndarray, horizon: int, season_length: int = 7) -> np.ndarray:
    """Minimal additive Holt-Winters (level + trend + seasonal) fallback.

    Used only when `statsmodels` is not installed. Implements the standard
    additive triple-exponential-smoothing update equations with fixed
    smoothing parameters chosen to be reasonably robust for short,
    noisy daily retail series.
    """
    alpha, beta, gamma = 0.25, 0.05, 0.3
    n = len(history)
    if n < 2 * season_length:
        return seasonal_naive_forecast(history, horizon, season_length)

    level = np.mean(history[:season_length])
    trend = (np.mean(history[season_length : 2 * season_length]) - level) / season_length
    seasonal = [history[i] - level for i in range(season_length)]

    levels, trends = [level], [trend]
    for i in range(n):
        s_idx = i % season_length
        obs = history[i]
        last_level, last_trend = levels[-1], trends[-1]
        new_level = alpha * (obs - seasonal[s_idx]) + (1 - alpha) * (last_level + last_trend)
        new_trend = beta * (new_level - last_level) + (1 - beta) * last_trend
        seasonal[s_idx] = gamma * (obs - new_level) + (1 - gamma) * seasonal[s_idx]
        levels.append(new_level)
        trends.append(new_trend)

    final_level, final_trend = levels[-1], trends[-1]
    forecast = np.array(
        [
            final_level + (h + 1) * final_trend + seasonal[(n + h) % season_length]
            for h in range(horizon)
        ]
    )
    return np.clip(forecast, 0, None)


def holt_winters_forecast(
    history: np.ndarray, horizon: int, season_length: int = 7
) -> tuple[np.ndarray, str]:
    """Holt-Winters forecast. Returns (forecast, implementation_used)."""
    if _STATSMODELS_AVAILABLE and len(history) >= 2 * season_length:
        try:
            series = pd.Series(history).clip(lower=0.01)  # multiplicative seasonal needs > 0
            model = ExponentialSmoothing(
                series,
                trend="add",
                seasonal="add",
                seasonal_periods=season_length,
                initialization_method="estimated",
            ).fit(optimized=True)
            forecast = np.clip(model.forecast(horizon).to_numpy(), 0, None)
            return forecast, "statsmodels.ExponentialSmoothing"
        except Exception:
            pass
    return _manual_holt_winters(history, horizon, season_length), "manual_additive_holt_winters"
