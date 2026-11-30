from __future__ import annotations

import numpy as np

from src.baselines import (
    holt_winters_forecast,
    moving_average_forecast,
    naive_forecast,
    seasonal_naive_forecast,
)


def test_naive_forecast_repeats_last_value():
    history = np.array([1, 2, 3, 4, 10.0])
    forecast = naive_forecast(history, horizon=4)
    assert np.all(forecast == 10.0)
    assert len(forecast) == 4


def test_seasonal_naive_forecast_tiles_last_season():
    history = np.arange(1, 22, dtype=float)  # 21 days, season length 7
    forecast = seasonal_naive_forecast(history, horizon=10, season_length=7)
    expected_season = history[-7:]
    assert len(forecast) == 10
    np.testing.assert_allclose(forecast[:7], expected_season)
    np.testing.assert_allclose(forecast[7:10], expected_season[:3])


def test_seasonal_naive_falls_back_to_naive_when_history_too_short():
    history = np.array([5.0, 6.0])
    forecast = seasonal_naive_forecast(history, horizon=3, season_length=7)
    assert np.all(forecast == 6.0)


def test_moving_average_forecast_is_flat_mean():
    history = np.array([10.0, 20.0, 30.0])
    forecast = moving_average_forecast(history, horizon=5, window=3)
    assert np.allclose(forecast, 20.0)


def test_holt_winters_forecast_returns_correct_length_and_nonnegative():
    rng = np.random.default_rng(1)
    days = np.arange(60)
    history = 50 + 10 * np.sin(2 * np.pi * days / 7) + rng.normal(0, 2, size=60)
    history = np.clip(history, 0, None)
    forecast, implementation = holt_winters_forecast(history, horizon=14, season_length=7)
    assert len(forecast) == 14
    assert np.all(forecast >= 0)
    assert implementation in ("statsmodels.ExponentialSmoothing", "manual_additive_holt_winters")


def test_holt_winters_short_history_uses_seasonal_naive_fallback():
    history = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    forecast, implementation = holt_winters_forecast(history, horizon=3, season_length=7)
    assert len(forecast) == 3
    assert implementation == "manual_additive_holt_winters"
