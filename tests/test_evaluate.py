from __future__ import annotations

import numpy as np

from src.evaluate import all_metrics, mae, mape, rmse, smape


def test_mae_rmse_zero_for_perfect_prediction():
    actual = np.array([10.0, 20.0, 30.0])
    assert mae(actual, actual) == 0.0
    assert rmse(actual, actual) == 0.0
    assert smape(actual, actual) == 0.0


def test_mae_matches_hand_computed_value():
    actual = np.array([10.0, 20.0])
    predicted = np.array([12.0, 15.0])
    assert mae(actual, predicted) == 3.5


def test_rmse_matches_hand_computed_value():
    actual = np.array([0.0, 0.0])
    predicted = np.array([3.0, 4.0])
    assert np.isclose(rmse(actual, predicted), np.sqrt((9 + 16) / 2))


def test_smape_bounded_and_symmetric():
    actual = np.array([10.0])
    predicted = np.array([0.0])
    over = np.array([20.0])
    assert 0 <= smape(actual, predicted) <= 200
    # sMAPE is symmetric: overshoot and undershoot by the same absolute amount
    # from the same actual are not necessarily equal, but swapping actual/predicted is.
    assert np.isclose(smape(actual, over), smape(over, actual))


def test_mape_handles_zero_actual_without_error():
    actual = np.array([0.0, 10.0])
    predicted = np.array([2.0, 10.0])
    value = mape(actual, predicted)
    assert np.isfinite(value)


def test_all_metrics_returns_expected_keys():
    actual = np.array([5.0, 10.0])
    predicted = np.array([6.0, 9.0])
    result = all_metrics(actual, predicted)
    assert set(result.keys()) == {"mae", "rmse", "smape", "mape"}
    assert all(isinstance(v, float) for v in result.values())
