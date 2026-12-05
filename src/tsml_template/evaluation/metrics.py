"""Regression metrics for forecasts."""

import numpy as np


def regression_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """Return MAE, RMSE, and sMAPE for non-empty aligned arrays."""
    actual = np.asarray(actual, dtype=float).reshape(-1)
    predicted = np.asarray(predicted, dtype=float).reshape(-1)
    if actual.size == 0 or actual.shape != predicted.shape:
        raise ValueError("actual and predicted must be non-empty arrays with matching shapes")
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("actual and predicted must contain only finite values")
    absolute_error = np.abs(actual - predicted)
    denominator = np.abs(actual) + np.abs(predicted)
    smape = np.divide(
        2 * absolute_error,
        denominator,
        out=np.zeros_like(absolute_error),
        where=denominator != 0,
    ).mean()
    return {
        "mae": float(absolute_error.mean()),
        "rmse": float(np.sqrt(np.square(actual - predicted).mean())),
        "smape": float(smape),
    }
