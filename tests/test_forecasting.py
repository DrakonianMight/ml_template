import numpy as np
import pandas as pd
import pytest

from tsml_template.data.contracts import validate_timeseries
from tsml_template.data.splits import temporal_split
from tsml_template.evaluation.backtesting import rolling_origin_splits
from tsml_template.evaluation.metrics import regression_metrics
from tsml_template.features.lagged import make_lagged_frame


def test_validation_rejects_duplicate_observations() -> None:
    frame = pd.DataFrame(
        {"timestamp": ["2024-01-01", "2024-01-01"], "target": [1.0, 2.0]}
    )
    with pytest.raises(ValueError, match="Duplicate observations"):
        validate_timeseries(frame, "timestamp", "target")


def test_validation_rejects_non_finite_targets_and_split_rejects_missing_timestamps() -> None:
    invalid_target = pd.DataFrame(
        {"timestamp": ["2024-01-01"], "target": [float("inf")]}
    )
    with pytest.raises(ValueError, match="finite"):
        validate_timeseries(invalid_target, "timestamp", "target")

    invalid_timestamp = pd.DataFrame(
        {"timestamp": [pd.Timestamp("2024-01-01"), pd.NaT, pd.Timestamp("2024-01-03")]}
    )
    with pytest.raises(ValueError, match="missing"):
        temporal_split(invalid_timestamp, "timestamp")


def test_lag_features_are_shifted_within_each_series() -> None:
    frame = pd.DataFrame(
        {
            "timestamp": list(pd.date_range("2024-01-01", periods=4).repeat(2)),
            "series_id": ["a", "b"] * 4,
            "target": [1, 100, 2, 200, 3, 300, 4, 400],
        }
    )
    lagged, features = make_lagged_frame(frame, "timestamp", "target", [1], "series_id")
    first_time = lagged[lagged["timestamp"] == pd.Timestamp("2024-01-02")]
    assert features == ["target_lag_1"]
    assert first_time.set_index("series_id")["target_lag_1"].to_dict() == {"a": 1, "b": 100}


def test_temporal_split_keeps_timestamp_boundaries_disjoint_and_ordered() -> None:
    frame = pd.DataFrame(
        {
            "timestamp": list(pd.date_range("2024-01-01", periods=10).repeat(2)),
            "target": range(20),
        }
    )
    parts = temporal_split(frame, "timestamp", 0.6, 0.2)
    train_times = set(parts.train["timestamp"])
    validation_times = set(parts.validation["timestamp"])
    test_times = set(parts.test["timestamp"])
    assert train_times.isdisjoint(validation_times | test_times)
    assert validation_times.isdisjoint(test_times)
    assert max(train_times) < min(validation_times) < max(validation_times) < min(test_times)


def test_rolling_origin_splits_expand_without_future_leakage() -> None:
    frame = pd.DataFrame(
        {"timestamp": pd.date_range("2024-01-01", periods=9), "target": range(9)}
    )
    folds = list(rolling_origin_splits(frame, "timestamp", initial_train_size=5, horizon=2))
    assert len(folds) == 2
    for train, test in folds:
        assert train["timestamp"].max() < test["timestamp"].min()


def test_metrics_handle_zero_denominators_and_reject_misaligned_inputs() -> None:
    assert regression_metrics(np.array([0.0, 2.0]), np.array([0.0, 1.0])) == {
        "mae": 0.5,
        "rmse": pytest.approx(np.sqrt(0.5)),
        "smape": 1 / 3,
    }
    with pytest.raises(ValueError, match="matching shapes"):
        regression_metrics(np.array([1.0]), np.array([1.0, 2.0]))
