"""Lag feature generation that respects independent time series."""

import pandas as pd

from tsml_template.data.contracts import validate_timeseries


def make_lagged_frame(
    frame: pd.DataFrame,
    timestamp_column: str,
    target_column: str,
    lags: list[int],
    group_column: str | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Create supervised rows using only earlier target observations."""
    if not lags or any(lag < 1 for lag in lags):
        raise ValueError("lags must contain positive integers")
    if len(set(lags)) != len(lags):
        raise ValueError("lags must not contain duplicates")
    result = validate_timeseries(frame, timestamp_column, target_column, group_column)
    feature_names = [f"{target_column}_lag_{lag}" for lag in lags]
    groups = result.groupby(group_column, sort=False)[target_column] if group_column else None
    for lag, feature_name in zip(lags, feature_names, strict=True):
        result[feature_name] = groups.shift(lag) if groups is not None else result[target_column].shift(lag)
    return result.dropna(subset=feature_names).reset_index(drop=True), feature_names
