"""Validation for tabular time-series inputs."""
import numpy as np
import pandas as pd


def validate_timeseries(
    frame: pd.DataFrame,
    timestamp_column: str,
    target_column: str,
    group_column: str | None = None,
) -> pd.DataFrame:
    """Validate a time-series frame and return a sorted copy."""
    required = {timestamp_column, target_column}
    if group_column:
        required.add(group_column)
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")
    if frame.empty:
        raise ValueError("Input data must contain at least one row")

    result = frame.copy()
    result[timestamp_column] = pd.to_datetime(result[timestamp_column], errors="raise")
    if result[timestamp_column].isna().any():
        raise ValueError(f"{timestamp_column} must not contain missing values")
    if result[target_column].isna().any():
        raise ValueError(f"{target_column} must not contain missing values")
    if not pd.api.types.is_numeric_dtype(result[target_column]):
        raise ValueError(f"{target_column} must be numeric")
    if not np.isfinite(result[target_column].to_numpy(dtype=float)).all():
        raise ValueError(f"{target_column} must contain only finite values")
    if group_column and result[group_column].isna().any():
        raise ValueError(f"{group_column} must not contain missing values")

    key_columns = [timestamp_column, group_column] if group_column else [timestamp_column]
    if result.duplicated(key_columns).any():
        raise ValueError(f"Duplicate observations for key columns: {', '.join(key_columns)}")
    return result.sort_values(key_columns, kind="stable").reset_index(drop=True)
