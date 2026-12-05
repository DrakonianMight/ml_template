"""Leakage-aware chronological train/validation/test splits."""

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class TemporalPartitions:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame


def temporal_split(
    frame: pd.DataFrame,
    timestamp_column: str,
    train_fraction: float = 0.7,
    validation_fraction: float = 0.15,
) -> TemporalPartitions:
    """Split rows at unique timestamp boundaries in chronological order."""
    if timestamp_column not in frame:
        raise ValueError(f"Missing timestamp column: {timestamp_column}")
    if not 0 < train_fraction < 1 or not 0 < validation_fraction < 1:
        raise ValueError("Split fractions must be between 0 and 1")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("train_fraction + validation_fraction must be less than 1")
    if frame[timestamp_column].isna().any():
        raise ValueError(f"{timestamp_column} must not contain missing values")

    timestamps = pd.Index(frame[timestamp_column].dropna().unique()).sort_values()
    if len(timestamps) < 3:
        raise ValueError("At least three unique timestamps are required for temporal splitting")

    train_end = max(1, int(len(timestamps) * train_fraction))
    validation_end = max(train_end + 1, int(len(timestamps) * (train_fraction + validation_fraction)))
    validation_end = min(validation_end, len(timestamps) - 1)
    train_times = timestamps[:train_end]
    validation_times = timestamps[train_end:validation_end]
    test_times = timestamps[validation_end:]
    if not len(validation_times) or not len(test_times):
        raise ValueError("Fractions leave an empty validation or test partition")

    return TemporalPartitions(
        train=frame.loc[frame[timestamp_column].isin(train_times)].copy(),
        validation=frame.loc[frame[timestamp_column].isin(validation_times)].copy(),
        test=frame.loc[frame[timestamp_column].isin(test_times)].copy(),
    )
