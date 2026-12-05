"""Expanding-window rolling-origin splits."""

from collections.abc import Iterator

import pandas as pd


def rolling_origin_splits(
    frame: pd.DataFrame,
    timestamp_column: str,
    initial_train_size: int,
    horizon: int,
    step: int | None = None,
) -> Iterator[tuple[pd.DataFrame, pd.DataFrame]]:
    """Yield expanding train windows and sequential timestamp horizons."""
    if timestamp_column not in frame:
        raise ValueError(f"Missing timestamp column: {timestamp_column}")
    if initial_train_size < 1 or horizon < 1:
        raise ValueError("initial_train_size and horizon must be positive")
    step = horizon if step is None else step
    if step < 1:
        raise ValueError("step must be positive")
    if frame[timestamp_column].isna().any():
        raise ValueError(f"{timestamp_column} must not contain missing values")
    timestamps = pd.Index(frame[timestamp_column].dropna().unique()).sort_values()
    if initial_train_size + horizon > len(timestamps):
        raise ValueError("Not enough unique timestamps for the requested initial window and horizon")

    origin = initial_train_size
    while origin + horizon <= len(timestamps):
        train_times = timestamps[:origin]
        test_times = timestamps[origin : origin + horizon]
        yield (
            frame.loc[frame[timestamp_column].isin(train_times)].copy(),
            frame.loc[frame[timestamp_column].isin(test_times)].copy(),
        )
        origin += step
