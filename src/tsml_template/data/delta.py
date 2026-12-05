"""Optional Delta Lake snapshot and pinned-version readers."""

from collections.abc import Mapping

import pandas as pd


def write_snapshot(
    frame: pd.DataFrame,
    table_uri: str,
    storage_options: Mapping[str, str] | None = None,
) -> int:
    """Write a complete dataset snapshot and return its committed Delta version."""
    try:
        from deltalake import DeltaTable, write_deltalake
    except ImportError as error:
        raise RuntimeError(
            "Delta Lake support is not installed; run `uv sync --extra data-versioning`"
        ) from error
    if frame.empty:
        raise ValueError("Cannot write an empty Delta Lake snapshot")
    options = dict(storage_options) if storage_options is not None else None
    write_deltalake(
        table_uri,
        frame,
        mode="overwrite",
        storage_options=options,
    )
    return int(DeltaTable(table_uri, storage_options=options).version())


def read_snapshot(
    table_uri: str,
    version: int | None = None,
    storage_options: Mapping[str, str] | None = None,
) -> tuple[pd.DataFrame, int]:
    """Read an explicit Delta version or the latest committed version."""
    try:
        from deltalake import DeltaTable
    except ImportError as error:
        raise RuntimeError(
            "Delta Lake support is not installed; run `uv sync --extra data-versioning`"
        ) from error
    if version is not None and version < 0:
        raise ValueError("Delta version must be non-negative")
    options = dict(storage_options) if storage_options is not None else None
    table = DeltaTable(table_uri, version=version, storage_options=options)
    return table.to_pandas(), int(table.version())
