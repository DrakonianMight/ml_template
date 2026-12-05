"""End-to-end tabular forecasting training example."""

import hashlib
import json
import platform
from importlib.metadata import version

import joblib
import numpy as np
import pandas as pd

from tsml_template.config import ExperimentConfig
from tsml_template.data.contracts import validate_timeseries
from tsml_template.data.delta import read_snapshot
from tsml_template.data.splits import temporal_split
from tsml_template.evaluation.metrics import regression_metrics
from tsml_template.features.lagged import make_lagged_frame
from tsml_template.models.sklearn_example import create_estimator
from tsml_template.tracking.mlflow_tracking import log_run


def make_synthetic_data(
    rows_per_series: int = 240,
    series_count: int = 3,
    random_seed: int = 42,
) -> pd.DataFrame:
    """Generate deterministic seasonal data for a no-credentials quickstart."""
    if rows_per_series < 10 or series_count < 1:
        raise ValueError("rows_per_series must be at least 10 and series_count must be positive")
    rng = np.random.default_rng(random_seed)
    parts = []
    for series_index in range(series_count):
        time = np.arange(rows_per_series)
        target = (
            10
            + series_index * 3
            + 0.025 * time
            + 2.5 * np.sin(2 * np.pi * time / 7)
            + 0.8 * np.sin(2 * np.pi * time / 30)
            + rng.normal(0, 0.35, rows_per_series)
        )
        parts.append(
            pd.DataFrame(
                {
                    "timestamp": pd.date_range("2022-01-01", periods=rows_per_series, freq="D"),
                    "series_id": f"series-{series_index}",
                    "target": target,
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def train_experiment(
    config: ExperimentConfig,
    frame: pd.DataFrame | None = None,
    data_reference: dict[str, str | int] | None = None,
) -> dict[str, float]:
    """Fit the configured baseline, score validation/test partitions, and persist artifacts."""
    if frame is None:
        if config.data.delta_table_uri is not None:
            frame, version = read_snapshot(
                config.data.delta_table_uri,
                version=config.data.delta_version,
            )
            data_reference = {
                "source": "delta_lake",
                "table_uri": config.data.delta_table_uri,
                "version": version,
            }
        elif config.data.path is not None:
            frame = pd.read_csv(config.data.path)
            data_reference = {"source": "csv", "path": str(config.data.path)}
        else:
            raise ValueError("Set data.path or provide a DataFrame")
    if data_reference is None:
        data_reference = {"source": "in_memory"}

    clean = validate_timeseries(
        frame,
        config.data.timestamp_column,
        config.data.target_column,
        config.data.group_column,
    )
    lagged, feature_names = make_lagged_frame(
        clean,
        config.data.timestamp_column,
        config.data.target_column,
        config.data.lags,
        config.data.group_column,
    )
    partitions = temporal_split(
        lagged,
        config.data.timestamp_column,
        config.training.train_fraction,
        config.training.validation_fraction,
    )
    if partitions.train.empty or partitions.validation.empty or partitions.test.empty:
        raise ValueError("Temporal split produced an empty partition; provide more observations")

    estimator = create_estimator(config.training.random_seed)
    estimator.fit(
        partitions.train[feature_names],
        partitions.train[config.data.target_column],
    )
    metrics: dict[str, float] = {}
    for partition_name in ("validation", "test"):
        partition = getattr(partitions, partition_name)
        metrics.update(
            {
                f"{partition_name}_{name}": value
                for name, value in regression_metrics(
                    partition[config.data.target_column].to_numpy(),
                    estimator.predict(partition[feature_names]),
                ).items()
            }
        )

    config.output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(estimator, config.output_dir / "model.joblib")
    data_fingerprint = _data_fingerprint(clean)
    metadata = {
        "experiment_name": config.name,
        "timestamp_column": config.data.timestamp_column,
        "target_column": config.data.target_column,
        "group_column": config.data.group_column,
        "lags": config.data.lags,
        "feature_columns": feature_names,
        "metrics": metrics,
        "random_seed": config.training.random_seed,
        "data_reference": data_reference,
        "config": config.model_dump(mode="json"),
        "runtime": {
            "python": platform.python_version(),
            "numpy": version("numpy"),
            "pandas": version("pandas"),
            "scikit_learn": version("scikit-learn"),
        },
        "data_fingerprint_sha256": data_fingerprint,
    }
    metadata_path = config.output_dir / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    if config.tracking.enabled:
        metadata["mlflow"] = log_run(
            config,
            metrics,
            estimator,
            feature_names,
            data_reference,
            data_fingerprint,
        )
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metrics


def _data_fingerprint(frame: pd.DataFrame) -> str:
    digest = hashlib.sha256()
    schema = "|".join(f"{column}:{dtype}" for column, dtype in frame.dtypes.items())
    digest.update(schema.encode("utf-8"))
    digest.update(pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes())
    return digest.hexdigest()
