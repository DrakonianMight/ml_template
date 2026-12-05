"""Typed experiment configuration loaded from YAML."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DataConfig(StrictModel):
    path: Path | None = None
    delta_table_uri: str | None = None
    delta_version: int | None = None
    timestamp_column: str = "timestamp"
    target_column: str = "target"
    group_column: str | None = None
    lags: list[int] = Field(default_factory=lambda: [1, 2, 3])

    @model_validator(mode="after")
    def validate_data_config(self) -> "DataConfig":
        if not self.lags or any(lag < 1 for lag in self.lags):
            raise ValueError("lags must contain positive integers")
        if len(set(self.lags)) != len(self.lags):
            raise ValueError("lags must not contain duplicates")
        if self.delta_table_uri is not None and not self.delta_table_uri.strip():
            raise ValueError("delta_table_uri must not be empty")
        if self.path is not None and self.delta_table_uri is not None:
            raise ValueError("Set only one of path or delta_table_uri")
        if self.delta_version is not None:
            if self.delta_table_uri is None:
                raise ValueError("delta_version requires delta_table_uri")
            if self.delta_version < 0:
                raise ValueError("delta_version must be non-negative")
        return self


class TrainingConfig(StrictModel):
    train_fraction: float = 0.7
    validation_fraction: float = 0.15
    random_seed: int = 42
    model: Literal["random_forest"] = "random_forest"

    @model_validator(mode="after")
    def validate_fractions(self) -> "TrainingConfig":
        if not 0 < self.train_fraction < 1:
            raise ValueError("train_fraction must be between 0 and 1")
        if not 0 < self.validation_fraction < 1:
            raise ValueError("validation_fraction must be between 0 and 1")
        if self.train_fraction + self.validation_fraction >= 1:
            raise ValueError("train_fraction + validation_fraction must be less than 1")
        return self


class TrackingConfig(StrictModel):
    enabled: bool = False
    experiment_name: str = "timeseries-ml-template"
    tracking_uri: str = "./mlruns"
    registry_uri: str | None = None
    registered_model_name: str | None = None

    @model_validator(mode="after")
    def validate_registry(self) -> "TrackingConfig":
        if (self.registry_uri or self.registered_model_name) and not self.enabled:
            raise ValueError("Model registry settings require tracking to be enabled")
        if self.registered_model_name and not self.registered_model_name.strip():
            raise ValueError("registered_model_name must not be empty")
        return self


class ExperimentConfig(StrictModel):
    name: str
    data: DataConfig = Field(default_factory=DataConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    tracking: TrackingConfig = Field(default_factory=TrackingConfig)
    output_dir: Path = Path("artifacts")


def load_config(path: str | Path) -> ExperimentConfig:
    """Load and validate an experiment YAML file."""
    config_path = Path(path)
    with config_path.open(encoding="utf-8") as file:
        raw = yaml.safe_load(file)
    if not isinstance(raw, dict):
        raise ValueError(f"Expected a YAML mapping in {config_path}")
    return ExperimentConfig.model_validate(raw)
