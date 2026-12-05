import json

import pytest

from tsml_template.config import ExperimentConfig, load_config
from tsml_template.training.run import make_synthetic_data, train_experiment


def test_config_rejects_invalid_split_fractions() -> None:
    with pytest.raises(ValueError, match="less than 1"):
        ExperimentConfig.model_validate(
            {"name": "invalid", "training": {"train_fraction": 0.8, "validation_fraction": 0.2}}
        )


def test_versioning_config_requires_consistent_sources_and_enabled_registry() -> None:
    with pytest.raises(ValueError, match="delta_version requires delta_table_uri"):
        ExperimentConfig.model_validate(
            {"name": "invalid", "data": {"delta_version": 2}}
        )
    with pytest.raises(ValueError, match="only one of path or delta_table_uri"):
        ExperimentConfig.model_validate(
            {
                "name": "invalid",
                "data": {"path": "data.csv", "delta_table_uri": "data/table"},
            }
        )
    with pytest.raises(ValueError, match="tracking to be enabled"):
        ExperimentConfig.model_validate(
            {"name": "invalid", "tracking": {"registered_model_name": "forecast"}}
        )


def test_training_demo_persists_model_metadata_and_metrics(tmp_path) -> None:
    config = ExperimentConfig(
        name="test",
        output_dir=tmp_path / "model",
        data={"lags": [1, 2], "group_column": "series_id"},
    )
    metrics = train_experiment(config, make_synthetic_data(rows_per_series=80, series_count=2))
    metadata = json.loads((tmp_path / "model" / "metadata.json").read_text())
    assert (tmp_path / "model" / "model.joblib").is_file()
    assert set(metrics) == {
        "validation_mae",
        "validation_rmse",
        "validation_smape",
        "test_mae",
        "test_rmse",
        "test_smape",
    }
    assert metadata["feature_columns"] == ["target_lag_1", "target_lag_2"]
    assert metadata["data_reference"] == {"source": "in_memory"}
    assert len(metadata["data_fingerprint_sha256"]) == 64
    assert metadata["runtime"]["scikit_learn"]
    assert all(value >= 0 for value in metrics.values())


def test_training_pins_delta_version_and_records_mlflow_registry_info(
    tmp_path, monkeypatch
) -> None:
    import tsml_template.training.run as training

    frame = make_synthetic_data(rows_per_series=80, series_count=2)
    captured: dict[str, object] = {}

    def fake_read_snapshot(table_uri: str, version: int | None = None):
        assert table_uri == "local/forecast"
        assert version == 7
        return frame, 7

    def fake_log_run(config, metrics, estimator, feature_names, data_reference, fingerprint):
        captured["data_reference"] = data_reference
        captured["fingerprint"] = fingerprint
        return {"run_id": "test-run", "registered_model_version": "3"}

    monkeypatch.setattr(training, "read_snapshot", fake_read_snapshot)
    monkeypatch.setattr(training, "log_run", fake_log_run)
    config = ExperimentConfig(
        name="delta-test",
        output_dir=tmp_path / "delta-model",
        data={
            "delta_table_uri": "local/forecast",
            "delta_version": 7,
            "group_column": "series_id",
            "lags": [1, 2],
        },
        tracking={"enabled": True, "registered_model_name": "forecast"},
    )

    training.train_experiment(config)

    metadata = json.loads((tmp_path / "delta-model" / "metadata.json").read_text())
    assert metadata["data_reference"] == {
        "source": "delta_lake",
        "table_uri": "local/forecast",
        "version": 7,
    }
    assert metadata["mlflow"] == {
        "run_id": "test-run",
        "registered_model_version": "3",
    }
    assert captured["data_reference"] == metadata["data_reference"]
    assert captured["fingerprint"] == metadata["data_fingerprint_sha256"]


def test_load_config_rejects_non_mapping_yaml(tmp_path) -> None:
    path = tmp_path / "invalid.yaml"
    path.write_text("- not\n- a\n- mapping\n")
    with pytest.raises(ValueError, match="YAML mapping"):
        load_config(path)
