"""Optional MLflow integration, imported only when tracking is enabled."""

from typing import Any


def log_run(
    config: Any,
    metrics: dict[str, float],
    estimator: Any,
    feature_names: list[str],
    data_reference: dict[str, str | int],
    data_fingerprint: str,
) -> dict[str, str]:
    """Log the run and optionally register its model, returning version identifiers."""
    try:
        import mlflow
        import mlflow.sklearn
    except ImportError as error:
        raise RuntimeError(
            "MLflow tracking requested but not installed; run `uv sync --extra tracking`"
        ) from error

    mlflow.set_tracking_uri(config.tracking.tracking_uri)
    if config.tracking.registry_uri:
        mlflow.set_registry_uri(config.tracking.registry_uri)
    mlflow.set_experiment(config.tracking.experiment_name)
    with mlflow.start_run(run_name=config.name):
        mlflow.log_params(
            {
                "lags": ",".join(map(str, config.data.lags)),
                "random_seed": config.training.random_seed,
                "model": config.training.model,
                "train_fraction": config.training.train_fraction,
                "validation_fraction": config.training.validation_fraction,
                "target_column": config.data.target_column,
                "data_source": str(data_reference["source"]),
                "data_fingerprint_sha256": data_fingerprint,
                **(
                    {
                        "delta_table_uri": str(data_reference["table_uri"]),
                        "delta_version": str(data_reference["version"]),
                    }
                    if data_reference["source"] == "delta_lake"
                    else {}
                ),
            }
        )
        mlflow.log_metrics(metrics)
        mlflow.log_dict(data_reference, "data_reference.json")
        mlflow.log_dict(config.model_dump(mode="json"), "experiment_config.json")
        mlflow.sklearn.log_model(
            estimator,
            artifact_path="model",
            input_example=[{name: 0.0 for name in feature_names}],
        )
        run_id = mlflow.active_run().info.run_id

    run_metadata = {"run_id": run_id}
    if config.tracking.registered_model_name:
        model_version = mlflow.register_model(
            model_uri=f"runs:/{run_id}/model",
            name=config.tracking.registered_model_name,
        )
        run_metadata.update(
            {
                "registered_model_name": model_version.name,
                "registered_model_version": str(model_version.version),
            }
        )
    return run_metadata
