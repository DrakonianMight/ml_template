"""Command-line entry points."""

from pathlib import Path

import pandas as pd
import typer

from tsml_template.config import load_config
from tsml_template.data.contracts import validate_timeseries
from tsml_template.data.delta import write_snapshot
from tsml_template.training.run import make_synthetic_data, train_experiment

app = typer.Typer(help="Local-first time-series forecasting project tools.")


@app.command("validate-data")
def validate_data(
    input_path: Path = typer.Option(..., "--input", exists=True, readable=True),
    timestamp: str = typer.Option("timestamp", "--timestamp"),
    target: str = typer.Option("target", "--target"),
    group: str | None = typer.Option(None, "--group"),
) -> None:
    """Validate a CSV against the forecasting data contract."""
    frame = pd.read_csv(input_path)
    validated = validate_timeseries(frame, timestamp, target, group)
    typer.echo(f"Valid: {len(validated)} rows, {validated[timestamp].nunique()} timestamps")


@app.command("snapshot-data")
def snapshot_data(
    input_path: Path = typer.Option(..., "--input", exists=True, readable=True),
    table_uri: str = typer.Option(..., "--table-uri"),
    timestamp: str = typer.Option("timestamp", "--timestamp"),
    target: str = typer.Option("target", "--target"),
    group: str | None = typer.Option(None, "--group"),
) -> None:
    """Write a validated full-data snapshot to a local or object-store Delta table."""
    frame = pd.read_csv(input_path)
    validated = validate_timeseries(frame, timestamp, target, group)
    version = write_snapshot(validated, table_uri)
    typer.echo(f"Committed Delta version {version} to {table_uri} ({len(validated)} rows)")


@app.command("train-demo")
def train_demo(
    config: Path = typer.Option(..., "--config", exists=True, readable=True),
    tracking: bool = typer.Option(False, "--tracking"),
) -> None:
    """Train and evaluate the reproducible synthetic forecasting example."""
    experiment = load_config(config)
    if tracking:
        experiment = experiment.model_copy(
            update={"tracking": experiment.tracking.model_copy(update={"enabled": True})}
        )
    frame = None
    data_reference = None
    if experiment.data.path is None:
        if experiment.data.delta_table_uri is None:
            frame = make_synthetic_data(random_seed=experiment.training.random_seed)
            data_reference = {
                "source": "synthetic",
                "name": "synthetic-panel",
                "seed": experiment.training.random_seed,
            }
    metrics = train_experiment(experiment, frame, data_reference)
    typer.echo(f"Metrics: {metrics}")
    typer.echo(f"Artifacts: {experiment.output_dir.resolve()}")


if __name__ == "__main__":
    app()
