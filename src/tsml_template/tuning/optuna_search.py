"""Optuna search helper for the example random-forest estimator."""

import pandas as pd

from tsml_template.models.sklearn_example import create_estimator


def optimize_random_forest(
    features: pd.DataFrame,
    target: pd.Series,
    validation_features: pd.DataFrame,
    validation_target: pd.Series,
    study_name: str = "forecast-baseline",
    storage: str = "sqlite:///optuna.db",
    n_trials: int = 30,
) -> dict[str, int]:
    """Search forest size/leaf size with a resumable local SQLite study."""
    try:
        import optuna
    except ImportError as error:
        raise RuntimeError("Optuna requested but not installed; run `uv sync --extra tuning`") from error
    if n_trials < 1:
        raise ValueError("n_trials must be positive")

    def objective(trial: "optuna.Trial") -> float:
        estimator = create_estimator()
        estimator.set_params(
            n_estimators=trial.suggest_int("n_estimators", 100, 600, step=100),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 10),
        )
        estimator.fit(features, target)
        predictions = estimator.predict(validation_features)
        return float(((validation_target.to_numpy() - predictions) ** 2).mean() ** 0.5)

    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        load_if_exists=True,
        direction="minimize",
    )
    study.optimize(objective, n_trials=n_trials)
    return {name: int(value) for name, value in study.best_params.items()}
