"""Scikit-learn estimator factory for the starter workflow."""

from sklearn.ensemble import RandomForestRegressor


def create_estimator(random_seed: int = 42) -> RandomForestRegressor:
    """Create a deterministic CPU baseline; tune its size for your dataset."""
    return RandomForestRegressor(
        n_estimators=200,
        min_samples_leaf=2,
        random_state=random_seed,
        n_jobs=-1,
    )
