"""Minimal, artifact-backed prediction API."""
import json
import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI(title="Time-Series Forecast Inference", version="0.1.0")
logger = logging.getLogger(__name__)


class PredictionRequest(BaseModel):
    records: list[dict[str, float]]


@lru_cache(maxsize=1)
def _load_model(path: str) -> tuple[Any, list[str], dict[str, Any]]:
    artifact_path = Path(path)
    metadata_path = artifact_path.with_name("metadata.json")
    if not artifact_path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError(f"Model and metadata must exist next to {artifact_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return joblib.load(artifact_path), metadata["feature_columns"], metadata


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "live"}


@app.get("/ready")
def ready() -> dict[str, str]:
    model_path = os.environ.get("TSML_MODEL_PATH", "artifacts/demo/model.joblib")
    try:
        _load_model(model_path)
    except (OSError, ValueError, KeyError) as error:
        raise HTTPException(status_code=503, detail=f"Model is unavailable: {error}") from error
    return {"status": "ready"}


@app.post("/predict")
def predict(request: PredictionRequest) -> dict[str, Any]:
    if not request.records:
        raise HTTPException(status_code=422, detail="records must not be empty")
    model_path = os.environ.get("TSML_MODEL_PATH", "artifacts/demo/model.joblib")
    try:
        model, feature_columns, metadata = _load_model(model_path)
    except (OSError, ValueError, KeyError) as error:
        raise HTTPException(status_code=503, detail=f"Model is unavailable: {error}") from error

    try:
        features = pd.DataFrame(request.records)
        missing = set(feature_columns).difference(features.columns)
        if missing:
            raise ValueError(f"Missing feature columns: {', '.join(sorted(missing))}")
        values = model.predict(features[feature_columns])
    except (TypeError, ValueError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    model_id = (
        f"{metadata.get('experiment_name', 'model')}:"
        f"{metadata.get('data_fingerprint_sha256', 'unknown')[:12]}"
    )
    logger.info(
        "model_predictions_generated",
        extra={"model_id": model_id, "prediction_count": len(values)},
    )
    return {"model_id": model_id, "predictions": [float(value) for value in values]}
