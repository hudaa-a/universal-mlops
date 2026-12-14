"""Minimal MLflow model server for Universal MLOps Kubernetes releases.

Contract expected by ``release_agent.k8s.manifests``:

- Listen on port 8080
- ``GET /ready`` when the model is loaded
- Env: ``MODEL_URI``, ``MLFLOW_TRACKING_URI`` (required to resolve ``runs:/``),
  optional ``MLFLOW_RUN_ID``, ``PROCESSED_DATASET_ID``
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from typing import Any

import mlflow
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, model_validator

logger = logging.getLogger("model_server")
logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)

_model: Any | None = None
_load_error: str | None = None
_model_uri: str | None = None


class PredictRequest(BaseModel):
    """Accept either row dicts or raw instance matrices."""

    model_config = ConfigDict(extra="forbid")

    records: list[dict[str, Any]] | None = Field(
        default=None,
        description="List of feature dictionaries (DataFrame rows).",
    )
    instances: list[list[Any]] | None = Field(
        default=None,
        description="List of feature vectors (order must match training).",
    )

    @model_validator(mode="after")
    def _one_payload(self) -> PredictRequest:
        has_records = self.records is not None
        has_instances = self.instances is not None
        if has_records == has_instances:
            raise ValueError("Provide exactly one of records or instances.")
        if has_records and len(self.records) == 0:
            raise ValueError("records must be non-empty.")
        if has_instances and len(self.instances) == 0:
            raise ValueError("instances must be non-empty.")
        return self


class PredictResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    predictions: list[Any]
    model_uri: str


class ReadyResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: str
    model_uri: str | None = None
    error: str | None = None


def _require_env(name: str) -> str:
    value = (os.environ.get(name) or "").strip()
    if not value:
        raise RuntimeError(f"{name} is required.")
    return value


def load_model() -> None:
    """Load the MLflow model referenced by MODEL_URI."""
    global _model, _load_error, _model_uri
    _model = None
    _load_error = None
    try:
        tracking_uri = _require_env("MLFLOW_TRACKING_URI")
        model_uri = _require_env("MODEL_URI")
        mlflow.set_tracking_uri(tracking_uri)
        logger.info(
            "Loading model uri=%s tracking_uri=%s run_id=%s dataset=%s",
            model_uri,
            tracking_uri,
            os.environ.get("MLFLOW_RUN_ID", ""),
            os.environ.get("PROCESSED_DATASET_ID", ""),
        )
        # pyfunc covers sklearn and other MLflow flavors used by Training Agent.
        _model = mlflow.pyfunc.load_model(model_uri)
        _model_uri = model_uri
        _load_error = None
        logger.info("Model loaded successfully.")
    except Exception as exc:
        _model = None
        _model_uri = (os.environ.get("MODEL_URI") or "").strip() or None
        _load_error = str(exc)
        logger.exception("Model loading failed: %s", exc)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_model()
    yield


app = FastAPI(title="Universal MLOps Model Server", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness: process is up (does not require a loaded model)."""
    return {"status": "ok"}


@app.get("/ready", response_model=ReadyResponse)
def ready() -> ReadyResponse:
    """Readiness probe used by Kubernetes manifests."""
    if _model is None:
        raise HTTPException(
            status_code=503,
            detail={
                "status": "not_ready",
                "model_uri": _model_uri,
                "error": _load_error or "Model is not loaded.",
            },
        )
    return ReadyResponse(status="ready", model_uri=_model_uri, error=None)


@app.post("/predict", response_model=PredictResponse)
def predict(body: PredictRequest) -> PredictResponse:
    if _model is None:
        raise HTTPException(
            status_code=503,
            detail={
                "status": "not_ready",
                "error": _load_error or "Model is not loaded.",
            },
        )
    try:
        if body.records is not None:
            frame = pd.DataFrame(body.records)
            preds = _model.predict(frame)
        else:
            assert body.instances is not None
            preds = _model.predict(body.instances)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail={"error": "prediction_failed", "message": str(exc)},
        ) from exc

    if hasattr(preds, "tolist"):
        values = preds.tolist()
    else:
        values = list(preds)
    assert _model_uri is not None
    return PredictResponse(predictions=values, model_uri=_model_uri)


def main() -> None:
    import uvicorn

    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "8080"))
    uvicorn.run("app:app", host=host, port=port, factory=False)


if __name__ == "__main__":
    main()
