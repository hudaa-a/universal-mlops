"""MLflow logging helpers for the Training Agent (tracking + model_artifacts)."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from contracts.common import AgentError
from contracts.enums import RegistryOutcome
from model_artifacts.errors import (
    ModelArtifactError,
    ModelArtifactValidationError,
)
from model_artifacts.models import log_model_directory, register_logged_model
from model_artifacts.registry import set_model_alias
from tracking import (
    end_run,
    ensure_experiment,
    log_metrics,
    log_params,
    set_tags,
    start_run,
)
from tracking.config import MlflowSettings, get_settings
from tracking.errors import TrackingError, TrackingValidationError
from training_agent.constants import (
    ARTIFACT_PATH,
    CANDIDATE_ALIAS,
    FORBIDDEN_ALIASES,
    TRAINING_AGENT_VERSION,
)
from training_agent.errors import TrainingModelError, TrainingTrackingError
from training_agent.estimators import ensure_safe_sklearn_ensemble

# Install the App-Control-safe ensemble shim before importing mlflow.sklearn.
ensure_safe_sklearn_ensemble()
import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature


def _resolve_settings(settings: MlflowSettings | None) -> MlflowSettings:
    return settings if settings is not None else get_settings()


def create_training_run(
    *,
    experiment_name: str | None,
    run_name: str | None,
    tags: dict[str, str],
    settings: MlflowSettings | None = None,
) -> tuple[str, str]:
    """Ensure experiment and start a run. Returns ``(experiment_id, run_id)``."""
    name = (experiment_name or "training-agent").strip() or "training-agent"
    try:
        experiment_id = ensure_experiment(name, settings=settings)
        run = start_run(
            experiment_id=experiment_id,
            run_name=run_name,
            tags=tags,
            settings=settings,
        )
    except (TrackingError, TrackingValidationError) as exc:
        raise TrainingTrackingError(str(exc)) from exc
    return experiment_id, run.info.run_id


def log_training_metadata(
    run_id: str,
    *,
    params: dict[str, str],
    metrics: dict[str, float],
    tags: dict[str, str],
    settings: MlflowSettings | None = None,
) -> None:
    """Log params, metrics and tags via the tracking Client API."""
    try:
        if params:
            log_params(run_id, params, settings=settings)
        if metrics:
            log_metrics(run_id, metrics, settings=settings)
        if tags:
            set_tags(run_id, tags, settings=settings)
    except (TrackingError, TrackingValidationError) as exc:
        raise TrainingTrackingError(str(exc)) from exc


def save_and_log_sklearn_model(
    run_id: str,
    model: Any,
    *,
    x_sample: Any,
    y_pred_sample: np.ndarray,
    artifact_path: str = ARTIFACT_PATH,
    settings: MlflowSettings | None = None,
) -> str:
    """Persist a sklearn model as an MLflow directory and log it on the run.

    Returns ``runs:/<run_id>/<artifact_path>``.
    """
    tmp_root = Path(tempfile.mkdtemp(prefix="mlops-train-model-"))
    local_model_dir = tmp_root / artifact_path
    try:
        # Avoid blocked hist-GB DLL imports pulled by mlflow.sklearn.
        ensure_safe_sklearn_ensemble()
        signature = infer_signature(x_sample, y_pred_sample)
        if hasattr(x_sample, "iloc"):
            input_example = x_sample.iloc[: min(5, len(x_sample))]
        else:
            input_example = x_sample[: min(5, len(x_sample))]
        # Prefer cloudpickle over skops: skops imports all sklearn estimators
        # (including hist-GB) which Smart App Control may block on Windows.
        mlflow.sklearn.save_model(
            sk_model=model,
            path=str(local_model_dir),
            signature=signature,
            input_example=input_example,
            serialization_format="cloudpickle",
        )

        model_uri = log_model_directory(
            run_id,
            str(local_model_dir),
            artifact_path=artifact_path,
            settings=settings,
        )
        return model_uri
    except (ModelArtifactError, ModelArtifactValidationError) as exc:
        raise TrainingModelError(str(exc)) from exc
    except Exception as exc:
        raise TrainingModelError(
            f"Failed to log sklearn model artifact: {exc}"
        ) from exc


def reload_and_check_predictions(
    model_uri: str,
    model: Any,
    x_check: Any,
    *,
    settings: MlflowSettings | None = None,
) -> None:
    """Reload the logged model and compare predictions to the in-memory model."""
    resolved = _resolve_settings(settings)
    try:
        # load_model resolves runs:/ via the Tracking Server URI.
        mlflow.set_tracking_uri(resolved.tracking_uri)
        loaded = mlflow.sklearn.load_model(model_uri)
        original = model.predict(x_check)
        reloaded = loaded.predict(x_check)
    except Exception as exc:
        raise TrainingModelError(
            f"Logged model reload/prediction check failed: {exc}"
        ) from exc
    if not np.array_equal(original, reloaded):
        try:
            if np.allclose(
                np.asarray(original, dtype=float),
                np.asarray(reloaded, dtype=float),
                equal_nan=True,
            ):
                return
        except (TypeError, ValueError):
            pass
        raise TrainingModelError(
            "Reloaded model predictions do not match the trained model."
        )


def finish_run(
    run_id: str,
    *,
    status: str = "FINISHED",
    settings: MlflowSettings | None = None,
) -> None:
    """Terminate a run (FINISHED / FAILED / KILLED)."""
    try:
        end_run(run_id, status=status, settings=settings)  # type: ignore[arg-type]
    except (TrackingError, TrackingValidationError) as exc:
        raise TrainingTrackingError(str(exc)) from exc


def try_register_candidate(
    run_id: str,
    *,
    model_uri: str,
    registered_model_name: str,
    artifact_path: str = ARTIFACT_PATH,
    settings: MlflowSettings | None = None,
) -> tuple[RegistryOutcome, str | None, str | None, str | None, AgentError | None]:
    """Register the logged model and assign only the ``candidate`` alias.

    Returns
    -------
    registry_outcome, registered_model_name, model_version, candidate_alias, registry_error
    """
    alias = CANDIDATE_ALIAS
    if alias.lower() in FORBIDDEN_ALIASES:
        return (
            "FAILED",
            None,
            None,
            None,
            AgentError(
                code="REGISTRY_ALIAS_FORBIDDEN",
                message="Training Agent refuses forbidden registry aliases.",
                retryable=False,
            ),
        )

    try:
        version = register_logged_model(
            run_id,
            model_uri=model_uri,
            artifact_path=artifact_path,
            registered_model_name=registered_model_name,
            tags={
                "training_agent_version": TRAINING_AGENT_VERSION,
                "alias_policy": "candidate_only",
            },
            settings=settings,
        )
        set_model_alias(
            registered_model_name,
            alias,
            str(version.version),
            settings=settings,
        )
        return (
            "REGISTERED",
            registered_model_name,
            str(version.version),
            alias,
            None,
        )
    except (ModelArtifactError, ModelArtifactValidationError) as exc:
        return (
            "FAILED",
            None,
            None,
            None,
            AgentError(
                code="REGISTRY_FAILED",
                message=str(exc) or "Model Registry registration failed.",
                retryable=True,
            ),
        )
    except Exception as exc:
        return (
            "FAILED",
            None,
            None,
            None,
            AgentError(
                code="REGISTRY_FAILED",
                message=str(exc) or "Model Registry registration failed.",
                retryable=True,
            ),
        )
