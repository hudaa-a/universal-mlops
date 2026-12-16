"""Training Agent orchestration: TrainingRequest → TrainingResult.

Public entry point::

    from training_agent import train_model
    result = train_model(request)

Reuses ``datasets.service`` for retrieval/verify/download, ``tracking`` for
experiments/runs/params/metrics/tags, and ``model_artifacts`` for model
logging and optional candidate registration.
"""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import train_test_split

from contracts.common import AgentError
from contracts.data import DatasetLineage
from contracts.training import TrainingRequest, TrainingResult
from db.config import DatabaseConfigurationError, PostgresSettings
from db.connection import DatabaseConnectionError
from storage.client import StorageError
from storage.config import MinioSettings, StorageConfigurationError
from tracking.config import MlflowSettings
from tracking.errors import TrackingConfigurationError, TrackingUnavailableError
from training_agent.constants import (
    ARTIFACT_PATH,
    DEFAULT_TEST_SIZE,
    TRAINING_AGENT_VERSION,
)
from training_agent.dataset import (
    download_processed_frame,
    fetch_and_verify_processed_dataset,
    resolve_source_checksum,
    validate_frame_against_request,
)
from training_agent.errors import (
    TrainingAgentError,
    TrainingDatasetError,
    TrainingModelError,
    TrainingTrackingError,
    TrainingValidationError,
)
from training_agent.estimators import (
    compute_metrics,
    resolve_model_type,
    select_binary_pos_label,
    stringify_params,
)
from training_agent.preprocessing import (
    build_training_pipeline,
    prepare_feature_frame,
)
from training_agent.mlflow_logging import (
    create_training_run,
    finish_run,
    log_training_metadata,
    reload_and_check_predictions,
    save_and_log_sklearn_model,
    try_register_candidate,
)

_INFRA_ERRORS = (
    DatabaseConnectionError,
    DatabaseConfigurationError,
    StorageError,
    StorageConfigurationError,
    TrackingConfigurationError,
    TrackingUnavailableError,
)


def train_model(
    request: TrainingRequest,
    *,
    postgres_settings: PostgresSettings | None = None,
    minio_settings: MinioSettings | None = None,
    mlflow_settings: MlflowSettings | None = None,
) -> TrainingResult:
    """Run reproducible sklearn training and return a contract ``TrainingResult``.

    Parameters
    ----------
    request:
        Validated ``TrainingRequest`` (or a mapping accepted by Pydantic).
    postgres_settings / minio_settings / mlflow_settings:
        Optional injected settings for tests and DI.

    Returns
    -------
    TrainingResult
        Always a contract-valid result. Registry failures keep
        ``status="SUCCEEDED"`` with ``registry_outcome="FAILED"``.
    """
    if not isinstance(request, TrainingRequest):
        try:
            request = TrainingRequest.model_validate(request)
        except Exception as exc:
            return _error_result(
                pipeline_run_id=getattr(request, "pipeline_run_id", "invalid"),
                request_id=getattr(request, "request_id", "invalid"),
                code="INVALID_REQUEST",
                message=str(exc),
                status="ERROR",
                retryable=False,
            )

    run_id: str | None = None
    experiment_id: str | None = None

    try:
        lineage = _build_lineage(request, postgres_settings=postgres_settings)
        model_type = resolve_model_type(request.task_type, request.model_type)

        dataset = fetch_and_verify_processed_dataset(
            request,
            postgres_settings=postgres_settings,
            minio_settings=minio_settings,
        )
        frame = download_processed_frame(
            dataset,
            postgres_settings=postgres_settings,
            minio_settings=minio_settings,
        )
        features, target = validate_frame_against_request(frame, request)

        # Roles are fixed from the full feature frame. Transformers are fit
        # on the training split only, inside ``pipeline.fit``.
        x = prepare_feature_frame(frame[features])
        y = frame[target]
        stratify = y if request.task_type == "classification" else None
        try:
            x_train, x_test, y_train, y_test = train_test_split(
                x,
                y,
                test_size=DEFAULT_TEST_SIZE,
                random_state=request.random_seed,
                stratify=stratify,
            )
        except ValueError:
            # Stratify can fail on tiny / imbalanced sets — retry without it.
            x_train, x_test, y_train, y_test = train_test_split(
                x,
                y,
                test_size=DEFAULT_TEST_SIZE,
                random_state=request.random_seed,
                stratify=None,
            )

        prepared = build_training_pipeline(
            model_type,
            random_seed=request.random_seed,
            hyperparams=dict(request.hyperparams),
            feature_frame=x,
        )
        pipeline = prepared.pipeline
        try:
            pipeline.fit(x_train, y_train)
        except ValueError as exc:
            raise TrainingValidationError(
                f"Failed to fit the preprocessing pipeline: {exc}"
            ) from exc
        y_pred = pipeline.predict(x_test)
        metrics = compute_metrics(
            request.task_type,
            np.asarray(y_test),
            np.asarray(y_pred),
        )

        train_params = {
            "model_type": model_type,
            "task_type": request.task_type,
            "target_column": target,
            "random_seed": request.random_seed,
            "test_size": DEFAULT_TEST_SIZE,
            "processed_dataset_id": request.processed_dataset_id,
            "dataset_checksum_sha256": request.dataset_checksum_sha256,
            "n_features": len(features),
            "n_rows": int(len(frame)),
            "numeric_feature_count": len(prepared.numeric_columns),
            "categorical_feature_count": len(prepared.categorical_columns),
            "scale_numeric_features": prepared.scale_numeric,
            "preprocessing": "column_transformer",
            **dict(request.hyperparams),
        }
        if request.task_type == "classification":
            train_classes = []
            for label in np.asarray(y_train).reshape(-1).tolist():
                if label not in train_classes:
                    train_classes.append(label)
            if len(train_classes) == 2:
                train_params["positive_label"] = select_binary_pos_label(
                    np.asarray(y_train)
                )
        if request.source_dataset_id:
            train_params["source_dataset_id"] = request.source_dataset_id
        if request.transform_hash:
            train_params["transform_hash"] = request.transform_hash

        params = stringify_params(train_params)
        tags = {
            "pipeline_run_id": request.pipeline_run_id,
            "request_id": request.request_id,
            "processed_dataset_id": request.processed_dataset_id,
            "dataset_checksum_sha256": request.dataset_checksum_sha256,
            "task_type": request.task_type,
            "model_type": model_type,
            "random_seed": str(request.random_seed),
            "training_agent_version": TRAINING_AGENT_VERSION,
            "agent": "training",
        }
        if request.source_dataset_id:
            tags["source_dataset_id"] = request.source_dataset_id
        if request.transform_hash:
            tags["transform_hash"] = request.transform_hash

        experiment_id, run_id = create_training_run(
            experiment_name=request.experiment_name,
            run_name=f"train-{request.request_id[:8]}",
            tags=tags,
            settings=mlflow_settings,
        )
        log_training_metadata(
            run_id,
            params=params,
            metrics=metrics,
            tags={},
            settings=mlflow_settings,
        )

        x_sample = x_train.iloc[: min(5, len(x_train))]
        y_train_pred = pipeline.predict(x_sample)
        model_uri = save_and_log_sklearn_model(
            run_id,
            pipeline,
            x_sample=x_sample,
            y_pred_sample=np.asarray(y_train_pred),
            artifact_path=ARTIFACT_PATH,
            settings=mlflow_settings,
        )
        reload_and_check_predictions(
            model_uri,
            pipeline,
            x_test.iloc[: min(3, len(x_test))],
            settings=mlflow_settings,
        )
        finish_run(run_id, status="FINISHED", settings=mlflow_settings)

        registry_outcome = "SKIPPED"
        registered_model_name = None
        model_version = None
        candidate_alias = None
        registry_error = None
        if request.register_candidate:
            assert request.registered_model_name is not None
            (
                registry_outcome,
                registered_model_name,
                model_version,
                candidate_alias,
                registry_error,
            ) = try_register_candidate(
                run_id,
                model_uri=model_uri,
                registered_model_name=request.registered_model_name.strip(),
                artifact_path=ARTIFACT_PATH,
                settings=mlflow_settings,
            )

        return TrainingResult(
            status="SUCCEEDED",
            pipeline_run_id=request.pipeline_run_id,
            request_id=request.request_id,
            experiment_id=experiment_id,
            run_id=run_id,
            model_uri=model_uri,
            artifact_path=ARTIFACT_PATH,
            task_type=request.task_type,
            target_column=target,
            feature_columns=features,
            model_type=model_type,
            random_seed=request.random_seed,
            params=params,
            metrics=metrics,
            processed_dataset_id=request.processed_dataset_id,
            source_dataset_id=request.source_dataset_id,
            dataset_checksum_sha256=request.dataset_checksum_sha256,
            transform_hash=request.transform_hash,
            lineage=lineage,
            registry_outcome=registry_outcome,
            registered_model_name=registered_model_name,
            model_version=model_version,
            candidate_alias=candidate_alias,
            registry_error=registry_error,
        )

    except TrainingValidationError as exc:
        _safe_fail_run(run_id, mlflow_settings)
        return _failed_from_request(
            request,
            code="VALIDATION_ERROR",
            message=str(exc),
            status="FAILED",
            retryable=False,
            experiment_id=experiment_id,
            run_id=run_id,
        )
    except TrainingDatasetError as exc:
        _safe_fail_run(run_id, mlflow_settings)
        return _failed_from_request(
            request,
            code="DATASET_ERROR",
            message=str(exc),
            status="FAILED",
            retryable=False,
            experiment_id=experiment_id,
            run_id=run_id,
        )
    except (TrainingModelError, TrainingTrackingError) as exc:
        _safe_fail_run(run_id, mlflow_settings)
        return _failed_from_request(
            request,
            code="TRAINING_ERROR",
            message=str(exc),
            status="FAILED",
            retryable=False,
            experiment_id=experiment_id,
            run_id=run_id,
        )
    except _INFRA_ERRORS as exc:
        _safe_fail_run(run_id, mlflow_settings)
        return _failed_from_request(
            request,
            code="DEPENDENCY_UNAVAILABLE",
            message=str(exc) or "Infrastructure dependency unavailable.",
            status="ERROR",
            retryable=True,
            experiment_id=experiment_id,
            run_id=run_id,
        )
    except TrainingAgentError as exc:
        _safe_fail_run(run_id, mlflow_settings)
        return _failed_from_request(
            request,
            code="TRAINING_ERROR",
            message=str(exc),
            status="FAILED",
            retryable=False,
            experiment_id=experiment_id,
            run_id=run_id,
        )
    except Exception as exc:
        _safe_fail_run(run_id, mlflow_settings)
        return _failed_from_request(
            request,
            code="INTERNAL_ERROR",
            message=str(exc) or "Unexpected training failure.",
            status="ERROR",
            retryable=False,
            experiment_id=experiment_id,
            run_id=run_id,
        )


def _build_lineage(
    request: TrainingRequest,
    *,
    postgres_settings: PostgresSettings | None,
) -> DatasetLineage:
    if not request.source_dataset_id or not request.transform_hash:
        raise TrainingValidationError(
            "source_dataset_id and transform_hash are required to build "
            "DatasetLineage for a successful TrainingResult."
        )
    if request.source_dataset_id == request.processed_dataset_id:
        raise TrainingValidationError(
            "source_dataset_id and processed_dataset_id must differ."
        )
    source_checksum = resolve_source_checksum(
        request.source_dataset_id,
        postgres_settings=postgres_settings,
    )
    return DatasetLineage(
        source_dataset_id=request.source_dataset_id,
        processed_dataset_id=request.processed_dataset_id,
        source_checksum_sha256=source_checksum,
        processed_checksum_sha256=request.dataset_checksum_sha256,
        transform_hash=request.transform_hash,
    )


def _safe_fail_run(
    run_id: str | None,
    settings: MlflowSettings | None,
) -> None:
    if not run_id:
        return
    try:
        finish_run(run_id, status="FAILED", settings=settings)
    except Exception:
        return


def _failed_from_request(
    request: TrainingRequest,
    *,
    code: str,
    message: str,
    status: str,
    retryable: bool,
    experiment_id: str | None = None,
    run_id: str | None = None,
) -> TrainingResult:
    return TrainingResult(
        status=status,  # type: ignore[arg-type]
        pipeline_run_id=request.pipeline_run_id,
        request_id=request.request_id,
        experiment_id=experiment_id,
        run_id=run_id,
        task_type=request.task_type,
        target_column=request.target_column,
        feature_columns=request.feature_columns,
        model_type=request.model_type,
        random_seed=request.random_seed,
        processed_dataset_id=request.processed_dataset_id,
        source_dataset_id=request.source_dataset_id,
        dataset_checksum_sha256=request.dataset_checksum_sha256,
        transform_hash=request.transform_hash,
        registry_outcome="SKIPPED",
        error=AgentError(
            code=code,
            message=message,
            retryable=retryable,
            details={
                "processed_dataset_id": request.processed_dataset_id,
            },
        ),
    )


def _error_result(
    *,
    pipeline_run_id: str,
    request_id: str,
    code: str,
    message: str,
    status: str,
    retryable: bool,
) -> TrainingResult:
    # Ensure required non-empty ids for contract validation.
    pipe = str(pipeline_run_id).strip() or "invalid"
    req = str(request_id).strip() or "invalid"
    return TrainingResult(
        status=status,  # type: ignore[arg-type]
        pipeline_run_id=pipe,
        request_id=req,
        registry_outcome="SKIPPED",
        error=AgentError(code=code, message=message, retryable=retryable),
    )
