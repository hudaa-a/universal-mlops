"""Read-only lineage verification against Tracking and dataset services."""

from __future__ import annotations

from uuid import UUID

from contracts.qa import QACheckResult
from contracts.training import TrainingResult
from datasets.errors import (
    DatasetIntegrityError,
    DatasetNotFoundError,
    DatasetServiceError,
)
from datasets.service import get_dataset
from db.config import DatabaseConfigurationError, PostgresSettings
from db.connection import DatabaseConnectionError
from qa_agent.errors import QADatasetError, QATrackingError
from tracking.config import MlflowSettings
from tracking.errors import (
    RunNotFoundError,
    TrackingConfigurationError,
    TrackingUnavailableError,
    TrackingError,
)
from tracking.runs import get_run

_DATASET_INFRA = (
    DatabaseConnectionError,
    DatabaseConfigurationError,
    DatasetServiceError,
)


def verify_training_run(
    training: TrainingResult,
    *,
    mlflow_settings: MlflowSettings | None = None,
) -> QACheckResult:
    """Confirm the candidate MLflow run exists and is readable.

    Metrics used for thresholds remain those on ``TrainingResult`` (contract
    source of truth for v1). This check only validates run lineage.
    """
    assert training.run_id is not None
    try:
        run = get_run(training.run_id, settings=mlflow_settings)
    except RunNotFoundError as exc:
        return QACheckResult(
            name="training_run",
            status="FAIL",
            message=f"Training run {training.run_id!r} was not found.",
        )
    except (TrackingUnavailableError, TrackingConfigurationError) as exc:
        raise QATrackingError(str(exc)) from exc
    except TrackingError as exc:
        raise QATrackingError(str(exc)) from exc

    status = str(getattr(run.info, "status", "") or "").upper()
    if status and status != "FINISHED":
        return QACheckResult(
            name="training_run",
            status="FAIL",
            message=(
                f"Training run {training.run_id!r} has status {status!r}; "
                "expected FINISHED."
            ),
        )

    experiment_id = str(getattr(run.info, "experiment_id", "") or "")
    if (
        training.experiment_id
        and experiment_id
        and experiment_id != str(training.experiment_id)
    ):
        return QACheckResult(
            name="training_run",
            status="FAIL",
            message=(
                "TrainingResult.experiment_id does not match the MLflow run "
                f"({training.experiment_id!r} vs {experiment_id!r})."
            ),
        )

    return QACheckResult(
        name="training_run",
        status="PASS",
        message=f"Training run {training.run_id!r} is FINISHED and readable.",
    )


def verify_dataset_checksum(
    training: TrainingResult,
    *,
    postgres_settings: PostgresSettings | None = None,
) -> QACheckResult:
    """Confirm processed dataset metadata matches TrainingResult lineage."""
    assert training.processed_dataset_id is not None
    assert training.dataset_checksum_sha256 is not None
    dataset_id = UUID(training.processed_dataset_id)

    try:
        dataset = get_dataset(dataset_id, postgres_settings=postgres_settings)
    except DatasetNotFoundError as exc:
        return QACheckResult(
            name="dataset_lineage",
            status="FAIL",
            message=(
                f"Processed dataset {training.processed_dataset_id!r} "
                "was not found."
            ),
        )
    except _DATASET_INFRA as exc:
        raise QADatasetError(str(exc)) from exc
    except DatasetIntegrityError as exc:
        raise QADatasetError(str(exc)) from exc

    if dataset.status != "ready":
        return QACheckResult(
            name="dataset_lineage",
            status="FAIL",
            message=(
                f"Processed dataset status is {dataset.status!r}; "
                "expected ready."
            ),
        )

    if dataset.checksum_sha256 != training.dataset_checksum_sha256:
        return QACheckResult(
            name="dataset_lineage",
            status="FAIL",
            message=(
                "TrainingResult.dataset_checksum_sha256 does not match "
                "the registered dataset checksum."
            ),
        )

    return QACheckResult(
        name="dataset_lineage",
        status="PASS",
        message=(
            "Processed dataset is ready and checksum matches TrainingResult."
        ),
    )
