"""Execute and persist pipeline runs via orchestration.run_pipeline.

Public entry points::

    from pipeline_runs import execute_pipeline_run, get_pipeline_run, list_pipeline_runs

Quality Gate persistence remains inside ``run_pipeline``
(``persist_quality_gate=True``). After that result is finalized, an eligible
run asks ``human_approval.create_approval_request`` for a PENDING request.
That call never approves or deploys.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Callable, Mapping

from pydantic import ValidationError

from db.config import PostgresSettings
from db.connection import DatabaseConnectionError, connect
from human_approval.errors import (
    HumanApprovalConflictError,
    HumanApprovalError,
)
from human_approval.service import (
    create_approval_request,
    get_approval_request,
)
from orchestration.graph import run_pipeline
from orchestration.state import PipelineResult, PipelineRunConfig
from storage.config import MinioSettings
from tracking.config import MlflowSettings
from pipeline_runs.errors import (
    PipelineRunError,
    PipelineRunNotFoundError,
    PipelineRunPersistenceError,
    PipelineRunValidationError,
)
from pipeline_runs.repository import (
    StoredPipelineRun,
    finalize_run,
    get_by_pipeline_run_id,
    insert_running,
    list_recent,
)

logger = logging.getLogger(__name__)


def execute_pipeline_run(
    config: PipelineRunConfig | Mapping[str, Any],
    *,
    postgres_settings: PostgresSettings | None = None,
    minio_settings: MinioSettings | None = None,
    mlflow_settings: MlflowSettings | None = None,
    run_pipeline_fn: Callable[..., PipelineResult] | None = None,
) -> PipelineResult:
    """Persist RUNNING, run the graph synchronously, persist the final result.

    Unexpected exceptions after the RUNNING insert are recorded as an
    ERROR snapshot when possible, then re-raised.
    """
    validated = _coerce_config(config)
    started = datetime.now(timezone.utc)

    try:
        with connect(postgres_settings) as conn:
            insert_running(
                conn,
                validated.pipeline_run_id,
                started_at=started,
            )
    except PipelineRunError:
        raise
    except DatabaseConnectionError as exc:
        raise PipelineRunPersistenceError(str(exc)) from exc

    execute = run_pipeline_fn or run_pipeline
    try:
        result = execute(
            validated,
            postgres_settings=postgres_settings,
            minio_settings=minio_settings,
            mlflow_settings=mlflow_settings,
            persist_quality_gate=True,
        )
    except Exception as exc:
        _persist_unexpected_error(
            validated.pipeline_run_id,
            started_at=started,
            exc=exc,
            postgres_settings=postgres_settings,
        )
        raise

    try:
        with connect(postgres_settings) as conn:
            finalize_run(conn, result)
    except PipelineRunError:
        raise
    except DatabaseConnectionError as exc:
        raise PipelineRunPersistenceError(str(exc)) from exc

    # The pipeline row is already final. Approval failure must not rewrite it.
    _maybe_create_pending_approval(
        result, postgres_settings=postgres_settings
    )
    return result


def get_pipeline_run(
    pipeline_run_id: str,
    *,
    postgres_settings: PostgresSettings | None = None,
) -> StoredPipelineRun:
    """Load one stored pipeline run by ``pipeline_run_id``."""
    cleaned = _require_pipeline_run_id(pipeline_run_id)
    try:
        with connect(postgres_settings) as conn:
            stored = get_by_pipeline_run_id(conn, cleaned)
    except DatabaseConnectionError as exc:
        raise PipelineRunPersistenceError(str(exc)) from exc
    if stored is None:
        raise PipelineRunNotFoundError(
            f"No pipeline run for pipeline_run_id={cleaned!r}."
        )
    return stored


def list_pipeline_runs(
    *,
    limit: int = 50,
    offset: int = 0,
    postgres_settings: PostgresSettings | None = None,
) -> list[StoredPipelineRun]:
    """List recent pipeline runs (newest first)."""
    if limit < 1 or limit > 1000:
        raise PipelineRunValidationError("limit must be between 1 and 1000.")
    if offset < 0:
        raise PipelineRunValidationError("offset must be >= 0.")
    try:
        with connect(postgres_settings) as conn:
            return list_recent(conn, limit=limit, offset=offset)
    except DatabaseConnectionError as exc:
        raise PipelineRunPersistenceError(str(exc)) from exc


def _maybe_create_pending_approval(
    result: PipelineResult,
    *,
    postgres_settings: PostgresSettings | None,
) -> None:
    """Create a PENDING approval when the finalized run is release-eligible.

    Calls ``human_approval.create_approval_request`` — the same function as
    ``POST /api/v1/approvals``. Skips the call unless the pipeline succeeded,
    QA passed, and the persisted gate grants ``release_eligible``. An existing
    request is reused by that function (and by the unique constraint on
    ``pipeline_run_id``). Persistence errors are logged and do not change
    ``result``.
    """
    if result.status != "SUCCEEDED":
        return
    qa = result.qa_report
    gate = result.quality_gate
    if qa is None or qa.decision != "PASS":
        return
    if gate is None or not gate.release_eligible or gate.qa_decision != "PASS":
        return
    if gate.pipeline_run_id != result.pipeline_run_id:
        return

    try:
        created = create_approval_request(
            gate, postgres_settings=postgres_settings
        )
    except HumanApprovalConflictError:
        _log_existing_approval(result.pipeline_run_id, postgres_settings)
        return
    except HumanApprovalError:
        logger.exception(
            "PENDING approval was not created for pipeline_run_id=%s; "
            "pipeline status remains %s.",
            result.pipeline_run_id,
            result.status,
        )
        return
    except Exception:
        logger.exception(
            "PENDING approval was not created for pipeline_run_id=%s; "
            "pipeline status remains %s.",
            result.pipeline_run_id,
            result.status,
        )
        return

    if created.status != "PENDING":
        logger.error(
            "Approval request for pipeline_run_id=%s has status=%s; "
            "automatic creation does not approve.",
            result.pipeline_run_id,
            created.status,
        )
        return
    logger.info(
        "PENDING approval request id=%s for pipeline_run_id=%s.",
        created.id,
        result.pipeline_run_id,
    )


def _log_existing_approval(
    pipeline_run_id: str,
    postgres_settings: PostgresSettings | None,
) -> None:
    """A concurrent or previous request already occupies this pipeline run."""
    try:
        existing = get_approval_request(
            pipeline_run_id, postgres_settings=postgres_settings
        )
    except HumanApprovalError:
        logger.exception(
            "Approval conflict for pipeline_run_id=%s and the existing "
            "request could not be loaded. No new request was created.",
            pipeline_run_id,
        )
        return
    logger.info(
        "Reused approval request id=%s status=%s for pipeline_run_id=%s.",
        existing.id,
        existing.status,
        pipeline_run_id,
    )


def _persist_unexpected_error(
    pipeline_run_id: str,
    *,
    started_at: datetime,
    exc: BaseException,
    postgres_settings: PostgresSettings | None,
) -> None:
    finished = datetime.now(timezone.utc)
    result = PipelineResult(
        pipeline_run_id=pipeline_run_id,
        status="ERROR",
        stopped_at=None,
        data_result=None,
        training_result=None,
        qa_report=None,
        quality_gate=None,
        node_meta=[],
        started_at=started_at,
        finished_at=finished,
    )
    try:
        with connect(postgres_settings) as conn:
            finalize_run(conn, result)
    except Exception:  # noqa: BLE001 — best-effort recording
        return


def _coerce_config(
    config: PipelineRunConfig | Mapping[str, Any],
) -> PipelineRunConfig:
    if isinstance(config, PipelineRunConfig):
        return config
    try:
        return PipelineRunConfig.model_validate(config)
    except ValidationError as exc:
        raise PipelineRunValidationError(str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise PipelineRunValidationError(str(exc)) from exc


def _require_pipeline_run_id(pipeline_run_id: str) -> str:
    cleaned = pipeline_run_id.strip()
    if not cleaned:
        raise PipelineRunValidationError("pipeline_run_id must be non-empty.")
    return cleaned
