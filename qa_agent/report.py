"""Assemble contract-valid ``QAReport`` instances."""

from __future__ import annotations

from contracts.common import AgentError
from contracts.enums import QADecision, TaskType
from contracts.qa import QACheckResult, QAReport
from contracts.training import TrainingResult


def build_report(
    *,
    decision: QADecision,
    pipeline_run_id: str,
    request_id: str,
    training: TrainingResult,
    checks: list[QACheckResult],
    reasons: list[str],
    metrics_evaluated: dict[str, float],
    error: AgentError | None = None,
) -> QAReport:
    """Build a ``QAReport`` from a SUCCEEDED ``TrainingResult`` lineage."""
    if training.run_id is None or training.model_uri is None:
        raise ValueError("TrainingResult is missing run_id or model_uri.")
    if training.task_type is None:
        raise ValueError("TrainingResult is missing task_type.")
    if training.processed_dataset_id is None:
        raise ValueError("TrainingResult is missing processed_dataset_id.")
    if training.dataset_checksum_sha256 is None:
        raise ValueError("TrainingResult is missing dataset_checksum_sha256.")

    return QAReport(
        decision=decision,
        pipeline_run_id=pipeline_run_id,
        request_id=request_id,
        run_id=training.run_id,
        model_uri=training.model_uri,
        task_type=training.task_type,
        processed_dataset_id=training.processed_dataset_id,
        dataset_checksum_sha256=training.dataset_checksum_sha256,
        checks=checks,
        reasons=reasons,
        metrics_evaluated=metrics_evaluated,
        error=error,
    )


def agent_error(
    code: str,
    message: str,
    *,
    retryable: bool = False,
    details: dict[str, str] | None = None,
) -> AgentError:
    """Convenience constructor for ``AgentError``."""
    return AgentError(
        code=code,
        message=message,
        retryable=retryable,
        details=details or {},
    )
