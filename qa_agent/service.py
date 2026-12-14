"""QA Agent orchestration: QAEvaluationRequest → QAReport.

Public entry point::

    from qa_agent import evaluate_qa
    report = evaluate_qa(request)

Reuses ``tracking.runs.get_run`` and ``datasets.service.get_dataset`` for
lineage verification. Does not set Registry aliases, register models, or
deploy. Champion / robustness / fairness remain explicit SKIPPED (contract).
"""

from __future__ import annotations

from typing import Any, Mapping

from pydantic import ValidationError

from contracts.qa import QACheckResult, QAEvaluationRequest, QAReport
from db.config import PostgresSettings
from qa_agent.checks import (
    aggregate_decision,
    evaluate_metric_bounds,
    v1_skipped_checks,
)
from qa_agent.errors import (
    QAAgentError,
    QADatasetError,
    QATrackingError,
    QAValidationError,
)
from qa_agent.lineage import verify_dataset_checksum, verify_training_run
from qa_agent.report import agent_error, build_report
from tracking.config import MlflowSettings


def evaluate_qa(
    request: QAEvaluationRequest | Mapping[str, Any],
    *,
    mlflow_settings: MlflowSettings | None = None,
    postgres_settings: PostgresSettings | None = None,
    verify_mlflow_run: bool = True,
    verify_dataset: bool = True,
) -> QAReport:
    """Evaluate a SUCCEEDED ``TrainingResult`` under ``QAPolicy``.

    Parameters
    ----------
    request:
        ``QAEvaluationRequest`` or a mapping accepted by Pydantic.
    mlflow_settings / postgres_settings:
        Optional injected settings for tests and DI.
    verify_mlflow_run:
        When true (default), confirm the training run exists via Tracking.
    verify_dataset:
        When true (default), confirm processed dataset checksum via
        ``datasets.service.get_dataset``.

    Returns
    -------
    QAReport
        Contract-valid PASS, FAIL, or ERROR report. Always includes
        robustness / fairness / champion_comparison as SKIPPED in v1.
    """
    validated = _coerce_request(request)
    training = validated.training
    policy = validated.policy
    checks = list(v1_skipped_checks())
    metrics = dict(training.metrics)

    try:
        if verify_mlflow_run:
            checks.append(
                verify_training_run(training, mlflow_settings=mlflow_settings)
            )
        if verify_dataset:
            checks.append(
                verify_dataset_checksum(
                    training, postgres_settings=postgres_settings
                )
            )
        checks.extend(evaluate_metric_bounds(metrics, policy))
    except QATrackingError as exc:
        return _error_report(
            validated,
            code="TRACKING_UNAVAILABLE",
            message=str(exc),
            retryable=True,
            metrics_evaluated=metrics,
            prior_checks=checks,
        )
    except QADatasetError as exc:
        return _error_report(
            validated,
            code="DATASET_UNAVAILABLE",
            message=str(exc),
            retryable=True,
            metrics_evaluated=metrics,
            prior_checks=checks,
        )
    except QAAgentError as exc:
        return _error_report(
            validated,
            code="QA_AGENT_ERROR",
            message=str(exc),
            retryable=False,
            metrics_evaluated=metrics,
            prior_checks=checks,
        )
    except Exception as exc:  # noqa: BLE001 — map unexpected infra to ERROR
        return _error_report(
            validated,
            code="UNEXPECTED_ERROR",
            message=str(exc),
            retryable=False,
            metrics_evaluated=metrics,
            prior_checks=checks,
        )

    decision, reasons = aggregate_decision(checks)
    if decision == "ERROR":
        return build_report(
            decision="ERROR",
            pipeline_run_id=validated.pipeline_run_id,
            request_id=validated.request_id,
            training=training,
            checks=checks,
            reasons=reasons,
            metrics_evaluated=metrics,
            error=agent_error(
                "CHECK_ERROR",
                reasons[0] if reasons else "QA check reported ERROR.",
                retryable=False,
            ),
        )
    if decision == "FAIL":
        return build_report(
            decision="FAIL",
            pipeline_run_id=validated.pipeline_run_id,
            request_id=validated.request_id,
            training=training,
            checks=checks,
            reasons=reasons,
            metrics_evaluated=metrics,
        )
    return build_report(
        decision="PASS",
        pipeline_run_id=validated.pipeline_run_id,
        request_id=validated.request_id,
        training=training,
        checks=checks,
        reasons=[],
        metrics_evaluated=metrics,
    )


def _coerce_request(
    request: QAEvaluationRequest | Mapping[str, Any],
) -> QAEvaluationRequest:
    if isinstance(request, QAEvaluationRequest):
        return request
    try:
        return QAEvaluationRequest.model_validate(request)
    except ValidationError as exc:
        raise QAValidationError(str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise QAValidationError(str(exc)) from exc


def _error_report(
    request: QAEvaluationRequest,
    *,
    code: str,
    message: str,
    retryable: bool,
    metrics_evaluated: dict[str, float],
    prior_checks: list[QACheckResult] | None = None,
) -> QAReport:
    checks = list(v1_skipped_checks())
    seen = {check.name for check in checks}
    if prior_checks:
        for check in prior_checks:
            if check.name in seen:
                continue
            checks.append(check)
            seen.add(check.name)
    checks.append(
        QACheckResult(
            name="evaluation",
            status="ERROR",
            message=message,
        )
    )
    return build_report(
        decision="ERROR",
        pipeline_run_id=request.pipeline_run_id,
        request_id=request.request_id,
        training=request.training,
        checks=checks,
        reasons=[f"evaluation: {message}"],
        metrics_evaluated=metrics_evaluated,
        error=agent_error(code, message, retryable=retryable),
    )
