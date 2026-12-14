"""Quality Gate orchestration: QAReport → QualityGateDecision.

Public entry point::

    from quality_gate import evaluate_quality_gate
    decision = evaluate_quality_gate(qa_report)

Does not promote models, set Registry aliases, deploy to Kubernetes, or
create human approvals. Eligibility is granted explicitly only when QA
PASS and the local policy allows it.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Mapping

from pydantic import ValidationError

from contracts.qa import QAReport
from contracts.gate import QualityGateDecision
from db.config import PostgresSettings
from db.connection import DatabaseConnectionError, connect
from quality_gate.errors import (
    QualityGateError,
    QualityGateNotFoundError,
    QualityGatePersistenceError,
    QualityGateValidationError,
)
from quality_gate.policy import QualityGatePolicy
from quality_gate.repository import (
    StoredGateDecision,
    get_by_pipeline_run_id,
    save_or_get_compatible,
)


def evaluate_quality_gate(
    report: QAReport | Mapping[str, Any],
    *,
    policy: QualityGatePolicy | None = None,
    persist: bool = False,
    postgres_settings: PostgresSettings | None = None,
    decided_at: datetime | None = None,
) -> QualityGateDecision:
    """Evaluate a QA report under the Quality Gate policy.

    Parameters
    ----------
    report:
        ``QAReport`` or a mapping accepted by Pydantic.
    policy:
        Local ``QualityGatePolicy`` (defaults to ``default-v1``).
    persist:
        When true, store the decision in PostgreSQL (idempotent for
        compatible repeats; conflicts on contradictions).
    postgres_settings:
        Optional injected settings for tests and DI.
    decided_at:
        Optional timestamp; defaults to UTC now.
    """
    validated = _coerce_report(report)
    resolved = policy or QualityGatePolicy()
    when = decided_at or datetime.now(timezone.utc)
    decision = _decide(validated, resolved, when)

    if persist:
        return _persist(decision, postgres_settings=postgres_settings)
    return decision


def get_quality_gate_decision(
    pipeline_run_id: str,
    *,
    postgres_settings: PostgresSettings | None = None,
) -> QualityGateDecision:
    """Load a previously persisted Quality Gate decision."""
    cleaned = pipeline_run_id.strip()
    if not cleaned:
        raise QualityGateValidationError("pipeline_run_id must be non-empty.")
    try:
        with connect(postgres_settings) as conn:
            stored = get_by_pipeline_run_id(conn, cleaned)
    except DatabaseConnectionError as exc:
        raise QualityGatePersistenceError(str(exc)) from exc
    if stored is None:
        raise QualityGateNotFoundError(
            f"No Quality Gate decision for pipeline_run_id={cleaned!r}."
        )
    return stored.decision


def _decide(
    report: QAReport,
    policy: QualityGatePolicy,
    decided_at: datetime,
) -> QualityGateDecision:
    if report.decision != "PASS":
        reasons = list(report.reasons) or [
            f"QA decision is {report.decision}."
        ]
        reasons = [
            f"Quality Gate rejected progression: {reason}" for reason in reasons
        ]
        return QualityGateDecision.from_qa_report(
            report,
            policy_id=policy.policy_id,
            release_eligible=False,
            reasons=reasons,
            decided_at=decided_at,
        )

    if not policy.grant_on_qa_pass:
        return QualityGateDecision.from_qa_report(
            report,
            policy_id=policy.policy_id,
            release_eligible=False,
            reasons=[
                "Quality Gate policy grant_on_qa_pass=false; "
                "release eligibility denied despite QA PASS."
            ],
            decided_at=decided_at,
        )

    # Explicit grant — never inferred solely by leaving the default False.
    return QualityGateDecision.from_qa_report(
        report,
        policy_id=policy.policy_id,
        release_eligible=True,
        reasons=[],
        decided_at=decided_at,
    )


def _persist(
    decision: QualityGateDecision,
    *,
    postgres_settings: PostgresSettings | None,
) -> QualityGateDecision:
    try:
        with connect(postgres_settings) as conn:
            stored: StoredGateDecision = save_or_get_compatible(conn, decision)
            return stored.decision
    except QualityGateError:
        raise
    except DatabaseConnectionError as exc:
        raise QualityGatePersistenceError(str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise QualityGatePersistenceError(str(exc)) from exc


def _coerce_report(report: QAReport | Mapping[str, Any]) -> QAReport:
    if isinstance(report, QAReport):
        return report
    try:
        return QAReport.model_validate(report)
    except ValidationError as exc:
        raise QualityGateValidationError(str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise QualityGateValidationError(str(exc)) from exc
