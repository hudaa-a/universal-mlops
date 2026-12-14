"""Integration tests for Quality Gate + Human Approval persistence.

Requires Compose PostgreSQL and:

  sql/003_quality_gate_approval.sql
"""

from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4

import pytest

from contracts.qa import QACheckResult, QAReport
from db.connection import DatabaseConnectionError, connect
from human_approval import (
    HumanApprovalConflictError,
    HumanApprovalNotEligibleError,
    build_release_request,
    create_approval_request,
    get_approval_request,
    is_release_ready,
    submit_approval_decision,
)
from quality_gate import (
    QualityGateConflictError,
    evaluate_quality_gate,
    get_quality_gate_decision,
)

pytestmark = pytest.mark.integration

RUN_ID = "d" * 32
CHECKSUM = "e" * 64


def _fail_if_unavailable(exc: BaseException) -> None:
    pytest.fail(
        "PostgreSQL indisponible ou schéma Quality Gate absent. "
        "docker compose up -d puis appliquer sql/003_quality_gate_approval.sql. "
        "Aucun volume n'a été supprimé. "
        f"Message : {exc}"
    )


def _skipped() -> list[QACheckResult]:
    return [
        QACheckResult(name="robustness", status="SKIPPED", message="n/a"),
        QACheckResult(name="fairness", status="SKIPPED", message="n/a"),
        QACheckResult(
            name="champion_comparison", status="SKIPPED", message="n/a"
        ),
    ]


def _report(
    *,
    pipeline_run_id: str,
    decision: str = "PASS",
) -> QAReport:
    payload = {
        "decision": decision,
        "pipeline_run_id": pipeline_run_id,
        "request_id": str(uuid4()),
        "run_id": RUN_ID,
        "model_uri": f"runs:/{RUN_ID}/model",
        "task_type": "classification",
        "processed_dataset_id": str(uuid4()),
        "dataset_checksum_sha256": CHECKSUM,
        "checks": _skipped(),
        "reasons": [] if decision == "PASS" else ["threshold"],
        "metrics_evaluated": {"accuracy": 0.95},
    }
    if decision == "ERROR":
        payload["error"] = {
            "code": "QA_ERROR",
            "message": "infra",
            "retryable": True,
        }
    return QAReport.model_validate(payload)


@pytest.fixture
def ensure_gate_schema(integration_settings):
    """Require quality_gate / human_approval tables (does not migrate)."""
    try:
        with connect(integration_settings) as conn:
            row = conn.execute(
                """
                SELECT COUNT(*) FROM information_schema.tables
                WHERE table_schema = 'public'
                  AND table_name IN (
                    'quality_gate_decisions',
                    'human_approval_requests',
                    'human_approvals'
                  )
                """
            ).fetchone()
    except DatabaseConnectionError as exc:
        _fail_if_unavailable(exc)

    if row is None or int(row[0]) < 3:
        pytest.fail(
            "Tables Quality Gate/Approval absentes. Appliquer "
            "sql/003_quality_gate_approval.sql : "
            "Get-Content .\\sql\\003_quality_gate_approval.sql -Raw | "
            "docker compose exec -T postgres psql -U mlops_admin -d mlops"
        )


def _cleanup_pipeline(conn, pipeline_run_id: str) -> None:
    conn.execute(
        "DELETE FROM quality_gate_decisions WHERE pipeline_run_id = %s",
        (pipeline_run_id,),
    )


def test_pass_creates_pending_then_approved_release(
    ensure_gate_schema,
    integration_settings,
):
    pipeline = str(uuid4())
    try:
        with connect(integration_settings) as conn:
            _cleanup_pipeline(conn, pipeline)
    except DatabaseConnectionError as exc:
        _fail_if_unavailable(exc)

    report = _report(pipeline_run_id=pipeline, decision="PASS")
    gate = evaluate_quality_gate(
        report,
        persist=True,
        postgres_settings=integration_settings,
    )
    assert gate.release_eligible is True

    loaded = get_quality_gate_decision(
        pipeline, postgres_settings=integration_settings
    )
    assert loaded.release_eligible is True

    request = create_approval_request(
        gate, postgres_settings=integration_settings
    )
    assert request.status == "PENDING"
    assert is_release_ready(
        pipeline, postgres_settings=integration_settings
    ) is False

    with pytest.raises(HumanApprovalNotEligibleError, match="PENDING"):
        build_release_request(
            pipeline, postgres_settings=integration_settings
        )

    when = datetime.now(timezone.utc)
    approval = submit_approval_decision(
        pipeline,
        approved=True,
        approver="reviewer@example.com",
        comment="looks good",
        decided_at=when,
        postgres_settings=integration_settings,
    )
    assert approval.approved is True

    updated = get_approval_request(
        pipeline, postgres_settings=integration_settings
    )
    assert updated.status == "APPROVED"
    assert is_release_ready(
        pipeline, postgres_settings=integration_settings
    ) is True

    release = build_release_request(
        pipeline,
        request_id=str(uuid4()),
        postgres_settings=integration_settings,
    )
    assert release.human_approval.approved is True
    assert release.quality_gate.release_eligible is True
    assert release.run_id == gate.run_id

    with pytest.raises(HumanApprovalConflictError):
        submit_approval_decision(
            pipeline,
            approved=False,
            approver="other@example.com",
            postgres_settings=integration_settings,
        )

    with connect(integration_settings) as conn:
        _cleanup_pipeline(conn, pipeline)


def test_fail_blocks_approval_request(
    ensure_gate_schema,
    integration_settings,
):
    pipeline = str(uuid4())
    try:
        with connect(integration_settings) as conn:
            _cleanup_pipeline(conn, pipeline)
    except DatabaseConnectionError as exc:
        _fail_if_unavailable(exc)

    report = _report(pipeline_run_id=pipeline, decision="FAIL")
    gate = evaluate_quality_gate(
        report,
        persist=True,
        postgres_settings=integration_settings,
    )
    assert gate.release_eligible is False

    with pytest.raises(HumanApprovalNotEligibleError):
        create_approval_request(
            gate, postgres_settings=integration_settings
        )

    assert is_release_ready(
        pipeline, postgres_settings=integration_settings
    ) is False

    with connect(integration_settings) as conn:
        _cleanup_pipeline(conn, pipeline)


def test_rejected_blocks_release(
    ensure_gate_schema,
    integration_settings,
):
    pipeline = str(uuid4())
    try:
        with connect(integration_settings) as conn:
            _cleanup_pipeline(conn, pipeline)
    except DatabaseConnectionError as exc:
        _fail_if_unavailable(exc)

    gate = evaluate_quality_gate(
        _report(pipeline_run_id=pipeline, decision="PASS"),
        persist=True,
        postgres_settings=integration_settings,
    )
    create_approval_request(gate, postgres_settings=integration_settings)
    submit_approval_decision(
        pipeline,
        approved=False,
        approver="reviewer@example.com",
        comment="not ready",
        postgres_settings=integration_settings,
    )
    updated = get_approval_request(
        pipeline, postgres_settings=integration_settings
    )
    assert updated.status == "REJECTED"
    assert is_release_ready(
        pipeline, postgres_settings=integration_settings
    ) is False
    with pytest.raises(HumanApprovalNotEligibleError, match="REJECTED"):
        build_release_request(
            pipeline, postgres_settings=integration_settings
        )

    with connect(integration_settings) as conn:
        _cleanup_pipeline(conn, pipeline)


def test_contradictory_gate_decision_conflicts(
    ensure_gate_schema,
    integration_settings,
):
    pipeline = str(uuid4())
    try:
        with connect(integration_settings) as conn:
            _cleanup_pipeline(conn, pipeline)
    except DatabaseConnectionError as exc:
        _fail_if_unavailable(exc)

    evaluate_quality_gate(
        _report(pipeline_run_id=pipeline, decision="PASS"),
        persist=True,
        postgres_settings=integration_settings,
    )
    # Same pipeline, different QA outcome must not overwrite silently.
    fail_report = _report(pipeline_run_id=pipeline, decision="FAIL")
    with pytest.raises(QualityGateConflictError):
        evaluate_quality_gate(
            fail_report,
            persist=True,
            postgres_settings=integration_settings,
        )

    with connect(integration_settings) as conn:
        _cleanup_pipeline(conn, pipeline)
