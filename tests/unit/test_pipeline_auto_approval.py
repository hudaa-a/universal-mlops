"""Automatic PENDING approval after an eligible pipeline run is finalized."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest

from contracts.gate import HumanApproval, QualityGateDecision
from contracts.qa import QACheckResult, QAReport
from human_approval.errors import (
    HumanApprovalConflictError,
    HumanApprovalNotEligibleError,
    HumanApprovalPersistenceError,
)
from human_approval.models import ApprovalRequest
from human_approval.service import (
    create_approval_request as approval_create,
    submit_approval_decision,
)
from orchestration.state import PipelineResult, PipelineRunConfig, TrainingSpec
from pipeline_runs.service import create_approval_request as pipeline_create
from pipeline_runs.service import execute_pipeline_run

PIPELINE = str(uuid4())
SOURCE = str(uuid4())
PROCESSED = str(uuid4())
CHECKSUM = "ab" * 32
RUN_ID = "c" * 32
MODEL_URI = f"runs:/{RUN_ID}/model"
STARTED = datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc)
FINISHED = datetime(2026, 6, 1, 12, 5, tzinfo=timezone.utc)


def _checks() -> list[QACheckResult]:
    return [
        QACheckResult(name="robustness", status="SKIPPED", message="n/a"),
        QACheckResult(name="fairness", status="SKIPPED", message="n/a"),
        QACheckResult(name="champion_comparison", status="SKIPPED", message="n/a"),
    ]


def _qa(decision: str = "PASS") -> QAReport:
    return QAReport.model_validate(
        {
            "decision": decision,
            "pipeline_run_id": PIPELINE,
            "request_id": f"{PIPELINE}:qa",
            "run_id": RUN_ID,
            "model_uri": MODEL_URI,
            "task_type": "classification",
            "processed_dataset_id": PROCESSED,
            "dataset_checksum_sha256": CHECKSUM,
            "checks": _checks(),
            "reasons": [] if decision == "PASS" else ["metric below bound"],
            "metrics_evaluated": {"accuracy": 0.9},
        }
    )


def _gate(*, eligible: bool, qa: str = "PASS") -> QualityGateDecision:
    reasons: list[str] = []
    if not eligible:
        reasons = ["release eligibility was not granted"]
    if qa != "PASS":
        reasons = [f"QA decision is {qa}."]
        eligible = False
    return QualityGateDecision(
        pipeline_run_id=PIPELINE,
        qa_decision=qa,  # type: ignore[arg-type]
        release_eligible=eligible,
        policy_id="default-v1",
        run_id=RUN_ID,
        model_uri=MODEL_URI,
        processed_dataset_id=PROCESSED,
        reasons=reasons,
        decided_at=FINISHED,
    )


def _result(
    *,
    status: str = "SUCCEEDED",
    qa: str | None = "PASS",
    eligible: bool | None = True,
) -> PipelineResult:
    report = _qa(qa) if qa is not None else None
    gate = None
    if eligible is not None and qa is not None:
        gate = _gate(eligible=bool(eligible), qa=qa)
    return PipelineResult(
        pipeline_run_id=PIPELINE,
        status=status,  # type: ignore[arg-type]
        started_at=STARTED,
        finished_at=FINISHED,
        qa_report=report,
        quality_gate=gate,
    )


def _pending() -> ApprovalRequest:
    return ApprovalRequest(
        id=uuid4(),
        pipeline_run_id=PIPELINE,
        quality_gate_decision_id=uuid4(),
        status="PENDING",
        run_id=RUN_ID,
        model_uri=MODEL_URI,
        processed_dataset_id=PROCESSED,
        created_at=FINISHED,
        updated_at=FINISHED,
    )


def _config() -> PipelineRunConfig:
    from contracts.data import DataAgentRequest

    return PipelineRunConfig(
        pipeline_run_id=PIPELINE,
        data=DataAgentRequest(
            pipeline_run_id=PIPELINE,
            request_id=str(uuid4()),
            source_dataset_id=SOURCE,
        ),
        training=TrainingSpec(
            task_type="classification",
            target_column="label",
        ),
    )


def _execute(result: PipelineResult, **patches: object) -> tuple[PipelineResult, dict]:
    calls: dict[str, object] = {"order": []}

    @contextmanager
    def fake_connect(settings=None):
        yield MagicMock()

    def fake_insert(conn, pipeline_run_id, *, started_at):
        calls["order"].append("insert")  # type: ignore[union-attr]

    def fake_finalize(conn, pipeline_result):
        calls["order"].append("finalize")  # type: ignore[union-attr]
        calls["final_status"] = pipeline_result.status

    def fake_run(config, **kwargs):
        calls["order"].append("run")  # type: ignore[union-attr]
        assert kwargs.get("persist_quality_gate") is True
        return result

    create = patches.get("create", MagicMock(return_value=_pending()))
    get_request = patches.get("get_request", MagicMock(return_value=_pending()))

    with (
        patch("pipeline_runs.service.connect", fake_connect),
        patch("pipeline_runs.service.insert_running", fake_insert),
        patch("pipeline_runs.service.finalize_run", fake_finalize),
        patch("pipeline_runs.service.create_approval_request", create),
        patch("pipeline_runs.service.get_approval_request", get_request),
    ):
        out = execute_pipeline_run(_config(), run_pipeline_fn=fake_run)
    calls["create"] = create
    calls["get_request"] = get_request
    return out, calls


def test_reuses_the_approval_service_function():
    assert pipeline_create is approval_create


def test_eligible_run_creates_pending_after_finalize():
    create = MagicMock(return_value=_pending())
    out, calls = _execute(_result(), create=create)
    assert out.status == "SUCCEEDED"
    assert calls["order"] == ["insert", "run", "finalize"]
    assert calls["final_status"] == "SUCCEEDED"
    create.assert_called_once()
    gate = create.call_args.args[0]
    assert gate.release_eligible is True
    assert gate.qa_decision == "PASS"
    assert create.call_args.kwargs["postgres_settings"] is None
    calls["get_request"].assert_not_called()


def test_pass_without_eligibility_creates_nothing():
    create = MagicMock()
    out, calls = _execute(_result(eligible=False), create=create)
    assert out.status == "SUCCEEDED"
    create.assert_not_called()


def test_failed_pipeline_creates_nothing():
    create = MagicMock()
    out, _ = _execute(_result(status="FAILED", qa=None, eligible=None), create=create)
    assert out.status == "FAILED"
    create.assert_not_called()


def test_qa_fail_creates_nothing():
    create = MagicMock()
    out, _ = _execute(_result(status="FAILED", qa="FAIL", eligible=False), create=create)
    assert out.status == "FAILED"
    create.assert_not_called()


def test_existing_pending_is_reused():
    existing = _pending()
    create = MagicMock(return_value=existing)
    out, calls = _execute(_result(), create=create)
    again, _ = _execute(_result(), create=create)
    assert out.status == "SUCCEEDED"
    assert again.status == "SUCCEEDED"
    assert create.call_count == 2
    assert create.call_args_list[0].args[0].pipeline_run_id == PIPELINE
    calls["get_request"].assert_not_called()


def test_conflict_loads_existing_request_and_keeps_success():
    existing = _pending()
    create = MagicMock(side_effect=HumanApprovalConflictError("already exists"))
    get_request = MagicMock(return_value=existing)
    out, calls = _execute(_result(), create=create, get_request=get_request)
    assert out.status == "SUCCEEDED"
    assert calls["final_status"] == "SUCCEEDED"
    get_request.assert_called_once_with(PIPELINE, postgres_settings=None)


def test_repeated_conflict_does_not_duplicate():
    create = MagicMock(side_effect=HumanApprovalConflictError("already exists"))
    get_request = MagicMock(return_value=_pending())
    _execute(_result(), create=create, get_request=get_request)
    _execute(_result(), create=create, get_request=get_request)
    assert create.call_count == 2
    assert get_request.call_count == 2


def test_persistence_failure_keeps_succeeded_pipeline():
    create = MagicMock(
        side_effect=HumanApprovalPersistenceError("database unavailable")
    )
    out, calls = _execute(_result(), create=create)
    assert out.status == "SUCCEEDED"
    assert calls["final_status"] == "SUCCEEDED"
    assert calls["order"] == ["insert", "run", "finalize"]
    create.assert_called_once()


def test_automatic_path_does_not_approve():
    approved = _pending()
    approved = ApprovalRequest(
        id=approved.id,
        pipeline_run_id=PIPELINE,
        quality_gate_decision_id=approved.quality_gate_decision_id,
        status="APPROVED",
        run_id=RUN_ID,
        model_uri=MODEL_URI,
        processed_dataset_id=PROCESSED,
        created_at=FINISHED,
        updated_at=FINISHED,
        decision=HumanApproval(
            pipeline_run_id=PIPELINE,
            approved=True,
            approver="auto@example.com",
            approved_at=FINISHED,
        ),
    )
    create = MagicMock(return_value=approved)
    out, _ = _execute(_result(), create=create)
    assert out.status == "SUCCEEDED"
    create.assert_called_once()


@patch("human_approval.service.connect")
@patch("human_approval.service.save_or_get_compatible")
@patch("human_approval.service.create_request_from_gate")
def test_manual_create_still_returns_pending(mock_insert, _save, mock_connect):
    mock_connect.return_value.__enter__.return_value = MagicMock()
    mock_connect.return_value.__exit__.return_value = False
    mock_insert.return_value = _pending()
    created = approval_create(_gate(eligible=True))
    assert created.status == "PENDING"
    mock_insert.assert_called_once()


def test_manual_create_still_rejects_ineligible_gate():
    with pytest.raises(HumanApprovalNotEligibleError, match="release_eligible"):
        approval_create(_gate(eligible=False))


@patch("human_approval.service.connect")
@patch("human_approval.service.record_decision")
def test_manual_decision_still_records_approved_and_rejected(mock_record, mock_connect):
    mock_connect.return_value.__enter__.return_value = MagicMock()
    mock_connect.return_value.__exit__.return_value = False

    def _row(approved: bool) -> ApprovalRequest:
        when = FINISHED
        return ApprovalRequest(
            id=uuid4(),
            pipeline_run_id=PIPELINE,
            quality_gate_decision_id=uuid4(),
            status="APPROVED" if approved else "REJECTED",
            run_id=RUN_ID,
            model_uri=MODEL_URI,
            processed_dataset_id=PROCESSED,
            created_at=when,
            updated_at=when,
            decision=HumanApproval(
                pipeline_run_id=PIPELINE,
                approved=approved,
                approver="reviewer@example.com",
                approved_at=when,
            ),
        )

    mock_record.return_value = _row(True)
    approved = submit_approval_decision(
        PIPELINE,
        approved=True,
        approver="reviewer@example.com",
        decided_at=FINISHED,
    )
    mock_record.return_value = _row(False)
    rejected = submit_approval_decision(
        PIPELINE,
        approved=False,
        approver="reviewer@example.com",
        decided_at=FINISHED,
    )
    assert approved.approved is True
    assert rejected.approved is False
    assert mock_record.call_count == 2
