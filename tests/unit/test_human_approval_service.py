"""Unit tests for Human Approval service validation and guards."""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest

from contracts.gate import HumanApproval, QualityGateDecision
from human_approval import (
    ApprovalRequest,
    HumanApprovalNotEligibleError,
    HumanApprovalValidationError,
    create_approval_request,
    list_approval_requests,
    submit_approval_decision,
)
from human_approval.service import is_release_ready

PIPELINE = str(uuid4())
RUN_ID = "c" * 32
DATASET_ID = str(uuid4())


def _eligible_gate(**overrides) -> QualityGateDecision:
    values = {
        "pipeline_run_id": PIPELINE,
        "qa_decision": "PASS",
        "release_eligible": True,
        "policy_id": "default-v1",
        "run_id": RUN_ID,
        "model_uri": f"runs:/{RUN_ID}/model",
        "processed_dataset_id": DATASET_ID,
        "reasons": [],
        "decided_at": datetime.now(timezone.utc),
    }
    values.update(overrides)
    return QualityGateDecision(**values)


def _ineligible_gate() -> QualityGateDecision:
    return QualityGateDecision(
        pipeline_run_id=PIPELINE,
        qa_decision="FAIL",
        release_eligible=False,
        policy_id="default-v1",
        run_id=RUN_ID,
        model_uri=f"runs:/{RUN_ID}/model",
        processed_dataset_id=DATASET_ID,
        reasons=["QA FAIL"],
        decided_at=datetime.now(timezone.utc),
    )


def test_create_approval_rejects_ineligible_gate():
    with pytest.raises(HumanApprovalNotEligibleError, match="release_eligible"):
        create_approval_request(_ineligible_gate())


def test_submit_requires_explicit_bool():
    with pytest.raises(HumanApprovalValidationError, match="explicit bool"):
        submit_approval_decision(
            PIPELINE,
            approved="APPROVED",  # type: ignore[arg-type]
            approver="reviewer@example.com",
        )


def test_submit_rejects_blank_approver():
    with pytest.raises(HumanApprovalValidationError, match="approver"):
        submit_approval_decision(PIPELINE, approved=True, approver="  ")


@patch("human_approval.service.connect")
@patch("human_approval.service.save_or_get_compatible")
@patch("human_approval.service.create_request_from_gate")
def test_create_approval_persists_pending(
    mock_create_request,
    mock_save_gate,
    mock_connect,
):
    gate = _eligible_gate()
    conn = MagicMock()
    mock_connect.return_value.__enter__.return_value = conn
    mock_connect.return_value.__exit__.return_value = False
    pending = ApprovalRequest(
        id=uuid4(),
        pipeline_run_id=PIPELINE,
        quality_gate_decision_id=uuid4(),
        status="PENDING",
        run_id=RUN_ID,
        model_uri=gate.model_uri,
        processed_dataset_id=DATASET_ID,
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )
    mock_create_request.return_value = pending

    result = create_approval_request(gate)

    assert result.status == "PENDING"
    mock_save_gate.assert_called_once()
    mock_create_request.assert_called_once()


@patch("human_approval.service.connect")
@patch("human_approval.service.record_decision")
def test_submit_approval_builds_contract(mock_record, mock_connect):
    conn = MagicMock()
    mock_connect.return_value.__enter__.return_value = conn
    mock_connect.return_value.__exit__.return_value = False
    when = datetime.now(timezone.utc)
    approval = HumanApproval(
        pipeline_run_id=PIPELINE,
        approved=True,
        approver="reviewer@example.com",
        approved_at=when,
    )
    mock_record.return_value = ApprovalRequest(
        id=uuid4(),
        pipeline_run_id=PIPELINE,
        quality_gate_decision_id=uuid4(),
        status="APPROVED",
        run_id=RUN_ID,
        model_uri=f"runs:/{RUN_ID}/model",
        processed_dataset_id=DATASET_ID,
        created_at=when,
        updated_at=when,
        decision=approval,
    )

    result = submit_approval_decision(
        PIPELINE,
        approved=True,
        approver="reviewer@example.com",
        decided_at=when,
    )
    assert result.approved is True
    assert result.approved_at == when


@patch("human_approval.service.connect")
@patch("human_approval.service.get_request_by_pipeline_run_id")
@patch("human_approval.service.get_gate_row")
def test_is_release_ready_false_when_pending(
    mock_gate, mock_request, mock_connect
):
    conn = MagicMock()
    mock_connect.return_value.__enter__.return_value = conn
    mock_connect.return_value.__exit__.return_value = False
    gate = MagicMock()
    gate.release_eligible = True
    mock_gate.return_value = gate
    mock_request.return_value = ApprovalRequest(
        id=uuid4(),
        pipeline_run_id=PIPELINE,
        quality_gate_decision_id=uuid4(),
        status="PENDING",
        run_id=RUN_ID,
        model_uri=f"runs:/{RUN_ID}/model",
        processed_dataset_id=DATASET_ID,
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )
    assert is_release_ready(PIPELINE) is False


@patch("human_approval.service.connect")
@patch("human_approval.service.list_requests_by_status")
def test_list_approval_requests_defaults_pending(
    mock_list, mock_connect
):
    conn = MagicMock()
    mock_connect.return_value.__enter__.return_value = conn
    mock_connect.return_value.__exit__.return_value = False
    pending = ApprovalRequest(
        id=uuid4(),
        pipeline_run_id=PIPELINE,
        quality_gate_decision_id=uuid4(),
        status="PENDING",
        run_id=RUN_ID,
        model_uri=f"runs:/{RUN_ID}/model",
        processed_dataset_id=DATASET_ID,
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )
    mock_list.return_value = [pending]

    result = list_approval_requests()

    assert result == [pending]
    mock_list.assert_called_once_with(
        conn, status="PENDING", limit=50, offset=0
    )


def test_list_approval_requests_rejects_bad_status():
    with pytest.raises(HumanApprovalValidationError, match="status"):
        list_approval_requests(status="WAITING")  # type: ignore[arg-type]


@patch("human_approval.service.connect")
@patch("human_approval.service.get_request_by_pipeline_run_id")
@patch("human_approval.service.get_gate_row")
def test_is_release_ready_false_when_rejected(
    mock_gate, mock_request, mock_connect
):
    conn = MagicMock()
    mock_connect.return_value.__enter__.return_value = conn
    mock_connect.return_value.__exit__.return_value = False
    gate = MagicMock()
    gate.release_eligible = True
    mock_gate.return_value = gate
    when = datetime.now(timezone.utc)
    mock_request.return_value = ApprovalRequest(
        id=uuid4(),
        pipeline_run_id=PIPELINE,
        quality_gate_decision_id=uuid4(),
        status="REJECTED",
        run_id=RUN_ID,
        model_uri=f"runs:/{RUN_ID}/model",
        processed_dataset_id=DATASET_ID,
        created_at=when,
        updated_at=when,
        decision=HumanApproval(
            pipeline_run_id=PIPELINE,
            approved=False,
            approver="reviewer@example.com",
            approved_at=when,
        ),
    )
    assert is_release_ready(PIPELINE) is False
