"""Unit tests: Release refuses forged / pending / rejected / missing approval."""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest

from contracts.gate import HumanApproval, QualityGateDecision, ReleaseRequest
from human_approval.models import ApprovalRequest
from release_agent import InMemoryDeployer, release_model
from release_agent.errors import ReleaseApprovalError, ReleaseGateError
from release_agent.k8s.config import ReleaseKubeSettings
from release_agent.validation import assert_gate_and_approval

PIPELINE = str(uuid4())
RUN_ID = "1" * 32
DATASET_ID = str(uuid4())
GATE_ROW_ID = uuid4()
REQ_ID = uuid4()


def _gate(*, eligible: bool = True) -> QualityGateDecision:
    return QualityGateDecision(
        pipeline_run_id=PIPELINE,
        qa_decision="PASS" if eligible else "FAIL",
        release_eligible=eligible,
        policy_id="default-v1",
        run_id=RUN_ID,
        model_uri=f"runs:/{RUN_ID}/model",
        processed_dataset_id=DATASET_ID,
        reasons=[] if eligible else ["QA FAIL"],
        decided_at=datetime.now(timezone.utc),
    )


def _approval(*, approved: bool = True) -> HumanApproval:
    when = datetime.now(timezone.utc)
    return HumanApproval(
        pipeline_run_id=PIPELINE,
        approved=approved,
        approver="reviewer@example.com",
        approved_at=when,
        comment="ok" if approved else "no",
    )


def _release_request(
    *,
    gate: QualityGateDecision | None = None,
    approval: HumanApproval | None = None,
) -> ReleaseRequest:
    g = gate or _gate(eligible=True)
    a = approval or _approval(approved=True)
    return ReleaseRequest(
        pipeline_run_id=PIPELINE,
        request_id=str(uuid4()),
        quality_gate=g,
        human_approval=a,
        run_id=RUN_ID,
        model_uri=f"runs:/{RUN_ID}/model",
        processed_dataset_id=DATASET_ID,
    )


def _stored_gate(decision: QualityGateDecision) -> MagicMock:
    row = MagicMock()
    row.decision = decision
    row.release_eligible = decision.release_eligible
    row.run_id = decision.run_id
    row.model_uri = decision.model_uri
    row.processed_dataset_id = decision.processed_dataset_id
    return row


def _stored_approval(
    *,
    status: str,
    decision: HumanApproval | None,
    gate: QualityGateDecision,
) -> ApprovalRequest:
    when = datetime.now(timezone.utc)
    return ApprovalRequest(
        id=REQ_ID,
        pipeline_run_id=PIPELINE,
        quality_gate_decision_id=GATE_ROW_ID,
        status=status,  # type: ignore[arg-type]
        run_id=gate.run_id,
        model_uri=gate.model_uri,
        processed_dataset_id=gate.processed_dataset_id,
        created_at=when,
        updated_at=when,
        decision=decision,
    )


@patch("release_agent.validation.connect")
@patch("release_agent.validation.get_request_by_pipeline_run_id")
@patch("release_agent.validation.get_gate_row")
def test_forged_approval_without_persisted_row_refused(
    mock_gate, mock_approval, mock_connect
):
    mock_connect.return_value.__enter__.return_value = MagicMock()
    mock_connect.return_value.__exit__.return_value = False
    mock_gate.return_value = None
    mock_approval.return_value = None
    with pytest.raises(ReleaseGateError, match="No persisted Quality Gate"):
        assert_gate_and_approval(_release_request())


@patch("release_agent.validation.connect")
@patch("release_agent.validation.get_request_by_pipeline_run_id")
@patch("release_agent.validation.get_gate_row")
def test_pending_approval_blocks_release(mock_gate, mock_approval, mock_connect):
    gate = _gate(eligible=True)
    mock_connect.return_value.__enter__.return_value = MagicMock()
    mock_connect.return_value.__exit__.return_value = False
    mock_gate.return_value = _stored_gate(gate)
    mock_approval.return_value = _stored_approval(
        status="PENDING", decision=None, gate=gate
    )
    with pytest.raises(ReleaseApprovalError, match="PENDING"):
        assert_gate_and_approval(_release_request(gate=gate))


@patch("release_agent.validation.connect")
@patch("release_agent.validation.get_request_by_pipeline_run_id")
@patch("release_agent.validation.get_gate_row")
def test_rejected_approval_blocks_release(mock_gate, mock_approval, mock_connect):
    gate = _gate(eligible=True)
    rejected = _approval(approved=False)
    mock_connect.return_value.__enter__.return_value = MagicMock()
    mock_connect.return_value.__exit__.return_value = False
    mock_gate.return_value = _stored_gate(gate)
    mock_approval.return_value = _stored_approval(
        status="REJECTED", decision=rejected, gate=gate
    )
    # Client still claims approved — must not bypass persistence.
    with pytest.raises(ReleaseApprovalError, match="REJECTED"):
        assert_gate_and_approval(
            _release_request(gate=gate, approval=_approval(approved=True))
        )


@patch("release_agent.validation.connect")
@patch("release_agent.validation.get_request_by_pipeline_run_id")
@patch("release_agent.validation.get_gate_row")
def test_missing_approval_request_blocks(mock_gate, mock_approval, mock_connect):
    gate = _gate(eligible=True)
    mock_connect.return_value.__enter__.return_value = MagicMock()
    mock_connect.return_value.__exit__.return_value = False
    mock_gate.return_value = _stored_gate(gate)
    mock_approval.return_value = None
    with pytest.raises(ReleaseApprovalError, match="No persisted human approval"):
        assert_gate_and_approval(_release_request(gate=gate))


@patch("release_agent.validation.connect")
@patch("release_agent.validation.get_request_by_pipeline_run_id")
@patch("release_agent.validation.get_gate_row")
def test_approved_persisted_allows_consistency_check(
    mock_gate, mock_approval, mock_connect
):
    gate = _gate(eligible=True)
    approval = _approval(approved=True)
    mock_connect.return_value.__enter__.return_value = MagicMock()
    mock_connect.return_value.__exit__.return_value = False
    mock_gate.return_value = _stored_gate(gate)
    mock_approval.return_value = _stored_approval(
        status="APPROVED", decision=approval, gate=gate
    )
    assert_gate_and_approval(_release_request(gate=gate, approval=approval))


@patch("release_agent.service.verify_candidate_metadata", return_value={"mlflow_run_status": "FINISHED"})
@patch("release_agent.validation.connect")
@patch("release_agent.validation.get_request_by_pipeline_run_id")
@patch("release_agent.validation.get_gate_row")
def test_release_model_deploys_only_when_persisted_approved(
    mock_gate, mock_approval, mock_connect, _meta
):
    gate = _gate(eligible=True)
    approval = _approval(approved=True)
    mock_connect.return_value.__enter__.return_value = MagicMock()
    mock_connect.return_value.__exit__.return_value = False
    mock_gate.return_value = _stored_gate(gate)
    mock_approval.return_value = _stored_approval(
        status="APPROVED", decision=approval, gate=gate
    )
    deployer = InMemoryDeployer()
    result = release_model(
        _release_request(gate=gate, approval=approval),
        deployer=deployer,
        verify_registry=False,
        promote_champion=False,
        kube_settings=ReleaseKubeSettings(
            namespace="mlops-release",
            kubeconfig_path=None,
            context=None,
            container_image="mlops-model-server:local",
            mlflow_tracking_uri="http://host.minikube.internal:5000",
            dry_run=False,
        ),
    )
    assert result.status == "SUCCEEDED"
    assert len(deployer.applies) == 1


@patch("release_agent.service.verify_candidate_metadata", return_value={})
@patch("release_agent.validation.connect")
@patch("release_agent.validation.get_request_by_pipeline_run_id")
@patch("release_agent.validation.get_gate_row")
def test_release_model_refuses_forged_client_approval(
    mock_gate, mock_approval, mock_connect, _meta
):
    mock_connect.return_value.__enter__.return_value = MagicMock()
    mock_connect.return_value.__exit__.return_value = False
    mock_gate.return_value = None
    mock_approval.return_value = None
    deployer = InMemoryDeployer()
    result = release_model(
        _release_request(),
        deployer=deployer,
        verify_registry=False,
        promote_champion=False,
    )
    assert result.status == "FAILED"
    assert deployer.applies == []
