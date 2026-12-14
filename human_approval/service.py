"""Human Approval workflow for release-eligible Quality Gate decisions.

Public API::

    from human_approval import (
        create_approval_request,
        submit_approval_decision,
        get_approval_request,
        is_release_ready,
        build_release_request,
    )

No automatic approval. Callers must pass an explicit ``approved: bool``.
Does not promote models, set Registry aliases, or deploy to Kubernetes.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Mapping
from uuid import uuid4

from pydantic import ValidationError

from contracts.gate import HumanApproval, QualityGateDecision, ReleaseRequest
from db.config import PostgresSettings
from db.connection import DatabaseConnectionError, connect
from human_approval.errors import (
    HumanApprovalConflictError,
    HumanApprovalError,
    HumanApprovalNotEligibleError,
    HumanApprovalNotFoundError,
    HumanApprovalPersistenceError,
    HumanApprovalValidationError,
)
from human_approval.models import ApprovalRequest, ApprovalRequestStatus
from human_approval.repository import (
    create_request_from_gate,
    get_request_by_pipeline_run_id,
    list_requests_by_status,
    record_decision,
)
from quality_gate.errors import QualityGateNotFoundError
from quality_gate.repository import (
    get_by_pipeline_run_id as get_gate_row,
    save_or_get_compatible,
)


def create_approval_request(
    gate: QualityGateDecision | Mapping[str, Any],
    *,
    postgres_settings: PostgresSettings | None = None,
) -> ApprovalRequest:
    """Create a PENDING approval request when the Quality Gate permits it.

    Persists the gate decision if missing (idempotent for compatible rows).
    Raises ``HumanApprovalNotEligibleError`` when ``release_eligible`` is
    false. Never auto-approves.
    """
    decision = _ensure_decided_at(_coerce_gate(gate))
    if not decision.release_eligible:
        raise HumanApprovalNotEligibleError(
            "Quality Gate did not permit human approval "
            f"(release_eligible=false; reasons={list(decision.reasons)})."
        )
    try:
        with connect(postgres_settings) as conn:
            save_or_get_compatible(conn, decision)
            return create_request_from_gate(conn, decision)
    except HumanApprovalError:
        raise
    except DatabaseConnectionError as exc:
        raise HumanApprovalPersistenceError(str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HumanApprovalPersistenceError(str(exc)) from exc


def submit_approval_decision(
    pipeline_run_id: str,
    *,
    approved: bool,
    approver: str,
    comment: str | None = None,
    decided_at: datetime | None = None,
    postgres_settings: PostgresSettings | None = None,
) -> HumanApproval:
    """Record an explicit APPROVED or REJECTED decision.

    Only the boolean ``approved`` is accepted — never a free-form client
    status string. Rejected and pending releases cannot proceed.
    """
    if not isinstance(approved, bool):
        raise HumanApprovalValidationError(
            "approved must be an explicit bool; never trust a client status."
        )
    cleaned_pipeline = pipeline_run_id.strip()
    cleaned_approver = approver.strip()
    if not cleaned_pipeline:
        raise HumanApprovalValidationError("pipeline_run_id must be non-empty.")
    if not cleaned_approver:
        raise HumanApprovalValidationError("approver must be non-empty.")

    when = decided_at or datetime.now(timezone.utc)
    try:
        approval = HumanApproval(
            pipeline_run_id=cleaned_pipeline,
            approved=approved,
            approver=cleaned_approver,
            comment=comment,
            approved_at=when,
        )
    except ValidationError as exc:
        raise HumanApprovalValidationError(str(exc)) from exc

    try:
        with connect(postgres_settings) as conn:
            updated = record_decision(
                conn,
                pipeline_run_id=cleaned_pipeline,
                approval=approval,
            )
    except HumanApprovalConflictError:
        raise
    except HumanApprovalPersistenceError as exc:
        if "No approval request" in str(exc):
            raise HumanApprovalNotFoundError(str(exc)) from exc
        raise
    except DatabaseConnectionError as exc:
        raise HumanApprovalPersistenceError(str(exc)) from exc

    if updated.decision is None:
        raise HumanApprovalPersistenceError(
            "Decision recorded but HumanApproval payload is missing."
        )
    return updated.decision


def get_approval_request(
    pipeline_run_id: str,
    *,
    postgres_settings: PostgresSettings | None = None,
) -> ApprovalRequest:
    """Load the approval request (PENDING / APPROVED / REJECTED)."""
    cleaned = pipeline_run_id.strip()
    if not cleaned:
        raise HumanApprovalValidationError("pipeline_run_id must be non-empty.")
    try:
        with connect(postgres_settings) as conn:
            request = get_request_by_pipeline_run_id(conn, cleaned)
    except DatabaseConnectionError as exc:
        raise HumanApprovalPersistenceError(str(exc)) from exc
    if request is None:
        raise HumanApprovalNotFoundError(
            f"No approval request for pipeline_run_id={cleaned!r}."
        )
    return request


def list_approval_requests(
    *,
    status: ApprovalRequestStatus | None = "PENDING",
    limit: int = 50,
    offset: int = 0,
    postgres_settings: PostgresSettings | None = None,
) -> list[ApprovalRequest]:
    """List approval requests filtered by status (default PENDING)."""
    if status is not None and status not in {"PENDING", "APPROVED", "REJECTED"}:
        raise HumanApprovalValidationError(
            "status must be PENDING, APPROVED, REJECTED, or omitted."
        )
    try:
        with connect(postgres_settings) as conn:
            return list_requests_by_status(
                conn, status=status, limit=limit, offset=offset
            )
    except HumanApprovalPersistenceError:
        raise
    except DatabaseConnectionError as exc:
        raise HumanApprovalPersistenceError(str(exc)) from exc


def is_release_ready(
    pipeline_run_id: str,
    *,
    postgres_settings: PostgresSettings | None = None,
) -> bool:
    """True only when gate is eligible and human approval is APPROVED."""
    cleaned = pipeline_run_id.strip()
    if not cleaned:
        raise HumanApprovalValidationError("pipeline_run_id must be non-empty.")
    try:
        with connect(postgres_settings) as conn:
            gate = get_gate_row(conn, cleaned)
            if gate is None or not gate.release_eligible:
                return False
            request = get_request_by_pipeline_run_id(conn, cleaned)
            if request is None or request.status != "APPROVED":
                return False
            if request.decision is None or not request.decision.approved:
                return False
            return True
    except DatabaseConnectionError as exc:
        raise HumanApprovalPersistenceError(str(exc)) from exc


def build_release_request(
    pipeline_run_id: str,
    *,
    request_id: str | None = None,
    postgres_settings: PostgresSettings | None = None,
    registered_model_name: str | None = None,
    model_version: str | None = None,
) -> ReleaseRequest:
    """Build a contract ``ReleaseRequest`` when gate + approval allow it.

    Does not deploy or promote — only assembles the Release Agent input.
    Pending or rejected approvals raise ``HumanApprovalNotEligibleError``.
    """
    cleaned = pipeline_run_id.strip()
    if not cleaned:
        raise HumanApprovalValidationError("pipeline_run_id must be non-empty.")

    try:
        with connect(postgres_settings) as conn:
            gate_row = get_gate_row(conn, cleaned)
            if gate_row is None:
                raise QualityGateNotFoundError(
                    f"No Quality Gate decision for pipeline_run_id={cleaned!r}."
                )
            if not gate_row.release_eligible:
                raise HumanApprovalNotEligibleError(
                    "Release blocked: Quality Gate release_eligible=false."
                )
            request = get_request_by_pipeline_run_id(conn, cleaned)
            if request is None:
                raise HumanApprovalNotFoundError(
                    f"No approval request for pipeline_run_id={cleaned!r}."
                )
            if request.status == "PENDING":
                raise HumanApprovalNotEligibleError(
                    "Release blocked: human approval is still PENDING."
                )
            if request.status == "REJECTED" or (
                request.decision is not None and not request.decision.approved
            ):
                raise HumanApprovalNotEligibleError(
                    "Release blocked: human approval was REJECTED."
                )
            if request.decision is None or not request.decision.approved:
                raise HumanApprovalNotEligibleError(
                    "Release blocked: missing approved HumanApproval."
                )
            gate = gate_row.decision
            approval = request.decision
    except (HumanApprovalError, QualityGateNotFoundError):
        raise
    except DatabaseConnectionError as exc:
        raise HumanApprovalPersistenceError(str(exc)) from exc

    try:
        return ReleaseRequest(
            pipeline_run_id=cleaned,
            request_id=(request_id or str(uuid4())).strip(),
            quality_gate=gate,
            human_approval=approval,
            run_id=gate.run_id,
            model_uri=gate.model_uri,
            processed_dataset_id=gate.processed_dataset_id,
            registered_model_name=registered_model_name,
            model_version=model_version,
        )
    except ValidationError as exc:
        raise HumanApprovalValidationError(str(exc)) from exc


def _coerce_gate(
    gate: QualityGateDecision | Mapping[str, Any],
) -> QualityGateDecision:
    if isinstance(gate, QualityGateDecision):
        return gate
    try:
        return QualityGateDecision.model_validate(gate)
    except ValidationError as exc:
        raise HumanApprovalValidationError(str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HumanApprovalValidationError(str(exc)) from exc


def _ensure_decided_at(gate: QualityGateDecision) -> QualityGateDecision:
    if gate.decided_at is not None:
        return gate
    return gate.model_copy(update={"decided_at": datetime.now(timezone.utc)})
