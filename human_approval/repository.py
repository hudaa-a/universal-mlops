"""PostgreSQL persistence for human approval requests and decisions.

Apply ``sql/003_quality_gate_approval.sql`` before using these helpers.
Commit/rollback remain the caller's responsibility via ``db.connect()``.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID

from psycopg import Connection
from psycopg.errors import Error as PsycopgError
from psycopg.errors import UniqueViolation
from psycopg.types.json import Jsonb

from contracts.gate import HumanApproval, QualityGateDecision
from human_approval.errors import (
    HumanApprovalConflictError,
    HumanApprovalPersistenceError,
)
from human_approval.models import ApprovalRequest, ApprovalRequestStatus
from quality_gate.repository import get_by_pipeline_run_id as get_gate_row


_REQUEST_SELECT = """
    SELECT r.id, r.pipeline_run_id, r.quality_gate_decision_id,
           r.status, r.run_id, r.model_uri, r.processed_dataset_id,
           r.created_at, r.updated_at,
           a.approval_json
    FROM human_approval_requests r
    LEFT JOIN human_approvals a
      ON a.request_id = r.id
"""


def get_request_by_pipeline_run_id(
    conn: Connection,
    pipeline_run_id: str,
) -> ApprovalRequest | None:
    """Return the approval request (with decision if present), or ``None``."""
    try:
        row = conn.execute(
            _REQUEST_SELECT + " WHERE r.pipeline_run_id = %s",
            (pipeline_run_id,),
        ).fetchone()
    except PsycopgError as exc:
        raise HumanApprovalPersistenceError(
            "Lecture de human_approval_requests impossible."
        ) from exc
    if row is None:
        return None
    return _row_to_request(row)


def list_requests_by_status(
    conn: Connection,
    *,
    status: ApprovalRequestStatus | None = None,
    limit: int = 50,
    offset: int = 0,
) -> list[ApprovalRequest]:
    """List approval requests, optionally filtered by status.

    Ordered by ``created_at`` descending (newest first).
    """
    if limit < 1 or limit > 200:
        raise HumanApprovalPersistenceError(
            "limit must be between 1 and 200."
        )
    if offset < 0:
        raise HumanApprovalPersistenceError("offset must be >= 0.")
    if status is not None and status not in {"PENDING", "APPROVED", "REJECTED"}:
        raise HumanApprovalPersistenceError(
            f"Unsupported approval status: {status!r}."
        )

    try:
        if status is None:
            rows = conn.execute(
                _REQUEST_SELECT
                + " ORDER BY r.created_at DESC LIMIT %s OFFSET %s",
                (limit, offset),
            ).fetchall()
        else:
            rows = conn.execute(
                _REQUEST_SELECT
                + " WHERE r.status = %s"
                + " ORDER BY r.created_at DESC LIMIT %s OFFSET %s",
                (status, limit, offset),
            ).fetchall()
    except PsycopgError as exc:
        raise HumanApprovalPersistenceError(
            "Liste de human_approval_requests impossible."
        ) from exc
    return [_row_to_request(row) for row in rows]


def create_request_from_gate(
    conn: Connection,
    gate: QualityGateDecision,
) -> ApprovalRequest:
    """Create a PENDING approval request for an eligible gate decision.

    Requires a persisted ``quality_gate_decisions`` row for the same
    ``pipeline_run_id``. Idempotent when an identical PENDING request
    already exists; conflicts on status/identity mismatches.
    """
    gate_row = get_gate_row(conn, gate.pipeline_run_id)
    if gate_row is None:
        raise HumanApprovalPersistenceError(
            "Quality Gate decision must be persisted before creating "
            "a human approval request."
        )
    if not gate_row.release_eligible:
        raise HumanApprovalConflictError(
            "Cannot create approval request: release_eligible=false."
        )
    if (
        gate_row.run_id != gate.run_id
        or gate_row.model_uri != gate.model_uri
        or str(gate_row.processed_dataset_id) != gate.processed_dataset_id
    ):
        raise HumanApprovalConflictError(
            "Incoming QualityGateDecision does not match the persisted gate."
        )

    existing = get_request_by_pipeline_run_id(conn, gate.pipeline_run_id)
    if existing is not None:
        if (
            existing.status != "PENDING"
            or existing.run_id != gate.run_id
            or existing.model_uri != gate.model_uri
            or existing.processed_dataset_id != gate.processed_dataset_id
        ):
            raise HumanApprovalConflictError(
                "An approval request already exists for "
                f"pipeline_run_id={gate.pipeline_run_id!r} "
                f"(status={existing.status})."
            )
        return existing

    try:
        row = conn.execute(
            """
            INSERT INTO human_approval_requests (
                pipeline_run_id, quality_gate_decision_id, status,
                run_id, model_uri, processed_dataset_id
            )
            VALUES (%s, %s, 'PENDING', %s, %s, %s)
            RETURNING id, pipeline_run_id, quality_gate_decision_id,
                      status, run_id, model_uri, processed_dataset_id,
                      created_at, updated_at
            """,
            (
                gate.pipeline_run_id,
                gate_row.id,
                gate.run_id,
                gate.model_uri,
                gate.processed_dataset_id,
            ),
        ).fetchone()
    except UniqueViolation as exc:
        raise HumanApprovalConflictError(
            f"Approval request already exists for "
            f"pipeline_run_id={gate.pipeline_run_id!r}."
        ) from exc
    except PsycopgError as exc:
        raise HumanApprovalPersistenceError(
            "Insertion dans human_approval_requests impossible."
        ) from exc
    if row is None:
        raise HumanApprovalPersistenceError(
            "Insertion human_approval_requests n'a renvoyé aucune ligne."
        )
    return ApprovalRequest(
        id=row[0],
        pipeline_run_id=row[1],
        quality_gate_decision_id=row[2],
        status=row[3],
        run_id=row[4],
        model_uri=row[5],
        processed_dataset_id=str(row[6]),
        created_at=row[7],
        updated_at=row[8],
        decision=None,
    )


def record_decision(
    conn: Connection,
    *,
    pipeline_run_id: str,
    approval: HumanApproval,
) -> ApprovalRequest:
    """Record APPROVED or REJECTED for a PENDING request (once only)."""
    request = get_request_by_pipeline_run_id(conn, pipeline_run_id)
    if request is None:
        raise HumanApprovalPersistenceError(
            f"No approval request for pipeline_run_id={pipeline_run_id!r}."
        )
    if request.status != "PENDING":
        raise HumanApprovalConflictError(
            f"Approval request already decided "
            f"(status={request.status}) for "
            f"pipeline_run_id={pipeline_run_id!r}."
        )
    if approval.pipeline_run_id != pipeline_run_id:
        raise HumanApprovalConflictError(
            "HumanApproval.pipeline_run_id mismatch."
        )
    if approval.approved_at is None:
        raise HumanApprovalPersistenceError(
            "decided_at/approved_at is required to persist a decision."
        )

    new_status: ApprovalRequestStatus = (
        "APPROVED" if approval.approved else "REJECTED"
    )
    payload = approval.model_dump(mode="json")

    try:
        conn.execute(
            """
            INSERT INTO human_approvals (
                pipeline_run_id, request_id, approved, approver,
                comment, decided_at, approval_json
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            """,
            (
                pipeline_run_id,
                request.id,
                approval.approved,
                approval.approver,
                approval.comment,
                approval.approved_at,
                Jsonb(payload),
            ),
        )
        conn.execute(
            """
            UPDATE human_approval_requests
            SET status = %s, updated_at = now()
            WHERE id = %s AND status = 'PENDING'
            """,
            (new_status, request.id),
        )
    except UniqueViolation as exc:
        raise HumanApprovalConflictError(
            f"A human approval decision already exists for "
            f"pipeline_run_id={pipeline_run_id!r}."
        ) from exc
    except PsycopgError as exc:
        raise HumanApprovalPersistenceError(
            "Enregistrement de human_approvals impossible."
        ) from exc

    updated = get_request_by_pipeline_run_id(conn, pipeline_run_id)
    if updated is None or updated.status == "PENDING":
        raise HumanApprovalPersistenceError(
            "Approval decision was not persisted correctly."
        )
    return updated


def _row_to_request(row: Any) -> ApprovalRequest:
    decision_json = row[9] if len(row) > 9 else None
    decision = (
        HumanApproval.model_validate(decision_json)
        if decision_json is not None
        else None
    )
    return ApprovalRequest(
        id=row[0],
        pipeline_run_id=row[1],
        quality_gate_decision_id=row[2],
        status=row[3],
        run_id=row[4],
        model_uri=row[5],
        processed_dataset_id=str(row[6]),
        created_at=row[7],
        updated_at=row[8],
        decision=decision,
    )
