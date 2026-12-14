"""PostgreSQL persistence for Quality Gate decisions.

Connections are opened by the caller via ``db.connect()``. Commit and
rollback remain the caller's responsibility (same convention as
``datasets.repository`` / ``data_agent.repository``).

Apply ``sql/003_quality_gate_approval.sql`` before using these helpers.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any
from uuid import UUID

from psycopg import Connection
from psycopg.errors import Error as PsycopgError
from psycopg.errors import UniqueViolation
from psycopg.types.json import Jsonb

from contracts.gate import QualityGateDecision
from quality_gate.errors import (
    QualityGateConflictError,
    QualityGatePersistenceError,
)


@dataclass(frozen=True)
class StoredGateDecision:
    """One row from ``quality_gate_decisions``."""

    id: UUID
    pipeline_run_id: str
    policy_id: str
    qa_decision: str
    release_eligible: bool
    run_id: str
    model_uri: str
    processed_dataset_id: UUID
    reasons: list[str]
    decision: QualityGateDecision
    decided_at: datetime
    created_at: datetime


def get_by_pipeline_run_id(
    conn: Connection,
    pipeline_run_id: str,
) -> StoredGateDecision | None:
    """Return the stored gate decision, or ``None``."""
    try:
        row = conn.execute(
            """
            SELECT id, pipeline_run_id, policy_id, qa_decision,
                   release_eligible, run_id, model_uri, processed_dataset_id,
                   reasons, decision_json, decided_at, created_at
            FROM quality_gate_decisions
            WHERE pipeline_run_id = %s
            """,
            (pipeline_run_id,),
        ).fetchone()
    except PsycopgError as exc:
        raise QualityGatePersistenceError(
            "Lecture de quality_gate_decisions impossible."
        ) from exc
    if row is None:
        return None
    return _row_to_stored(row)


def insert_decision(
    conn: Connection,
    decision: QualityGateDecision,
) -> StoredGateDecision:
    """Insert a gate decision. Raises conflict on duplicate pipeline_run_id."""
    if decision.decided_at is None:
        raise QualityGatePersistenceError(
            "QualityGateDecision.decided_at is required for persistence."
        )
    payload = decision.model_dump(mode="json")
    try:
        row = conn.execute(
            """
            INSERT INTO quality_gate_decisions (
                pipeline_run_id, policy_id, qa_decision, release_eligible,
                run_id, model_uri, processed_dataset_id, reasons,
                decision_json, decided_at
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING id, pipeline_run_id, policy_id, qa_decision,
                      release_eligible, run_id, model_uri, processed_dataset_id,
                      reasons, decision_json, decided_at, created_at
            """,
            (
                decision.pipeline_run_id,
                decision.policy_id,
                decision.qa_decision,
                decision.release_eligible,
                decision.run_id,
                decision.model_uri,
                decision.processed_dataset_id,
                Jsonb(list(decision.reasons)),
                Jsonb(payload),
                decision.decided_at,
            ),
        ).fetchone()
    except UniqueViolation as exc:
        raise QualityGateConflictError(
            f"A Quality Gate decision already exists for "
            f"pipeline_run_id={decision.pipeline_run_id!r}."
        ) from exc
    except PsycopgError as exc:
        raise QualityGatePersistenceError(
            "Insertion dans quality_gate_decisions impossible."
        ) from exc
    if row is None:
        raise QualityGatePersistenceError(
            "Insertion quality_gate_decisions n'a renvoyé aucune ligne."
        )
    return _row_to_stored(row)


def save_or_get_compatible(
    conn: Connection,
    decision: QualityGateDecision,
) -> StoredGateDecision:
    """Persist ``decision``, or return the existing compatible row.

    Raises ``QualityGateConflictError`` when an existing row contradicts
    eligibility, QA decision, candidate identity, or policy_id.
    """
    existing = get_by_pipeline_run_id(conn, decision.pipeline_run_id)
    if existing is None:
        return insert_decision(conn, decision)
    _assert_compatible(existing.decision, decision)
    return existing


def _assert_compatible(
    stored: QualityGateDecision,
    incoming: QualityGateDecision,
) -> None:
    if (
        stored.qa_decision != incoming.qa_decision
        or stored.release_eligible != incoming.release_eligible
        or stored.policy_id != incoming.policy_id
        or stored.run_id != incoming.run_id
        or stored.model_uri != incoming.model_uri
        or stored.processed_dataset_id != incoming.processed_dataset_id
    ):
        raise QualityGateConflictError(
            "Existing Quality Gate decision contradicts the incoming decision "
            f"for pipeline_run_id={incoming.pipeline_run_id!r}."
        )


def _row_to_stored(row: Any) -> StoredGateDecision:
    reasons = row[8]
    if isinstance(reasons, list):
        reason_list = [str(item) for item in reasons]
    else:
        reason_list = []
    decision_json = row[9]
    decision = QualityGateDecision.model_validate(decision_json)
    return StoredGateDecision(
        id=row[0],
        pipeline_run_id=row[1],
        policy_id=row[2],
        qa_decision=row[3],
        release_eligible=bool(row[4]),
        run_id=row[5],
        model_uri=row[6],
        processed_dataset_id=row[7],
        reasons=reason_list,
        decision=decision,
        decided_at=row[10],
        created_at=row[11],
    )
