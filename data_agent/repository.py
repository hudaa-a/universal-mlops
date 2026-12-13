"""PostgreSQL persistence for Data Agent requests, lineage and quality.

Connections are opened by the caller via ``db.connect()``. Commit and
rollback remain the caller's responsibility (same convention as
``datasets.repository``).

Apply ``sql/002_data_agent.sql`` manually before using these helpers
(see that file's header for Compose ``psql`` commands).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime
from typing import Any
from uuid import UUID

from psycopg import Connection
from psycopg.errors import Error as PsycopgError
from psycopg.errors import UniqueViolation
from psycopg.types.json import Jsonb

from contracts.data import DataAgentRequest, DataAgentResult, DatasetLineage, QualityReport
from data_agent.errors import (
    DataAgentIncompleteRequestError,
    DataAgentPersistenceError,
    DataAgentRequestConflictError,
)


def compute_request_payload_hash(request: DataAgentRequest) -> str:
    """Stable SHA-256 of the request body for idempotency comparisons."""
    payload = request.model_dump(mode="json")
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class StoredRequest:
    """One row from ``data_agent_requests``."""

    request_id: str
    pipeline_run_id: str
    source_dataset_id: UUID
    request_payload_hash: str
    status: str
    result_json: dict[str, Any] | None
    created_at: datetime
    updated_at: datetime


def get_request_by_id(conn: Connection, request_id: str) -> StoredRequest | None:
    """Return a stored request row, or ``None``."""
    try:
        row = conn.execute(
            """
            SELECT request_id, pipeline_run_id, source_dataset_id,
                   request_payload_hash, status, result_json,
                   created_at, updated_at
            FROM data_agent_requests
            WHERE request_id = %s
            """,
            (request_id,),
        ).fetchone()
    except PsycopgError as exc:
        raise DataAgentPersistenceError(
            "Lecture de data_agent_requests impossible."
        ) from exc
    if row is None:
        return None
    return _row_to_stored_request(row)


def claim_or_get_completed(
    conn: Connection,
    request: DataAgentRequest,
    *,
    payload_hash: str | None = None,
) -> DataAgentResult | None:
    """Claim ``request_id`` for processing, or return a completed result.

    Uses ``INSERT … ON CONFLICT`` then ``SELECT … FOR UPDATE`` so concurrent
    callers serialize on the same ``request_id``.

    Returns
    -------
    DataAgentResult
        When a completed result already exists for the same payload.
    None
        When this caller successfully claimed (or reclaimed) processing.

    Raises
    ------
    DataAgentRequestConflictError
        Same ``request_id`` with a different payload hash.
    DataAgentIncompleteRequestError
        Row is ``processing`` but another transaction still holds the lock
        without completing (should be rare after FOR UPDATE returns).
    """
    digest = payload_hash or compute_request_payload_hash(request)
    source_id = UUID(str(request.source_dataset_id))

    try:
        conn.execute(
            """
            INSERT INTO data_agent_requests (
                request_id, pipeline_run_id, source_dataset_id,
                request_payload_hash, status, result_json
            )
            VALUES (%s, %s, %s, %s, 'processing', NULL)
            ON CONFLICT (request_id) DO NOTHING
            """,
            (
                request.request_id,
                request.pipeline_run_id,
                source_id,
                digest,
            ),
        )
        row = conn.execute(
            """
            SELECT request_id, pipeline_run_id, source_dataset_id,
                   request_payload_hash, status, result_json,
                   created_at, updated_at
            FROM data_agent_requests
            WHERE request_id = %s
            FOR UPDATE
            """,
            (request.request_id,),
        ).fetchone()
    except PsycopgError as exc:
        raise DataAgentPersistenceError(
            "Réservation de request_id impossible."
        ) from exc

    if row is None:
        raise DataAgentPersistenceError(
            "Ligne data_agent_requests introuvable après INSERT."
        )

    stored = _row_to_stored_request(row)
    if stored.request_payload_hash != digest:
        raise DataAgentRequestConflictError(
            f"request_id {request.request_id!r} already exists with a "
            "different request payload."
        )

    if stored.status == "completed":
        if not stored.result_json:
            raise DataAgentIncompleteRequestError(
                f"request_id {request.request_id!r} is marked completed "
                "without a stored result."
            )
        try:
            return DataAgentResult.model_validate(stored.result_json)
        except Exception as exc:
            raise DataAgentPersistenceError(
                "Stored DataAgentResult is invalid."
            ) from exc

    # status == processing: this transaction holds the row lock — proceed.
    if stored.request_payload_hash != digest:
        raise DataAgentRequestConflictError(
            f"request_id {request.request_id!r} payload mismatch."
        )
    return None


def complete_request(
    conn: Connection,
    *,
    request_id: str,
    result: DataAgentResult,
) -> None:
    """Mark a request completed and store the full result JSON."""
    payload = result.model_dump(mode="json")
    try:
        cursor = conn.execute(
            """
            UPDATE data_agent_requests
            SET status = 'completed',
                result_json = %s,
                updated_at = now()
            WHERE request_id = %s
              AND status = 'processing'
            """,
            (Jsonb(payload), request_id),
        )
        if cursor.rowcount != 1:
            raise DataAgentPersistenceError(
                f"Impossible de finaliser request_id={request_id!r} "
                "(absent ou déjà completed)."
            )
    except DataAgentPersistenceError:
        raise
    except PsycopgError as exc:
        raise DataAgentPersistenceError(
            "Écriture du résultat Data Agent impossible."
        ) from exc


def insert_lineage(
    conn: Connection,
    *,
    request_id: str,
    lineage: DatasetLineage,
) -> None:
    """Persist source → processed lineage for a successful run."""
    try:
        conn.execute(
            """
            INSERT INTO data_agent_lineage (
                request_id, source_dataset_id, processed_dataset_id,
                source_checksum_sha256, processed_checksum_sha256,
                transform_hash
            )
            VALUES (%s, %s, %s, %s, %s, %s)
            """,
            (
                request_id,
                UUID(str(lineage.source_dataset_id)),
                UUID(str(lineage.processed_dataset_id)),
                lineage.source_checksum_sha256,
                lineage.processed_checksum_sha256,
                lineage.transform_hash,
            ),
        )
    except UniqueViolation as exc:
        raise DataAgentPersistenceError(
            f"Lineage already exists for request_id={request_id!r}."
        ) from exc
    except PsycopgError as exc:
        raise DataAgentPersistenceError(
            "Insertion de data_agent_lineage impossible."
        ) from exc


def insert_quality_report(
    conn: Connection,
    *,
    request_id: str,
    source_dataset_id: str | UUID,
    processed_dataset_id: str | UUID | None,
    report: QualityReport,
) -> None:
    """Persist a quality report (success or gate failure)."""
    processed = (
        UUID(str(processed_dataset_id))
        if processed_dataset_id is not None
        else None
    )
    try:
        conn.execute(
            """
            INSERT INTO data_agent_quality_reports (
                request_id, source_dataset_id, processed_dataset_id,
                passed, report_json
            )
            VALUES (%s, %s, %s, %s, %s)
            """,
            (
                request_id,
                UUID(str(source_dataset_id)),
                processed,
                report.passed,
                Jsonb(report.model_dump(mode="json")),
            ),
        )
    except PsycopgError as exc:
        raise DataAgentPersistenceError(
            "Insertion de data_agent_quality_reports impossible."
        ) from exc


def persist_success(
    conn: Connection,
    *,
    request_id: str,
    result: DataAgentResult,
    lineage: DatasetLineage,
    quality_report: QualityReport,
) -> None:
    """Atomically store lineage, quality report and completed result."""
    if result.processed_dataset_id is None:
        raise DataAgentPersistenceError(
            "SUCCEEDED result requires processed_dataset_id for persistence."
        )
    insert_lineage(conn, request_id=request_id, lineage=lineage)
    insert_quality_report(
        conn,
        request_id=request_id,
        source_dataset_id=result.source_dataset_id,
        processed_dataset_id=result.processed_dataset_id,
        report=quality_report,
    )
    complete_request(conn, request_id=request_id, result=result)


def persist_failure(
    conn: Connection,
    *,
    request_id: str,
    result: DataAgentResult,
    quality_report: QualityReport,
) -> None:
    """Store quality report and completed FAILED/ERROR result (no lineage)."""
    insert_quality_report(
        conn,
        request_id=request_id,
        source_dataset_id=result.source_dataset_id,
        processed_dataset_id=None,
        report=quality_report,
    )
    complete_request(conn, request_id=request_id, result=result)


def _row_to_stored_request(row: tuple[Any, ...]) -> StoredRequest:
    result_json = row[5]
    if result_json is not None and not isinstance(result_json, dict):
        result_json = dict(result_json)
    return StoredRequest(
        request_id=str(row[0]),
        pipeline_run_id=str(row[1]),
        source_dataset_id=row[2] if isinstance(row[2], UUID) else UUID(str(row[2])),
        request_payload_hash=str(row[3]),
        status=str(row[4]),
        result_json=result_json,
        created_at=row[6],
        updated_at=row[7],
    )
