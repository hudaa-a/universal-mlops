"""PostgreSQL persistence for pipeline execution tracking.

Connections are opened by the caller via ``db.connect()``. Commit and
rollback remain the caller's responsibility (same convention as
``datasets.repository`` / ``quality_gate.repository``).

Apply ``sql/004_pipeline_runs.sql`` before using these helpers.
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

from orchestration.state import PipelineResult
from pipeline_runs.errors import (
    PipelineRunConflictError,
    PipelineRunPersistenceError,
)


@dataclass(frozen=True)
class StoredPipelineRun:
    """One row from ``pipeline_runs``."""

    id: UUID
    pipeline_run_id: str
    status: str
    stopped_at: str | None
    started_at: datetime
    finished_at: datetime | None
    result: PipelineResult | None
    created_at: datetime
    updated_at: datetime


def insert_running(
    conn: Connection,
    pipeline_run_id: str,
    *,
    started_at: datetime,
) -> StoredPipelineRun:
    """Insert a RUNNING row. Raises conflict on duplicate pipeline_run_id."""
    try:
        row = conn.execute(
            """
            INSERT INTO pipeline_runs (
                pipeline_run_id, status, stopped_at,
                started_at, finished_at, result_json
            )
            VALUES (%s, 'RUNNING', NULL, %s, NULL, NULL)
            RETURNING id, pipeline_run_id, status, stopped_at,
                      started_at, finished_at, result_json,
                      created_at, updated_at
            """,
            (pipeline_run_id, started_at),
        ).fetchone()
    except UniqueViolation as exc:
        raise PipelineRunConflictError(
            f"A pipeline run already exists for "
            f"pipeline_run_id={pipeline_run_id!r}."
        ) from exc
    except PsycopgError as exc:
        raise PipelineRunPersistenceError(
            "Insertion dans pipeline_runs impossible."
        ) from exc
    if row is None:
        raise PipelineRunPersistenceError(
            "Insertion pipeline_runs n'a renvoyé aucune ligne."
        )
    return _row_to_stored(row)


def finalize_run(
    conn: Connection,
    result: PipelineResult,
) -> StoredPipelineRun:
    """Persist the final ``PipelineResult`` for an existing RUNNING row."""
    payload = result.model_dump(mode="json")
    try:
        row = conn.execute(
            """
            UPDATE pipeline_runs
            SET status = %s,
                stopped_at = %s,
                started_at = %s,
                finished_at = %s,
                result_json = %s,
                updated_at = now()
            WHERE pipeline_run_id = %s
            RETURNING id, pipeline_run_id, status, stopped_at,
                      started_at, finished_at, result_json,
                      created_at, updated_at
            """,
            (
                result.status,
                result.stopped_at,
                result.started_at,
                result.finished_at,
                Jsonb(payload),
                result.pipeline_run_id,
            ),
        ).fetchone()
    except PsycopgError as exc:
        raise PipelineRunPersistenceError(
            "Mise à jour de pipeline_runs impossible."
        ) from exc
    if row is None:
        raise PipelineRunPersistenceError(
            f"Aucune ligne pipeline_runs pour "
            f"pipeline_run_id={result.pipeline_run_id!r}."
        )
    return _row_to_stored(row)


def get_by_pipeline_run_id(
    conn: Connection,
    pipeline_run_id: str,
) -> StoredPipelineRun | None:
    """Return the stored pipeline run, or ``None``."""
    try:
        row = conn.execute(
            """
            SELECT id, pipeline_run_id, status, stopped_at,
                   started_at, finished_at, result_json,
                   created_at, updated_at
            FROM pipeline_runs
            WHERE pipeline_run_id = %s
            """,
            (pipeline_run_id,),
        ).fetchone()
    except PsycopgError as exc:
        raise PipelineRunPersistenceError(
            "Lecture de pipeline_runs impossible."
        ) from exc
    if row is None:
        return None
    return _row_to_stored(row)


def list_recent(
    conn: Connection,
    *,
    limit: int = 50,
    offset: int = 0,
) -> list[StoredPipelineRun]:
    """Return recent pipeline runs ordered by ``created_at`` descending."""
    try:
        rows = conn.execute(
            """
            SELECT id, pipeline_run_id, status, stopped_at,
                   started_at, finished_at, result_json,
                   created_at, updated_at
            FROM pipeline_runs
            ORDER BY created_at DESC
            LIMIT %s OFFSET %s
            """,
            (limit, offset),
        ).fetchall()
    except PsycopgError as exc:
        raise PipelineRunPersistenceError(
            "Liste de pipeline_runs impossible."
        ) from exc
    return [_row_to_stored(row) for row in rows]


def _row_to_stored(row: Any) -> StoredPipelineRun:
    result_json = row[6]
    result: PipelineResult | None = None
    if result_json is not None:
        result = PipelineResult.model_validate(result_json)
    return StoredPipelineRun(
        id=row[0],
        pipeline_run_id=row[1],
        status=row[2],
        stopped_at=row[3],
        started_at=row[4],
        finished_at=row[5],
        result=result,
        created_at=row[7],
        updated_at=row[8],
    )
