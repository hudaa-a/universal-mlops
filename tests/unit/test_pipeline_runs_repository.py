"""Unit tests for pipeline_runs.repository with a mocked connection."""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from psycopg.errors import Error as PsycopgError
from psycopg.errors import UniqueViolation

from orchestration.state import NodeExecutionMeta, PipelineResult
from pipeline_runs.errors import (
    PipelineRunConflictError,
    PipelineRunPersistenceError,
)
from pipeline_runs.repository import (
    finalize_run,
    get_by_pipeline_run_id,
    insert_running,
    list_recent,
)

PIPELINE = str(uuid4())
STARTED = datetime(2024, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
FINISHED = datetime(2024, 1, 2, 3, 5, 0, tzinfo=timezone.utc)
ROW_ID = uuid4()
CREATED = STARTED
UPDATED = FINISHED


def _result(**overrides: object) -> PipelineResult:
    base = {
        "pipeline_run_id": PIPELINE,
        "status": "SUCCEEDED",
        "stopped_at": None,
        "data_result": None,
        "training_result": None,
        "qa_report": None,
        "quality_gate": None,
        "node_meta": [
            NodeExecutionMeta(
                node="data",
                request_id="req-1",
                started_at=STARTED,
                finished_at=FINISHED,
                status="SUCCEEDED",
            )
        ],
        "started_at": STARTED,
        "finished_at": FINISHED,
    }
    base.update(overrides)
    return PipelineResult(**base)  # type: ignore[arg-type]


def _row(
    *,
    status: str = "RUNNING",
    stopped_at: str | None = None,
    finished_at: datetime | None = None,
    result_json: dict | None = None,
):
    return (
        ROW_ID,
        PIPELINE,
        status,
        stopped_at,
        STARTED,
        finished_at,
        result_json,
        CREATED,
        UPDATED,
    )


def test_insert_running_success():
    conn = MagicMock()
    conn.execute.return_value.fetchone.return_value = _row()

    stored = insert_running(conn, PIPELINE, started_at=STARTED)

    assert stored.pipeline_run_id == PIPELINE
    assert stored.status == "RUNNING"
    assert stored.result is None
    assert stored.finished_at is None
    conn.execute.assert_called_once()


def test_insert_running_conflict():
    conn = MagicMock()
    conn.execute.side_effect = UniqueViolation("dup")

    with pytest.raises(PipelineRunConflictError):
        insert_running(conn, PIPELINE, started_at=STARTED)


def test_finalize_run_persists_result_json():
    conn = MagicMock()
    result = _result()
    conn.execute.return_value.fetchone.return_value = _row(
        status="SUCCEEDED",
        finished_at=FINISHED,
        result_json=result.model_dump(mode="json"),
    )

    stored = finalize_run(conn, result)

    assert stored.status == "SUCCEEDED"
    assert stored.result is not None
    assert stored.result.pipeline_run_id == PIPELINE
    assert stored.result.node_meta[0].node == "data"
    assert len(conn.execute.call_args.args) >= 1


def test_get_by_pipeline_run_id_none():
    conn = MagicMock()
    conn.execute.return_value.fetchone.return_value = None
    assert get_by_pipeline_run_id(conn, PIPELINE) is None


def test_list_recent_maps_rows():
    conn = MagicMock()
    result = _result(status="FAILED", stopped_at="training")
    conn.execute.return_value.fetchall.return_value = [
        _row(
            status="FAILED",
            stopped_at="training",
            finished_at=FINISHED,
            result_json=result.model_dump(mode="json"),
        )
    ]

    rows = list_recent(conn, limit=10, offset=0)
    assert len(rows) == 1
    assert rows[0].status == "FAILED"
    assert rows[0].stopped_at == "training"


def test_insert_running_psycopg_error():
    conn = MagicMock()
    conn.execute.side_effect = PsycopgError("db down")
    with pytest.raises(PipelineRunPersistenceError):
        insert_running(conn, PIPELINE, started_at=STARTED)
