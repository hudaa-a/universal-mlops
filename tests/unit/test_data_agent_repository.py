"""Unit tests for data_agent.repository with a mocked connection."""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from psycopg.errors import Error as PsycopgError

from contracts.common import AgentError, ColumnSchema, DatasetSchema
from contracts.data import (
    DataAgentRequest,
    DataAgentResult,
    DatasetLineage,
    QualityReport,
)
from data_agent.errors import (
    DataAgentPersistenceError,
    DataAgentRequestConflictError,
)
from data_agent.repository import (
    claim_or_get_completed,
    complete_request,
    compute_request_payload_hash,
    get_request_by_id,
    insert_lineage,
    insert_quality_report,
    persist_failure,
    persist_success,
)

SOURCE_ID = uuid4()
PROCESSED_ID = uuid4()
REQUEST_ID = str(uuid4())
PIPELINE = str(uuid4())
HASH_A = "a" * 64
HASH_B = "b" * 64
TRANSFORM = "c" * 64


def _request(**overrides) -> DataAgentRequest:
    values = {
        "pipeline_run_id": PIPELINE,
        "request_id": REQUEST_ID,
        "source_dataset_id": str(SOURCE_ID),
    }
    values.update(overrides)
    return DataAgentRequest(**values)


def _succeeded_result() -> DataAgentResult:
    return DataAgentResult(
        status="SUCCEEDED",
        pipeline_run_id=PIPELINE,
        request_id=REQUEST_ID,
        source_dataset_id=str(SOURCE_ID),
        processed_dataset_id=str(PROCESSED_ID),
        checksum_sha256=HASH_A,
        format="csv",
        size_bytes=10,
        dataset_schema=DatasetSchema(
            columns=[ColumnSchema(name="x", dtype="int", nullable=False)],
            row_count=1,
        ),
        quality_report=QualityReport(passed=True),
        lineage=DatasetLineage(
            source_dataset_id=str(SOURCE_ID),
            processed_dataset_id=str(PROCESSED_ID),
            source_checksum_sha256=HASH_B,
            processed_checksum_sha256=HASH_A,
            transform_hash=TRANSFORM,
        ),
        transform_hash=TRANSFORM,
    )


def test_compute_request_payload_hash_stable():
    req = _request()
    assert compute_request_payload_hash(req) == compute_request_payload_hash(req)
    other = _request(name="other")
    assert compute_request_payload_hash(req) != compute_request_payload_hash(other)


def test_claim_inserts_when_absent():
    conn = MagicMock()
    insert_cursor = MagicMock()
    select_cursor = MagicMock()
    select_cursor.fetchone.return_value = (
        REQUEST_ID,
        PIPELINE,
        SOURCE_ID,
        compute_request_payload_hash(_request()),
        "processing",
        None,
        datetime.now(timezone.utc),
        datetime.now(timezone.utc),
    )
    conn.execute.side_effect = [insert_cursor, select_cursor]
    result = claim_or_get_completed(conn, _request())
    assert result is None


def test_claim_returns_completed_result():
    stored = _succeeded_result().model_dump(mode="json")
    digest = compute_request_payload_hash(_request())
    conn = MagicMock()
    select_cursor = MagicMock()
    select_cursor.fetchone.return_value = (
        REQUEST_ID,
        PIPELINE,
        SOURCE_ID,
        digest,
        "completed",
        stored,
        datetime.now(timezone.utc),
        datetime.now(timezone.utc),
    )
    conn.execute.side_effect = [MagicMock(), select_cursor]
    result = claim_or_get_completed(conn, _request())
    assert result is not None
    assert result.status == "SUCCEEDED"


def test_claim_rejects_payload_mismatch():
    conn = MagicMock()
    select_cursor = MagicMock()
    select_cursor.fetchone.return_value = (
        REQUEST_ID,
        PIPELINE,
        SOURCE_ID,
        "f" * 64,
        "completed",
        _succeeded_result().model_dump(mode="json"),
        datetime.now(timezone.utc),
        datetime.now(timezone.utc),
    )
    conn.execute.side_effect = [MagicMock(), select_cursor]
    with pytest.raises(DataAgentRequestConflictError):
        claim_or_get_completed(conn, _request())


def test_complete_request_requires_processing_row():
    conn = MagicMock()
    cursor = MagicMock()
    cursor.rowcount = 0
    conn.execute.return_value = cursor
    with pytest.raises(DataAgentPersistenceError):
        complete_request(
            conn,
            request_id=REQUEST_ID,
            result=DataAgentResult(
                status="FAILED",
                pipeline_run_id=PIPELINE,
                request_id=REQUEST_ID,
                source_dataset_id=str(SOURCE_ID),
                quality_report=QualityReport(passed=False),
                error=AgentError(code="X", message="y"),
            ),
        )


def test_insert_lineage_and_quality_and_persist_success():
    conn = MagicMock()
    cursor = MagicMock()
    cursor.rowcount = 1
    conn.execute.return_value = cursor
    result = _succeeded_result()
    persist_success(
        conn,
        request_id=REQUEST_ID,
        result=result,
        lineage=result.lineage,
        quality_report=result.quality_report,
    )
    assert conn.execute.call_count == 3


def test_persist_failure_writes_report_and_result():
    conn = MagicMock()
    cursor = MagicMock()
    cursor.rowcount = 1
    conn.execute.return_value = cursor
    result = DataAgentResult(
        status="FAILED",
        pipeline_run_id=PIPELINE,
        request_id=REQUEST_ID,
        source_dataset_id=str(SOURCE_ID),
        quality_report=QualityReport(passed=False),
        error=AgentError(code="QUALITY_GATES_FAILED", message="no"),
    )
    persist_failure(
        conn,
        request_id=REQUEST_ID,
        result=result,
        quality_report=result.quality_report,
    )
    assert conn.execute.call_count == 2


def test_get_request_by_id_none():
    conn = MagicMock()
    cursor = MagicMock()
    cursor.fetchone.return_value = None
    conn.execute.return_value = cursor
    assert get_request_by_id(conn, REQUEST_ID) is None


def test_repository_wraps_psycopg_errors():
    conn = MagicMock()
    conn.execute.side_effect = PsycopgError("boom")
    with pytest.raises(DataAgentPersistenceError):
        get_request_by_id(conn, REQUEST_ID)
    with pytest.raises(DataAgentPersistenceError):
        insert_lineage(
            conn,
            request_id=REQUEST_ID,
            lineage=DatasetLineage(
                source_dataset_id=str(SOURCE_ID),
                processed_dataset_id=str(PROCESSED_ID),
                source_checksum_sha256=HASH_B,
                processed_checksum_sha256=HASH_A,
                transform_hash=TRANSFORM,
            ),
        )
    with pytest.raises(DataAgentPersistenceError):
        insert_quality_report(
            conn,
            request_id=REQUEST_ID,
            source_dataset_id=SOURCE_ID,
            processed_dataset_id=None,
            report=QualityReport(passed=False),
        )
