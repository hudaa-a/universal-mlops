"""Integration tests for pipeline_runs persistence (sql/004).

Requires Compose PostgreSQL and:

  sql/004_pipeline_runs.sql
"""

from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4

import pytest

from contracts.data import DataAgentRequest
from db.connection import DatabaseConnectionError, connect
from orchestration.state import NodeExecutionMeta, PipelineResult, PipelineRunConfig, TrainingSpec
from pipeline_runs import (
    PipelineRunConflictError,
    PipelineRunNotFoundError,
    execute_pipeline_run,
    get_pipeline_run,
    list_pipeline_runs,
)
from pipeline_runs.repository import finalize_run, get_by_pipeline_run_id, insert_running

pytestmark = pytest.mark.integration


def _fail_if_unavailable(exc: BaseException) -> None:
    pytest.fail(
        "PostgreSQL indisponible ou schéma pipeline_runs absent. "
        "docker compose up -d puis appliquer sql/004_pipeline_runs.sql. "
        "Aucun volume n'a été supprimé. "
        f"Message : {exc}"
    )


@pytest.fixture
def ensure_pipeline_runs_schema(integration_settings):
    """Require pipeline_runs table (does not migrate)."""
    try:
        with connect(integration_settings) as conn:
            row = conn.execute(
                """
                SELECT 1
                FROM information_schema.tables
                WHERE table_schema = 'public'
                  AND table_name = 'pipeline_runs'
                """
            ).fetchone()
    except DatabaseConnectionError as exc:
        _fail_if_unavailable(exc)

    if row is None:
        pytest.fail(
            "Table pipeline_runs absente. Appliquer "
            "sql/004_pipeline_runs.sql : "
            "Get-Content .\\sql\\004_pipeline_runs.sql -Raw | "
            "docker compose exec -T postgres psql -U mlops_admin -d mlops. "
            "Vérification : docker compose exec -T postgres "
            'psql -U mlops_admin -d mlops -c "\\d pipeline_runs".'
        )


def _cleanup(conn, pipeline_run_id: str) -> None:
    conn.execute(
        "DELETE FROM pipeline_runs WHERE pipeline_run_id = %s",
        (pipeline_run_id,),
    )


def _result(pipeline_run_id: str, *, status: str = "SUCCEEDED") -> PipelineResult:
    started = datetime.now(timezone.utc)
    finished = datetime.now(timezone.utc)
    return PipelineResult(
        pipeline_run_id=pipeline_run_id,
        status=status,  # type: ignore[arg-type]
        stopped_at="data" if status != "SUCCEEDED" else None,
        node_meta=[
            NodeExecutionMeta(
                node="data",
                request_id="req",
                started_at=started,
                finished_at=finished,
                status=status,
            )
        ],
        started_at=started,
        finished_at=finished,
    )


def test_insert_finalize_get_roundtrip(
    ensure_pipeline_runs_schema,
    integration_settings,
):
    pipeline = str(uuid4())
    try:
        with connect(integration_settings) as conn:
            _cleanup(conn, pipeline)
            started = datetime.now(timezone.utc)
            running = insert_running(conn, pipeline, started_at=started)
            assert running.status == "RUNNING"
            assert running.result is None

            result = _result(pipeline)
            stored = finalize_run(conn, result)
            assert stored.status == "SUCCEEDED"
            assert stored.result is not None
            assert stored.result.node_meta[0].node == "data"

            again = get_by_pipeline_run_id(conn, pipeline)
            assert again is not None
            assert again.result is not None
            assert again.result.pipeline_run_id == pipeline
    except DatabaseConnectionError as exc:
        _fail_if_unavailable(exc)
    finally:
        try:
            with connect(integration_settings) as conn:
                _cleanup(conn, pipeline)
        except DatabaseConnectionError:
            pass


def test_duplicate_pipeline_run_id_conflicts(
    ensure_pipeline_runs_schema,
    integration_settings,
):
    pipeline = str(uuid4())
    try:
        with connect(integration_settings) as conn:
            _cleanup(conn, pipeline)
            insert_running(
                conn,
                pipeline,
                started_at=datetime.now(timezone.utc),
            )
            with pytest.raises(PipelineRunConflictError):
                insert_running(
                    conn,
                    pipeline,
                    started_at=datetime.now(timezone.utc),
                )
    except DatabaseConnectionError as exc:
        _fail_if_unavailable(exc)
    finally:
        try:
            with connect(integration_settings) as conn:
                _cleanup(conn, pipeline)
        except DatabaseConnectionError:
            pass


def test_execute_pipeline_run_records_failed_graph(
    ensure_pipeline_runs_schema,
    integration_settings,
):
    pipeline = str(uuid4())

    def fake_run(config, **kwargs):
        assert kwargs.get("persist_quality_gate") is True
        return _result(config.pipeline_run_id, status="FAILED")

    config = PipelineRunConfig(
        pipeline_run_id=pipeline,
        data=DataAgentRequest(
            pipeline_run_id=pipeline,
            request_id=str(uuid4()),
            source_dataset_id=str(uuid4()),
        ),
        training=TrainingSpec(
            task_type="classification",
            target_column="y",
        ),
    )

    try:
        with connect(integration_settings) as conn:
            _cleanup(conn, pipeline)

        out = execute_pipeline_run(
            config,
            postgres_settings=integration_settings,
            run_pipeline_fn=fake_run,
        )
        assert out.status == "FAILED"

        stored = get_pipeline_run(
            pipeline,
            postgres_settings=integration_settings,
        )
        assert stored.status == "FAILED"
        assert stored.result is not None
        assert stored.stopped_at == "data"

        listed = list_pipeline_runs(
            limit=20,
            offset=0,
            postgres_settings=integration_settings,
        )
        ids = {row.pipeline_run_id for row in listed}
        assert pipeline in ids
    except DatabaseConnectionError as exc:
        _fail_if_unavailable(exc)
    finally:
        try:
            with connect(integration_settings) as conn:
                _cleanup(conn, pipeline)
        except DatabaseConnectionError:
            pass


def test_get_pipeline_run_missing(
    ensure_pipeline_runs_schema,
    integration_settings,
):
    with pytest.raises(PipelineRunNotFoundError):
        get_pipeline_run(
            str(uuid4()),
            postgres_settings=integration_settings,
        )
