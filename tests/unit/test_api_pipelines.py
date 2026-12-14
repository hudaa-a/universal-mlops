"""Unit tests for Pipeline API (mocked service / orchestration)."""

from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.dependencies import (
    provide_minio_settings,
    provide_mlflow_settings,
    provide_postgres_settings,
)
from api.errors import map_domain_exception
from api.main import API_V1_PREFIX, create_app
from api.schemas.common import ErrorBody
from db.config import PostgresSettings
from orchestration.errors import OrchestrationValidationError
from orchestration.state import NodeExecutionMeta, PipelineResult
from pipeline_runs.errors import (
    PipelineRunConflictError,
    PipelineRunNotFoundError,
    PipelineRunValidationError,
)
from pipeline_runs.repository import StoredPipelineRun
from quality_gate.errors import QualityGateConflictError, QualityGateNotFoundError
from storage.config import MinioSettings
from tracking.config import MlflowSettings

PIPELINE = str(uuid4())
SOURCE = str(uuid4())
STARTED = datetime(2024, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
FINISHED = datetime(2024, 6, 1, 12, 1, 0, tzinfo=timezone.utc)


def _config_payload(**overrides: object) -> dict:
    body = {
        "pipeline_run_id": PIPELINE,
        "data": {
            "pipeline_run_id": PIPELINE,
            "request_id": str(uuid4()),
            "source_dataset_id": SOURCE,
        },
        "training": {
            "task_type": "classification",
            "target_column": "label",
        },
    }
    body.update(overrides)
    return body


def _result(**overrides: object) -> PipelineResult:
    base = {
        "pipeline_run_id": PIPELINE,
        "status": "SUCCEEDED",
        "stopped_at": None,
        "node_meta": [
            NodeExecutionMeta(
                node="data",
                request_id="r1",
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


def _stored(
    result: PipelineResult | None = ...,  # type: ignore[assignment]
    **overrides: object,
) -> StoredPipelineRun:
    if result is ...:  # type: ignore[comparison-overlap]
        result = _result()
    if result is None:
        base = {
            "id": uuid4(),
            "pipeline_run_id": PIPELINE,
            "status": "RUNNING",
            "stopped_at": None,
            "started_at": STARTED,
            "finished_at": None,
            "result": None,
            "created_at": STARTED,
            "updated_at": STARTED,
        }
    else:
        base = {
            "id": uuid4(),
            "pipeline_run_id": result.pipeline_run_id,
            "status": result.status,
            "stopped_at": result.stopped_at,
            "started_at": result.started_at,
            "finished_at": result.finished_at,
            "result": result,
            "created_at": STARTED,
            "updated_at": FINISHED,
        }
    base.update(overrides)
    return StoredPipelineRun(**base)  # type: ignore[arg-type]


@pytest.fixture
def postgres_settings() -> PostgresSettings:
    return PostgresSettings(
        host="127.0.0.1",
        port=5432,
        user="u",
        password="secret-pg",
        dbname="mlops",
    )


@pytest.fixture
def minio_settings() -> MinioSettings:
    return MinioSettings(
        endpoint="127.0.0.1:9000",
        access_key="k",
        secret_key="secret-minio",
        secure=False,
        bucket="datasets",
    )


@pytest.fixture
def mlflow_settings() -> MlflowSettings:
    return MlflowSettings(tracking_uri="http://127.0.0.1:5000")


@pytest.fixture
def app(
    postgres_settings: PostgresSettings,
    minio_settings: MinioSettings,
    mlflow_settings: MlflowSettings,
) -> FastAPI:
    application = create_app()
    application.dependency_overrides[provide_postgres_settings] = (
        lambda: postgres_settings
    )
    application.dependency_overrides[provide_minio_settings] = (
        lambda: minio_settings
    )
    application.dependency_overrides[provide_mlflow_settings] = (
        lambda: mlflow_settings
    )
    return application


@pytest.fixture
def client(app: FastAPI) -> TestClient:
    return TestClient(app)


def test_openapi_includes_pipeline_paths(client: TestClient):
    spec = client.get("/openapi.json").json()
    paths = spec["paths"]
    assert f"{API_V1_PREFIX}/pipelines/runs" in paths
    assert f"{API_V1_PREFIX}/pipelines/runs/{{pipeline_run_id}}" in paths
    assert "pipelines" in {tag["name"] for tag in spec["tags"]}


def test_post_pipeline_run_success(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    result = _result()
    stored = _stored(result)

    monkeypatch.setattr(
        "api.routers.pipelines.execute_pipeline_run",
        lambda *args, **kwargs: result,
    )
    monkeypatch.setattr(
        "api.routers.pipelines.get_pipeline_run",
        lambda *args, **kwargs: stored,
    )

    response = client.post(
        f"{API_V1_PREFIX}/pipelines/runs",
        json=_config_payload(),
    )
    assert response.status_code == 201
    body = response.json()
    assert body["pipeline_run_id"] == PIPELINE
    assert body["status"] == "SUCCEEDED"
    assert body["quality_gate"] is None
    assert len(body["node_meta"]) == 1
    assert body["created_at"] is not None


def test_post_pipeline_run_conflict(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    def _raise(*args, **kwargs):
        raise PipelineRunConflictError("duplicate")

    monkeypatch.setattr("api.routers.pipelines.execute_pipeline_run", _raise)

    response = client.post(
        f"{API_V1_PREFIX}/pipelines/runs",
        json=_config_payload(),
    )
    assert response.status_code == 409
    assert response.json()["error"] == "conflict"


def test_get_pipeline_run_by_id(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    stored = _stored()
    monkeypatch.setattr(
        "api.routers.pipelines.get_pipeline_run",
        lambda *args, **kwargs: stored,
    )

    response = client.get(f"{API_V1_PREFIX}/pipelines/runs/{PIPELINE}")
    assert response.status_code == 200
    assert response.json()["pipeline_run_id"] == PIPELINE


def test_get_pipeline_run_not_found(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    def _raise(*args, **kwargs):
        raise PipelineRunNotFoundError("missing")

    monkeypatch.setattr("api.routers.pipelines.get_pipeline_run", _raise)

    response = client.get(f"{API_V1_PREFIX}/pipelines/runs/{PIPELINE}")
    assert response.status_code == 404
    assert response.json()["error"] == "not_found"


def test_list_pipeline_runs(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    stored = _stored()
    monkeypatch.setattr(
        "api.routers.pipelines.list_pipeline_runs",
        lambda *args, **kwargs: [stored],
    )

    response = client.get(f"{API_V1_PREFIX}/pipelines/runs?limit=10&offset=0")
    assert response.status_code == 200
    body = response.json()
    assert body["limit"] == 10
    assert body["offset"] == 0
    assert len(body["items"]) == 1
    assert body["items"][0]["pipeline_run_id"] == PIPELINE
    assert "node_meta" not in body["items"][0]


@pytest.mark.parametrize(
    ("exc", "status_code", "code"),
    [
        (PipelineRunNotFoundError("x"), 404, "not_found"),
        (QualityGateNotFoundError("x"), 404, "not_found"),
        (PipelineRunConflictError("x"), 409, "conflict"),
        (QualityGateConflictError("x"), 409, "conflict"),
        (PipelineRunValidationError("x"), 422, "validation_error"),
        (OrchestrationValidationError("x"), 422, "validation_error"),
    ],
)
def test_pipeline_domain_exception_mapping(
    exc: BaseException,
    status_code: int,
    code: str,
):
    mapped = map_domain_exception(exc)
    assert mapped is not None
    got_status, body = mapped
    assert got_status == status_code
    assert isinstance(body, ErrorBody)
    assert body.error == code


def test_execute_pipeline_run_service_persists_and_calls_graph(
    monkeypatch: pytest.MonkeyPatch,
    postgres_settings: PostgresSettings,
):
    """Service: RUNNING insert → run_pipeline(persist_quality_gate=True) → finalize."""
    from contextlib import contextmanager
    from unittest.mock import MagicMock

    from pipeline_runs.service import execute_pipeline_run
    from orchestration.state import PipelineRunConfig, TrainingSpec
    from contracts.data import DataAgentRequest

    calls: dict[str, object] = {}
    result = _result()

    @contextmanager
    def fake_connect(settings=None):
        conn = MagicMock()
        yield conn
        calls.setdefault("connects", 0)
        calls["connects"] = int(calls["connects"]) + 1  # type: ignore[arg-type]

    def fake_insert(conn, pipeline_run_id, *, started_at):
        calls["inserted"] = (pipeline_run_id, started_at)
        return _stored(
            result=None,
            status="RUNNING",
            finished_at=None,
            pipeline_run_id=pipeline_run_id,
            started_at=started_at,
        )

    def fake_finalize(conn, pipeline_result):
        calls["finalized"] = pipeline_result
        return _stored(pipeline_result)

    def fake_run(config, **kwargs):
        calls["run_kwargs"] = kwargs
        assert kwargs.get("persist_quality_gate") is True
        return result

    monkeypatch.setattr("pipeline_runs.service.connect", fake_connect)
    monkeypatch.setattr("pipeline_runs.service.insert_running", fake_insert)
    monkeypatch.setattr("pipeline_runs.service.finalize_run", fake_finalize)

    config = PipelineRunConfig(
        pipeline_run_id=PIPELINE,
        data=DataAgentRequest(
            pipeline_run_id=PIPELINE,
            request_id=str(uuid4()),
            source_dataset_id=SOURCE,
        ),
        training=TrainingSpec(
            task_type="classification",
            target_column="label",
        ),
    )
    out = execute_pipeline_run(
        config,
        postgres_settings=postgres_settings,
        run_pipeline_fn=fake_run,
    )
    assert out.status == "SUCCEEDED"
    assert calls["run_kwargs"]["persist_quality_gate"] is True  # type: ignore[index]
    assert calls["finalized"].pipeline_run_id == PIPELINE  # type: ignore[union-attr]
