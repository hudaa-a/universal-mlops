"""Tests unitaires du squelette FastAPI (PR 0)."""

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
from api.serializers import serialize_dataset
from datasets.errors import DatasetIntegrityError, DatasetNotFoundError
from datasets.models import Dataset
from datasets.repository import DatasetValidationError
from db.config import DatabaseConfigurationError, PostgresSettings
from db.connection import DatabaseConnectionError
from model_artifacts.errors import (
    ArtifactNotFoundError,
    ModelArtifactValidationError,
)
from storage.config import MinioSettings
from tracking.config import MlflowSettings
from tracking.errors import (
    ExperimentNotFoundError,
    TrackingError,
    TrackingUnavailableError,
    TrackingValidationError,
)


@pytest.fixture
def app() -> FastAPI:
    return create_app()


@pytest.fixture
def client(app: FastAPI) -> TestClient:
    return TestClient(app)


def test_create_app_returns_fastapi_instance():
    app = create_app()
    assert isinstance(app, FastAPI)
    assert app.title == "Universal MLOps API"


def test_health_returns_ok(client: TestClient):
    response = client.get(f"{API_V1_PREFIX}/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_ready_success(app: FastAPI, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        "api.routers.health._check_postgres",
        lambda _settings: "ok",
    )
    monkeypatch.setattr(
        "api.routers.health._check_minio",
        lambda _settings: "ok",
    )
    monkeypatch.setattr(
        "api.routers.health._check_mlflow",
        lambda _settings: "ok",
    )

    fake_pg = PostgresSettings(
        host="localhost",
        port=5432,
        user="u",
        password="p",
        dbname="db",
    )
    fake_minio = MinioSettings(
        endpoint="127.0.0.1:9000",
        access_key="k",
        secret_key="s",
        secure=False,
        bucket="datasets",
    )
    fake_mlflow = MlflowSettings(tracking_uri="http://127.0.0.1:5000")

    app.dependency_overrides[provide_postgres_settings] = lambda: fake_pg
    app.dependency_overrides[provide_minio_settings] = lambda: fake_minio
    app.dependency_overrides[provide_mlflow_settings] = lambda: fake_mlflow

    with TestClient(app) as client:
        response = client.get(f"{API_V1_PREFIX}/ready")

    assert response.status_code == 200
    assert response.json() == {
        "postgres": "ok",
        "minio": "ok",
        "mlflow": "ok",
    }


def test_ready_failure_returns_503(app: FastAPI, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        "api.routers.health._check_postgres",
        lambda _settings: "ok",
    )
    monkeypatch.setattr(
        "api.routers.health._check_minio",
        lambda _settings: "unavailable",
    )
    monkeypatch.setattr(
        "api.routers.health._check_mlflow",
        lambda _settings: "ok",
    )

    fake_pg = PostgresSettings(
        host="localhost",
        port=5432,
        user="u",
        password="p",
        dbname="db",
    )
    fake_minio = MinioSettings(
        endpoint="127.0.0.1:9000",
        access_key="k",
        secret_key="s",
        secure=False,
        bucket="datasets",
    )
    fake_mlflow = MlflowSettings(tracking_uri="http://127.0.0.1:5000")

    app.dependency_overrides[provide_postgres_settings] = lambda: fake_pg
    app.dependency_overrides[provide_minio_settings] = lambda: fake_minio
    app.dependency_overrides[provide_mlflow_settings] = lambda: fake_mlflow

    with TestClient(app) as client:
        response = client.get(f"{API_V1_PREFIX}/ready")

    assert response.status_code == 503
    body = response.json()
    assert body["postgres"] == "ok"
    assert body["minio"] == "unavailable"
    assert body["mlflow"] == "ok"
    assert "password" not in response.text.lower()
    assert "secret" not in response.text.lower()


@pytest.mark.parametrize(
    ("exc", "status", "code"),
    [
        (DatasetNotFoundError("missing"), 404, "not_found"),
        (ExperimentNotFoundError("no exp"), 404, "not_found"),
        (ArtifactNotFoundError("no art"), 404, "not_found"),
        (DatasetIntegrityError("bad hash"), 409, "integrity_error"),
        (DatasetValidationError("bad name"), 422, "validation_error"),
        (TrackingValidationError("bad tag"), 422, "validation_error"),
        (ModelArtifactValidationError("bad uri"), 422, "validation_error"),
        (DatabaseConfigurationError("POSTGRES_HOST"), 503, "configuration_error"),
        (DatabaseConnectionError("down"), 503, "dependency_unavailable"),
        (TrackingUnavailableError("mlflow down"), 503, "dependency_unavailable"),
        (TrackingError("internal"), 500, "internal_error"),
    ],
)
def test_map_domain_exception(exc: BaseException, status: int, code: str):
    mapped = map_domain_exception(exc)
    assert mapped is not None
    got_status, body = mapped
    assert got_status == status
    assert isinstance(body, ErrorBody)
    assert body.error == code
    assert body.message == str(exc)


def test_domain_exception_http_error_format(app: FastAPI):
    @app.get("/_test/not-found")
    def _raise_not_found() -> None:
        raise DatasetNotFoundError("Aucun dataset pour l'identifiant x.")

    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.get("/_test/not-found")

    assert response.status_code == 404
    body = response.json()
    assert body == {
        "error": "not_found",
        "message": "Aucun dataset pour l'identifiant x.",
    }
    assert set(body.keys()) == {"error", "message"}


def test_openapi_available(client: TestClient):
    response = client.get("/openapi.json")
    assert response.status_code == 200
    payload = response.json()
    assert payload["info"]["title"] == "Universal MLOps API"
    paths = payload["paths"]
    assert f"{API_V1_PREFIX}/health" in paths
    assert f"{API_V1_PREFIX}/ready" in paths
    tag_names = {tag["name"] for tag in payload["tags"]}
    assert "health" in tag_names
    assert "datasets" in tag_names
    assert "experiments" in tag_names
    assert "runs" in tag_names
    assert "artifacts" in tag_names
    assert "registry" in tag_names


def test_serialize_dataset_json_safe():
    dataset_id = uuid4()
    now = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
    dataset = Dataset(
        id=dataset_id,
        name="demo",
        format="csv",
        bucket="datasets",
        object_key="datasets/x/demo.csv",
        original_filename="demo.csv",
        content_type="text/csv",
        size_bytes=12,
        checksum_sha256="a" * 64,
        status="ready",
        created_at=now,
        updated_at=now,
    )
    payload = serialize_dataset(dataset)
    assert payload["id"] == str(dataset_id)
    assert payload["created_at"] == now.isoformat()
    assert payload["name"] == "demo"
