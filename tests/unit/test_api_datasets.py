"""Tests unitaires API datasets (PR 2).

Les fonctions ``datasets.service.*`` sont mockées : ni PostgreSQL ni MinIO.
Le routeur est monté dans la fixture car ``api.main`` (propriété Houda)
n'enregistre pas encore ce routeur.
"""

from __future__ import annotations

import io
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.dependencies import provide_minio_settings, provide_postgres_settings
from api.main import API_V1_PREFIX, create_app
from api.routers.datasets import (
    MAX_UPLOAD_BYTES,
    router as datasets_router,
)
from api.serializers import serialize_dataset
from datasets.errors import (
    DatasetIntegrityError,
    DatasetNotFoundError,
    DatasetRegistrationError,
    DatasetServiceError,
)
from datasets.models import Dataset
from datasets.repository import DatasetValidationError
from db.config import PostgresSettings
from storage.config import MinioSettings


def _dataset(**overrides: object) -> Dataset:
    now = datetime(2024, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
    base = {
        "id": uuid4(),
        "name": "demo",
        "format": "csv",
        "bucket": "datasets",
        "object_key": "datasets/abc/sample.csv",
        "original_filename": "sample.csv",
        "content_type": "text/csv",
        "size_bytes": 12,
        "checksum_sha256": "a" * 64,
        "status": "ready",
        "created_at": now,
        "updated_at": now,
    }
    base.update(overrides)
    return Dataset(**base)  # type: ignore[arg-type]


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
def app(
    postgres_settings: PostgresSettings,
    minio_settings: MinioSettings,
) -> FastAPI:
    application = create_app()
    application.include_router(datasets_router, prefix=API_V1_PREFIX)
    application.dependency_overrides[provide_postgres_settings] = (
        lambda: postgres_settings
    )
    application.dependency_overrides[provide_minio_settings] = (
        lambda: minio_settings
    )
    return application


@pytest.fixture
def client(app: FastAPI) -> TestClient:
    return TestClient(app)


# ---------------------------------------------------------------------------
# OpenAPI
# ---------------------------------------------------------------------------


def test_openapi_includes_dataset_routes(client: TestClient):
    schema = client.get("/openapi.json").json()
    paths = schema["paths"]
    assert f"{API_V1_PREFIX}/datasets" in paths
    assert f"{API_V1_PREFIX}/datasets/{{dataset_id}}" in paths
    assert f"{API_V1_PREFIX}/datasets/{{dataset_id}}/verify" in paths
    assert f"{API_V1_PREFIX}/datasets/{{dataset_id}}/download" in paths
    components = schema["components"]["schemas"]
    assert "DatasetResponse" in components
    assert "DatasetListResponse" in components


# ---------------------------------------------------------------------------
# POST /datasets
# ---------------------------------------------------------------------------


def test_register_dataset_success(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    created = _dataset(name="iris")
    seen: dict[str, object] = {}

    def fake_register(file_path, *, name, bucket=None, **kwargs):
        path = Path(file_path)
        seen["exists_during_call"] = path.is_file()
        seen["name"] = name
        seen["bucket"] = bucket
        seen["basename"] = path.name
        seen["content"] = path.read_text(encoding="utf-8")
        return created

    monkeypatch.setattr(
        "api.routers.datasets.register_dataset",
        fake_register,
    )
    response = client.post(
        f"{API_V1_PREFIX}/datasets",
        data={"name": "iris", "bucket": "datasets"},
        files={"file": ("sample.csv", b"a,b\n1,2\n", "text/csv")},
    )
    assert response.status_code == 201
    body = response.json()
    assert body == serialize_dataset(created)
    assert seen["exists_during_call"] is True
    assert seen["name"] == "iris"
    assert seen["bucket"] == "datasets"
    assert seen["basename"] == "sample.csv"
    assert seen["content"] == "a,b\n1,2\n"
    assert "secret-pg" not in response.text
    assert "secret-minio" not in response.text


def test_register_cleans_temp_file_after_success(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    tracked: list[Path] = []

    def fake_register(file_path, **kwargs):
        path = Path(file_path)
        tracked.append(path)
        assert path.is_file()
        return _dataset()

    monkeypatch.setattr(
        "api.routers.datasets.register_dataset",
        fake_register,
    )
    response = client.post(
        f"{API_V1_PREFIX}/datasets",
        data={"name": "x"},
        files={"file": ("ok.csv", b"x\n", "text/csv")},
    )
    assert response.status_code == 201
    assert tracked
    assert not tracked[0].exists()
    assert not tracked[0].parent.exists()


def test_register_cleans_temp_file_after_failure(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    tracked: list[Path] = []

    def fake_register(file_path, **kwargs):
        path = Path(file_path)
        tracked.append(path)
        assert path.is_file()
        raise DatasetRegistrationError("échec volontaire")

    monkeypatch.setattr(
        "api.routers.datasets.register_dataset",
        fake_register,
    )
    response = client.post(
        f"{API_V1_PREFIX}/datasets",
        data={"name": "x"},
        files={"file": ("ok.csv", b"x\n", "text/csv")},
    )
    assert response.status_code == 500
    assert response.json()["error"] == "registration_failed"
    assert tracked
    assert not tracked[0].exists()


def test_register_unsupported_extension_returns_422(client: TestClient):
    response = client.post(
        f"{API_V1_PREFIX}/datasets",
        data={"name": "x"},
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert response.status_code == 422
    assert response.json()["error"] == "validation_error"
    assert "parquet" in response.json()["message"].lower() or "csv" in response.json()[
        "message"
    ].lower()


def test_register_missing_name(client: TestClient):
    response = client.post(
        f"{API_V1_PREFIX}/datasets",
        files={"file": ("ok.csv", b"x\n", "text/csv")},
    )
    assert response.status_code == 422


def test_register_missing_file(client: TestClient):
    response = client.post(
        f"{API_V1_PREFIX}/datasets",
        data={"name": "x"},
    )
    assert response.status_code == 422


def test_register_path_traversal_filename_uses_basename(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    seen: dict[str, str] = {}

    def fake_register(file_path, **kwargs):
        seen["basename"] = Path(file_path).name
        return _dataset(original_filename="evil.csv")

    monkeypatch.setattr(
        "api.routers.datasets.register_dataset",
        fake_register,
    )
    response = client.post(
        f"{API_V1_PREFIX}/datasets",
        data={"name": "x"},
        files={
            "file": ("../../evil.csv", b"a,b\n", "text/csv"),
        },
    )
    assert response.status_code == 201
    assert seen["basename"] == "evil.csv"


def test_register_rejects_oversize_upload(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    called = {"register": False}
    monkeypatch.setattr("api.routers.datasets.MAX_UPLOAD_BYTES", 64)

    def fake_register(*args, **kwargs):
        called["register"] = True
        raise AssertionError("register_dataset ne doit pas être appelé")

    monkeypatch.setattr(
        "api.routers.datasets.register_dataset",
        fake_register,
    )
    response = client.post(
        f"{API_V1_PREFIX}/datasets",
        data={"name": "x"},
        files={"file": ("big.csv", b"x" * 65, "text/csv")},
    )
    assert response.status_code == 500
    assert response.json()["error"] == "registration_failed"
    assert "volumineux" in response.json()["message"].lower()
    assert called["register"] is False


# ---------------------------------------------------------------------------
# GET /datasets
# ---------------------------------------------------------------------------


def test_list_datasets_empty(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(
        "api.routers.datasets.list_datasets",
        lambda **kwargs: [],
    )
    response = client.get(f"{API_V1_PREFIX}/datasets")
    assert response.status_code == 200
    assert response.json() == {"items": [], "limit": 100, "offset": 0}


def test_list_datasets_pagination_and_status(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    captured: dict[str, object] = {}
    items = [_dataset(name="a"), _dataset(name="b")]

    def fake_list(**kwargs):
        captured.update(kwargs)
        return items

    monkeypatch.setattr(
        "api.routers.datasets.list_datasets",
        fake_list,
    )
    response = client.get(
        f"{API_V1_PREFIX}/datasets",
        params={"status": "ready", "limit": 10, "offset": 5},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["limit"] == 10
    assert body["offset"] == 5
    assert len(body["items"]) == 2
    assert body["items"][0]["name"] == "a"
    assert captured["status"] == "ready"
    assert captured["limit"] == 10
    assert captured["offset"] == 5


def test_list_datasets_invalid_status_maps_422(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    def fake_list(**kwargs):
        raise DatasetValidationError("status invalide.")

    monkeypatch.setattr(
        "api.routers.datasets.list_datasets",
        fake_list,
    )
    # Query enum FastAPI refuse déjà les statuts hors Literal → 422
    response = client.get(
        f"{API_V1_PREFIX}/datasets",
        params={"status": "unknown"},
    )
    assert response.status_code == 422


def test_list_datasets_limit_above_1000_returns_422(client: TestClient):
    response = client.get(
        f"{API_V1_PREFIX}/datasets",
        params={"limit": 1001},
    )
    assert response.status_code == 422


# ---------------------------------------------------------------------------
# GET /datasets/{id}
# ---------------------------------------------------------------------------


def test_get_dataset_success(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    dataset = _dataset()
    monkeypatch.setattr(
        "api.routers.datasets.get_dataset",
        lambda dataset_id, **kwargs: dataset,
    )
    response = client.get(f"{API_V1_PREFIX}/datasets/{dataset.id}")
    assert response.status_code == 200
    assert response.json() == serialize_dataset(dataset)


def test_get_dataset_not_found(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    missing = uuid4()

    def fake_get(dataset_id, **kwargs):
        raise DatasetNotFoundError(
            f"Aucun dataset pour l'identifiant {dataset_id}."
        )

    monkeypatch.setattr("api.routers.datasets.get_dataset", fake_get)
    response = client.get(f"{API_V1_PREFIX}/datasets/{missing}")
    assert response.status_code == 404
    assert response.json()["error"] == "not_found"


def test_get_dataset_invalid_uuid(client: TestClient):
    response = client.get(f"{API_V1_PREFIX}/datasets/not-a-uuid")
    assert response.status_code == 422


# ---------------------------------------------------------------------------
# POST /datasets/{id}/verify
# ---------------------------------------------------------------------------


def test_verify_dataset_success(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    dataset = _dataset()
    monkeypatch.setattr(
        "api.routers.datasets.verify_dataset",
        lambda dataset_id, **kwargs: dataset,
    )
    response = client.post(f"{API_V1_PREFIX}/datasets/{dataset.id}/verify")
    assert response.status_code == 200
    assert response.json()["id"] == str(dataset.id)


def test_verify_dataset_integrity_failure(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    dataset_id = uuid4()

    def fake_verify(dataset_id, **kwargs):
        raise DatasetIntegrityError("Checksum SHA-256 incohérent.")

    monkeypatch.setattr(
        "api.routers.datasets.verify_dataset",
        fake_verify,
    )
    response = client.post(f"{API_V1_PREFIX}/datasets/{dataset_id}/verify")
    assert response.status_code == 409
    assert response.json()["error"] == "integrity_error"


# ---------------------------------------------------------------------------
# GET /datasets/{id}/download
# ---------------------------------------------------------------------------


def test_download_dataset_success(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    dataset = _dataset(original_filename="out.csv", content_type="text/csv")
    payload = b"id,value\n1,a\n"

    def fake_get(dataset_id, **kwargs):
        assert dataset_id == dataset.id
        return dataset

    def fake_download(dataset_id, destination, **kwargs):
        path = Path(destination)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        return path

    monkeypatch.setattr("api.routers.datasets.get_dataset", fake_get)
    monkeypatch.setattr(
        "api.routers.datasets.download_dataset",
        fake_download,
    )
    response = client.get(f"{API_V1_PREFIX}/datasets/{dataset.id}/download")
    assert response.status_code == 200
    assert response.content == payload
    assert "csv" in response.headers.get("content-type", "")
    assert "secret-minio" not in response.text
    assert "secret-pg" not in response.text


def test_download_dataset_missing(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    missing = uuid4()

    def fake_get(dataset_id, **kwargs):
        raise DatasetNotFoundError("introuvable")

    monkeypatch.setattr("api.routers.datasets.get_dataset", fake_get)
    response = client.get(f"{API_V1_PREFIX}/datasets/{missing}/download")
    assert response.status_code == 404
    assert response.json()["error"] == "not_found"


def test_download_cleans_temp_after_response(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    dataset = _dataset(original_filename="clean.csv")
    tracked: list[Path] = []

    def fake_get(dataset_id, **kwargs):
        return dataset

    def fake_download(dataset_id, destination, **kwargs):
        path = Path(destination)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("ok", encoding="utf-8")
        tracked.append(path)
        return path

    monkeypatch.setattr("api.routers.datasets.get_dataset", fake_get)
    monkeypatch.setattr(
        "api.routers.datasets.download_dataset",
        fake_download,
    )
    response = client.get(f"{API_V1_PREFIX}/datasets/{dataset.id}/download")
    assert response.status_code == 200
    assert response.text == "ok"
    # BackgroundTask de TestClient s'exécute à la fin de la requête.
    assert tracked
    assert not tracked[0].exists()
    assert not tracked[0].parent.exists()


def test_download_failure_cleans_temp(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    dataset = _dataset()
    tracked: list[Path] = []

    monkeypatch.setattr(
        "api.routers.datasets.get_dataset",
        lambda dataset_id, **kwargs: dataset,
    )

    def fake_download(dataset_id, destination, **kwargs):
        path = Path(destination)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("partial", encoding="utf-8")
        tracked.append(path)
        raise DatasetServiceError("téléchargement impossible")

    monkeypatch.setattr(
        "api.routers.datasets.download_dataset",
        fake_download,
    )
    response = client.get(f"{API_V1_PREFIX}/datasets/{dataset.id}/download")
    assert response.status_code == 500
    assert response.json()["error"] == "internal_error"
    assert tracked
    assert not tracked[0].exists()


# ---------------------------------------------------------------------------
# Serialization / error mapping
# ---------------------------------------------------------------------------


def test_serialize_dataset_matches_response_model():
    dataset = _dataset(
        id=UUID("12345678-1234-5678-1234-567812345678"),
        name="ser",
    )
    payload = serialize_dataset(dataset)
    assert payload["id"] == "12345678-1234-5678-1234-567812345678"
    assert payload["name"] == "ser"
    assert payload["created_at"] is not None


def test_service_error_maps_to_500(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(
        "api.routers.datasets.get_dataset",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            DatasetServiceError("Lecture des métadonnées impossible.")
        ),
    )
    response = client.get(f"{API_V1_PREFIX}/datasets/{uuid4()}")
    assert response.status_code == 500
    assert response.json()["error"] == "internal_error"
    assert "password" not in response.text.lower()
