"""Tests unitaires API artefacts (PR3).

Les fonctions ``model_artifacts.*`` sont mockées.
Les routeurs sont montés explicitement : ``api/main.py`` n'est pas modifié
dans cette PR (contrainte d'intégration).
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.dependencies import provide_mlflow_settings
from api.errors import register_exception_handlers
from api.main import API_V1_PREFIX
from api.routers.artifacts import router as artifacts_router
from model_artifacts.errors import (
    ArtifactNotFoundError,
    ModelArtifactError,
    ModelArtifactValidationError,
)
from tracking.config import MlflowSettings


def _file_info(path: str = "reports/a.txt", *, is_dir: bool = False, size: int = 3):
    return SimpleNamespace(path=path, is_dir=is_dir, file_size=size)


def _model_version(*, name: str = "demo", version: str = "1"):
    return SimpleNamespace(
        name=name,
        version=version,
        creation_timestamp=1,
        last_updated_timestamp=2,
        description="d",
        user_id=None,
        source="runs:/run-1/model",
        run_id="run-1",
        status="READY",
        tags={"k": "v"},
        aliases=["champion"],
    )


@pytest.fixture
def app() -> FastAPI:
    application = FastAPI()
    register_exception_handlers(application)
    application.include_router(artifacts_router, prefix=API_V1_PREFIX)
    application.dependency_overrides[provide_mlflow_settings] = lambda: (
        MlflowSettings(tracking_uri="http://127.0.0.1:5000")
    )
    return application


@pytest.fixture
def client(app: FastAPI) -> TestClient:
    return TestClient(app)


def test_list_artifacts_success(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        "api.routers.artifacts.list_artifacts",
        lambda run_id, **kwargs: [_file_info()],
    )
    response = client.get(f"{API_V1_PREFIX}/runs/run-1/artifacts")
    assert response.status_code == 200
    body = response.json()
    assert body["items"][0]["path"] == "reports/a.txt"
    assert body["items"][0]["is_dir"] is False


def test_list_artifacts_not_found(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    def _raise(*_a, **_k):
        raise ArtifactNotFoundError("Run ou chemin d'artefact introuvable.")

    monkeypatch.setattr("api.routers.artifacts.list_artifacts", _raise)
    response = client.get(f"{API_V1_PREFIX}/runs/missing/artifacts")
    assert response.status_code == 404
    assert response.json()["error"] == "not_found"


def test_list_artifacts_validation_error(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    def _raise(*_a, **_k):
        raise ModelArtifactValidationError("run_id est obligatoire.")

    monkeypatch.setattr("api.routers.artifacts.list_artifacts", _raise)
    response = client.get(f"{API_V1_PREFIX}/runs/%20/artifacts")
    assert response.status_code == 422
    assert response.json()["error"] == "validation_error"


def test_post_artifact_success(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    called = {}

    def _log(run_id, local_path, *, artifact_path=None, settings=None):
        called["run_id"] = run_id
        called["local_path"] = local_path
        called["artifact_path"] = artifact_path
        assert Path(local_path).is_file()

    monkeypatch.setattr("api.routers.artifacts.log_artifact", _log)
    response = client.post(
        f"{API_V1_PREFIX}/runs/run-1/artifacts",
        data={"artifact_path": "reports"},
        files={"file": ("note.txt", b"hello", "text/plain")},
    )
    assert response.status_code == 204
    assert called["run_id"] == "run-1"
    assert called["artifact_path"] == "reports"
    assert not Path(called["local_path"]).exists()


def test_post_artifact_service_error(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    def _raise(*_a, **_k):
        raise ModelArtifactError("Logging d'artefact MLflow impossible.")

    monkeypatch.setattr("api.routers.artifacts.log_artifact", _raise)
    response = client.post(
        f"{API_V1_PREFIX}/runs/run-1/artifacts",
        files={"file": ("note.txt", b"hello", "text/plain")},
    )
    assert response.status_code == 500
    assert response.json()["error"] == "internal_error"


def test_post_artifact_missing_filename(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(
        "api.routers.artifacts.log_artifact",
        MagicMock(),
    )
    # UploadFile sans nom → validation adapter
    response = client.post(
        f"{API_V1_PREFIX}/runs/run-1/artifacts",
        files={"file": ("", b"hello", "application/octet-stream")},
    )
    assert response.status_code in {400, 422}


def test_download_artifact_success(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    payload = tmp_path / "out.txt"
    payload.write_text("data", encoding="utf-8")

    def _download(run_id, path, *, dst_path=None, settings=None):
        dest = Path(dst_path) / "out.txt"
        dest.write_text("data", encoding="utf-8")
        return str(dest)

    monkeypatch.setattr("api.routers.artifacts.download_artifacts", _download)
    response = client.get(
        f"{API_V1_PREFIX}/runs/run-1/artifacts/download",
        params={"path": "reports/out.txt"},
    )
    assert response.status_code == 200
    assert response.content == b"data"


def test_download_artifact_directory_rejected(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    def _download(run_id, path, *, dst_path=None, settings=None):
        folder = Path(dst_path) / "subdir"
        folder.mkdir()
        return str(folder)

    monkeypatch.setattr("api.routers.artifacts.download_artifacts", _download)
    response = client.get(
        f"{API_V1_PREFIX}/runs/run-1/artifacts/download",
        params={"path": "reports"},
    )
    assert response.status_code == 422
    assert response.json()["error"] == "validation_error"


def test_download_artifact_not_found(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    def _raise(*_a, **_k):
        raise ArtifactNotFoundError("Artefact introuvable : x.")

    monkeypatch.setattr("api.routers.artifacts.download_artifacts", _raise)
    response = client.get(
        f"{API_V1_PREFIX}/runs/run-1/artifacts/download",
        params={"path": "missing.txt"},
    )
    assert response.status_code == 404


def test_download_requires_path_query(client: TestClient):
    response = client.get(f"{API_V1_PREFIX}/runs/run-1/artifacts/download")
    # Validation FastAPI Query manquante → 422 (schema), pas ErrorBody métier
    assert response.status_code == 422


def test_post_model_directory_success(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    called = {}

    def _log(run_id, local_model_dir, *, artifact_path="model", settings=None):
        called["run_id"] = run_id
        called["dir"] = local_model_dir
        called["artifact_path"] = artifact_path
        assert (Path(local_model_dir) / "MLmodel").is_file()
        return f"runs:/{run_id}/{artifact_path}"

    monkeypatch.setattr("api.routers.artifacts.log_model_directory", _log)

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("MLmodel", "artifact_path: model\n")
        zf.writestr("conda.yaml", "name: env\n")
    buf.seek(0)

    response = client.post(
        f"{API_V1_PREFIX}/runs/run-1/models",
        data={"artifact_path": "model"},
        files={"file": ("model.zip", buf.read(), "application/zip")},
    )
    assert response.status_code == 201
    assert response.json()["model_uri"] == "runs:/run-1/model"
    assert called["run_id"] == "run-1"
    assert not Path(called["dir"]).exists()


def test_post_model_directory_rejects_non_zip(client: TestClient):
    response = client.post(
        f"{API_V1_PREFIX}/runs/run-1/models",
        files={"file": ("model.pkl", b"raw", "application/octet-stream")},
    )
    assert response.status_code == 422
    assert "zip" in response.json()["message"].lower()


def test_register_logged_model_success(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(
        "api.routers.artifacts.register_logged_model",
        lambda *a, **k: _model_version(),
    )
    response = client.post(
        f"{API_V1_PREFIX}/runs/run-1/models/register",
        json={
            "registered_model_name": "demo",
            "model_uri": "runs:/run-1/model",
        },
    )
    assert response.status_code == 201
    assert response.json()["name"] == "demo"
    assert response.json()["version"] == "1"
    assert response.json()["source"] == "runs:/run-1/model"


def test_register_logged_model_invalid_uri(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    def _raise(*_a, **_k):
        raise ModelArtifactValidationError(
            "URI source refusée : les schémas de stockage direct "
            "(s3://) ne sont pas autorisés. Utilisez runs:/..."
        )

    monkeypatch.setattr("api.routers.artifacts.register_logged_model", _raise)
    response = client.post(
        f"{API_V1_PREFIX}/runs/run-1/models/register",
        json={
            "registered_model_name": "demo",
            "model_uri": "s3://bucket/x",
        },
    )
    assert response.status_code == 422
    assert response.json()["error"] == "validation_error"
