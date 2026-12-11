"""Tests unitaires API Model Registry (PR3).

Les fonctions ``model_artifacts.*`` sont mockées.
Les routeurs sont montés explicitement (``main.py`` non modifié ici).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.dependencies import provide_mlflow_settings
from api.errors import register_exception_handlers
from api.main import API_V1_PREFIX
from api.routers.registry import router as registry_router
from model_artifacts.errors import (
    ModelArtifactError,
    ModelArtifactValidationError,
    ModelVersionNotFoundError,
    RegisteredModelNotFoundError,
)
from tracking.config import MlflowSettings


def _registered_model(*, name: str = "demo"):
    return SimpleNamespace(
        name=name,
        creation_timestamp=10,
        last_updated_timestamp=20,
        description="desc",
        tags={"owner": "sabrine"},
        aliases={"champion": "1"},
    )


def _model_version(*, name: str = "demo", version: str = "1"):
    return SimpleNamespace(
        name=name,
        version=version,
        creation_timestamp=1,
        last_updated_timestamp=2,
        description=None,
        user_id=None,
        source="runs:/run-1/model",
        run_id="run-1",
        status="READY",
        tags={},
        aliases=["champion"],
    )


@pytest.fixture
def app() -> FastAPI:
    application = FastAPI()
    register_exception_handlers(application)
    application.include_router(registry_router, prefix=API_V1_PREFIX)
    application.dependency_overrides[provide_mlflow_settings] = lambda: (
        MlflowSettings(tracking_uri="http://127.0.0.1:5000")
    )
    return application


@pytest.fixture
def client(app: FastAPI) -> TestClient:
    return TestClient(app)


def test_create_registered_model_success(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(
        "api.routers.registry.create_registered_model",
        lambda *a, **k: _registered_model(),
    )
    response = client.post(
        f"{API_V1_PREFIX}/registered-models",
        json={"name": "demo", "description": "desc"},
    )
    assert response.status_code == 201
    body = response.json()
    assert body["name"] == "demo"
    assert body["aliases"]["champion"] == "1"


def test_create_registered_model_already_exists(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    def _raise(*_a, **_k):
        raise ModelArtifactValidationError(
            "Un modèle enregistré nommé 'demo' existe déjà."
        )

    monkeypatch.setattr(
        "api.routers.registry.create_registered_model",
        _raise,
    )
    response = client.post(
        f"{API_V1_PREFIX}/registered-models",
        json={"name": "demo"},
    )
    assert response.status_code == 422
    assert response.json()["error"] == "validation_error"


def test_ensure_registered_model_success(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(
        "api.routers.registry.ensure_registered_model",
        lambda *a, **k: _registered_model(),
    )
    response = client.post(
        f"{API_V1_PREFIX}/registered-models/ensure",
        json={"name": "demo"},
    )
    assert response.status_code == 200
    assert response.json()["name"] == "demo"


def test_search_registered_models(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(
        "api.routers.registry.search_registered_models",
        lambda **k: [_registered_model()],
    )
    response = client.get(f"{API_V1_PREFIX}/registered-models")
    assert response.status_code == 200
    assert len(response.json()["items"]) == 1


def test_get_registered_model_not_found(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    def _raise(*_a, **_k):
        raise RegisteredModelNotFoundError(
            "Modèle enregistré introuvable : missing."
        )

    monkeypatch.setattr("api.routers.registry.get_registered_model", _raise)
    response = client.get(f"{API_V1_PREFIX}/registered-models/missing")
    assert response.status_code == 404
    assert response.json()["error"] == "not_found"


def test_create_model_version_success(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    captured = {}

    def _create(name, source, **kwargs):
        captured["name"] = name
        captured["source"] = source
        captured["run_id"] = kwargs.get("run_id")
        return _model_version()

    monkeypatch.setattr(
        "api.routers.registry.create_model_version",
        _create,
    )
    response = client.post(
        f"{API_V1_PREFIX}/registered-models/demo/versions",
        json={
            "source": "runs:/run-1/model",
            "run_id": "run-1",
        },
    )
    assert response.status_code == 201
    assert captured["source"] == "runs:/run-1/model"
    assert response.json()["version"] == "1"


def test_create_model_version_rejects_s3_uri(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    def _raise(*_a, **_k):
        raise ModelArtifactValidationError(
            "URI source refusée : les schémas de stockage direct "
            "(s3://) ne sont pas autorisés. Utilisez runs:/..."
        )

    monkeypatch.setattr(
        "api.routers.registry.create_model_version",
        _raise,
    )
    response = client.post(
        f"{API_V1_PREFIX}/registered-models/demo/versions",
        json={"source": "s3://mlflow-artifacts/x"},
    )
    assert response.status_code == 422
    assert "runs:/" in response.json()["message"]


def test_get_model_version_success(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(
        "api.routers.registry.get_model_version",
        lambda *a, **k: _model_version(version="3"),
    )
    response = client.get(
        f"{API_V1_PREFIX}/registered-models/demo/versions/3"
    )
    assert response.status_code == 200
    assert response.json()["version"] == "3"


def test_get_model_version_not_found(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    def _raise(*_a, **_k):
        raise ModelVersionNotFoundError(
            "Version de modèle introuvable : demo v9."
        )

    monkeypatch.setattr("api.routers.registry.get_model_version", _raise)
    response = client.get(
        f"{API_V1_PREFIX}/registered-models/demo/versions/9"
    )
    assert response.status_code == 404


def test_list_model_versions_default_filter(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    captured = {}

    def _search(**kwargs):
        captured.update(kwargs)
        return [_model_version()]

    monkeypatch.setattr(
        "api.routers.registry.search_model_versions",
        _search,
    )
    response = client.get(
        f"{API_V1_PREFIX}/registered-models/demo/versions"
    )
    assert response.status_code == 200
    assert captured["filter_string"] == "name='demo'"
    assert len(response.json()["items"]) == 1


def test_set_and_get_alias(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    set_calls = {}

    def _set(name, alias, version, **kwargs):
        set_calls["args"] = (name, alias, version)

    monkeypatch.setattr("api.routers.registry.set_model_alias", _set)
    monkeypatch.setattr(
        "api.routers.registry.get_model_version_by_alias",
        lambda *a, **k: _model_version(version="2"),
    )

    put = client.put(
        f"{API_V1_PREFIX}/registered-models/demo/aliases/champion",
        json={"version": "2"},
    )
    assert put.status_code == 204
    assert set_calls["args"] == ("demo", "champion", "2")

    get = client.get(
        f"{API_V1_PREFIX}/registered-models/demo/aliases/champion"
    )
    assert get.status_code == 200
    assert get.json()["version"] == "2"


def test_delete_alias_not_found(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    def _raise(*_a, **_k):
        raise ModelVersionNotFoundError(
            "Alias introuvable : 'gone' pour le modèle demo."
        )

    monkeypatch.setattr("api.routers.registry.delete_model_alias", _raise)
    response = client.delete(
        f"{API_V1_PREFIX}/registered-models/demo/aliases/gone"
    )
    assert response.status_code == 404


def test_registry_service_error_maps_500(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    def _raise(*_a, **_k):
        raise ModelArtifactError("Recherche des modèles enregistrés impossible.")

    monkeypatch.setattr(
        "api.routers.registry.search_registered_models",
        _raise,
    )
    response = client.get(f"{API_V1_PREFIX}/registered-models")
    assert response.status_code == 500
    assert response.json()["error"] == "internal_error"
