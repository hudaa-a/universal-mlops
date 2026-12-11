"""Tests d'intégration applicative : enregistrement du routeur Artifacts.

Vérifie uniquement le montage sous ``/api/v1`` via OpenAPI / routes.
Aucun appel MLflow, PostgreSQL ou MinIO.
"""

from __future__ import annotations

from collections import Counter

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.main import API_V1_PREFIX, create_app

_RUNS_BASE = f"{API_V1_PREFIX}/runs"
_EXPECTED_ARTIFACT_OPERATIONS = {
    (f"{_RUNS_BASE}/{{run_id}}/artifacts", "get"),
    (f"{_RUNS_BASE}/{{run_id}}/artifacts", "post"),
    (f"{_RUNS_BASE}/{{run_id}}/artifacts/download", "get"),
    (f"{_RUNS_BASE}/{{run_id}}/models", "post"),
    (f"{_RUNS_BASE}/{{run_id}}/models/register", "post"),
}
_EXPECTED_RUNS_CORE_OPERATIONS = {
    (_RUNS_BASE, "post"),
    (f"{_RUNS_BASE}/search", "post"),
    (f"{_RUNS_BASE}/{{run_id}}", "get"),
    (f"{_RUNS_BASE}/{{run_id}}/end", "post"),
    (f"{_RUNS_BASE}/{{run_id}}/params", "post"),
    (f"{_RUNS_BASE}/{{run_id}}/metrics", "post"),
    (f"{_RUNS_BASE}/{{run_id}}/tags", "post"),
}


@pytest.fixture
def app() -> FastAPI:
    return create_app()


@pytest.fixture
def client(app: FastAPI) -> TestClient:
    return TestClient(app)


def test_openapi_exposes_all_artifact_endpoints(client: TestClient):
    response = client.get("/openapi.json")
    assert response.status_code == 200
    paths = response.json()["paths"]

    artifacts = f"{_RUNS_BASE}/{{run_id}}/artifacts"
    assert artifacts in paths
    assert "get" in paths[artifacts]
    assert "post" in paths[artifacts]

    download = f"{_RUNS_BASE}/{{run_id}}/artifacts/download"
    assert download in paths
    assert "get" in paths[download]

    models = f"{_RUNS_BASE}/{{run_id}}/models"
    assert models in paths
    assert "post" in paths[models]

    register = f"{_RUNS_BASE}/{{run_id}}/models/register"
    assert register in paths
    assert "post" in paths[register]


def test_openapi_includes_artifacts_tag(client: TestClient):
    payload = client.get("/openapi.json").json()
    tags = {tag["name"]: tag.get("description", "") for tag in payload["tags"]}
    assert "artifacts" in tags
    assert "ultérieure" not in tags["artifacts"].lower()


def test_artifact_routes_registered_exactly_once(app: FastAPI):
    """Chaque couple (path, method) artifacts apparaît une seule fois."""
    counts: Counter[tuple[str, str]] = Counter()
    for route in app.routes:
        path = getattr(route, "path", None)
        methods = getattr(route, "methods", None)
        if path is None or not methods:
            continue
        for method in methods:
            if method in {"HEAD", "OPTIONS"}:
                continue
            key = (path, method.lower())
            if key in _EXPECTED_ARTIFACT_OPERATIONS:
                counts[key] += 1

    assert set(counts) == _EXPECTED_ARTIFACT_OPERATIONS
    assert all(count == 1 for count in counts.values())


def test_runs_core_routes_remain_available(client: TestClient, app: FastAPI):
    """Les routes Runs historiques restent exposées après l'intégration Artifacts."""
    paths = client.get("/openapi.json").json()["paths"]
    assert _RUNS_BASE in paths
    assert "post" in paths[_RUNS_BASE]
    assert f"{_RUNS_BASE}/search" in paths
    assert "post" in paths[f"{_RUNS_BASE}/search"]
    assert f"{_RUNS_BASE}/{{run_id}}" in paths
    assert "get" in paths[f"{_RUNS_BASE}/{{run_id}}"]

    counts: Counter[tuple[str, str]] = Counter()
    for route in app.routes:
        path = getattr(route, "path", None)
        methods = getattr(route, "methods", None)
        if path is None or not methods:
            continue
        for method in methods:
            if method in {"HEAD", "OPTIONS"}:
                continue
            key = (path, method.lower())
            if key in _EXPECTED_RUNS_CORE_OPERATIONS:
                counts[key] += 1

    assert set(counts) == _EXPECTED_RUNS_CORE_OPERATIONS
    assert all(count == 1 for count in counts.values())
