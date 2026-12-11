"""Tests d'intégration applicative : enregistrement du routeur Registry.

Vérifie uniquement le montage sous ``/api/v1`` via OpenAPI / routes.
Aucun appel MLflow, PostgreSQL ou MinIO.
"""

from __future__ import annotations

from collections import Counter

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.main import API_V1_PREFIX, create_app

_REGISTRY_BASE = f"{API_V1_PREFIX}/registered-models"
_EXPECTED_OPERATIONS = {
    (_REGISTRY_BASE, "post"),
    (_REGISTRY_BASE, "get"),
    (f"{_REGISTRY_BASE}/ensure", "post"),
    (f"{_REGISTRY_BASE}/{{name}}", "get"),
    (f"{_REGISTRY_BASE}/{{name}}/versions", "post"),
    (f"{_REGISTRY_BASE}/{{name}}/versions", "get"),
    (f"{_REGISTRY_BASE}/{{name}}/versions/{{version}}", "get"),
    (f"{_REGISTRY_BASE}/{{name}}/aliases/{{alias}}", "put"),
    (f"{_REGISTRY_BASE}/{{name}}/aliases/{{alias}}", "get"),
    (f"{_REGISTRY_BASE}/{{name}}/aliases/{{alias}}", "delete"),
}


@pytest.fixture
def app() -> FastAPI:
    return create_app()


@pytest.fixture
def client(app: FastAPI) -> TestClient:
    return TestClient(app)


def test_openapi_exposes_all_registry_endpoints(client: TestClient):
    response = client.get("/openapi.json")
    assert response.status_code == 200
    paths = response.json()["paths"]

    assert _REGISTRY_BASE in paths
    assert "post" in paths[_REGISTRY_BASE]
    assert "get" in paths[_REGISTRY_BASE]

    ensure = f"{_REGISTRY_BASE}/ensure"
    assert ensure in paths
    assert "post" in paths[ensure]

    by_name = f"{_REGISTRY_BASE}/{{name}}"
    assert by_name in paths
    assert "get" in paths[by_name]

    versions = f"{_REGISTRY_BASE}/{{name}}/versions"
    assert versions in paths
    assert "post" in paths[versions]
    assert "get" in paths[versions]

    version_detail = f"{_REGISTRY_BASE}/{{name}}/versions/{{version}}"
    assert version_detail in paths
    assert "get" in paths[version_detail]

    alias = f"{_REGISTRY_BASE}/{{name}}/aliases/{{alias}}"
    assert alias in paths
    assert "put" in paths[alias]
    assert "get" in paths[alias]
    assert "delete" in paths[alias]


def test_openapi_includes_registry_tag(client: TestClient):
    payload = client.get("/openapi.json").json()
    tags = {tag["name"]: tag.get("description", "") for tag in payload["tags"]}
    assert "registry" in tags
    assert "ultérieure" not in tags["registry"].lower()


def test_registry_routes_registered_exactly_once(app: FastAPI):
    """Chaque couple (path, method) registry apparaît une seule fois."""
    counts: Counter[tuple[str, str]] = Counter()
    for route in app.routes:
        path = getattr(route, "path", None)
        methods = getattr(route, "methods", None)
        if path is None or not methods:
            continue
        if not path.startswith(_REGISTRY_BASE):
            continue
        for method in methods:
            if method in {"HEAD", "OPTIONS"}:
                continue
            counts[(path, method.lower())] += 1

    assert set(counts) == _EXPECTED_OPERATIONS
    assert all(count == 1 for count in counts.values())
