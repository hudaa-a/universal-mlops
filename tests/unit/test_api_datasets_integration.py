"""Tests d'intégration applicative : enregistrement du routeur Datasets.

Vérifie uniquement le montage sous ``/api/v1`` via OpenAPI / routes.
Aucun appel PostgreSQL ou MinIO.
"""

from __future__ import annotations

from collections import Counter

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.main import API_V1_PREFIX, create_app

_DATASETS_BASE = f"{API_V1_PREFIX}/datasets"
_EXPECTED_OPERATIONS = {
    (_DATASETS_BASE, "post"),
    (_DATASETS_BASE, "get"),
    (f"{_DATASETS_BASE}/{{dataset_id}}", "get"),
    (f"{_DATASETS_BASE}/{{dataset_id}}/verify", "post"),
    (f"{_DATASETS_BASE}/{{dataset_id}}/download", "get"),
}


@pytest.fixture
def app() -> FastAPI:
    return create_app()


@pytest.fixture
def client(app: FastAPI) -> TestClient:
    return TestClient(app)


def test_openapi_exposes_all_dataset_endpoints(client: TestClient):
    response = client.get("/openapi.json")
    assert response.status_code == 200
    paths = response.json()["paths"]

    assert _DATASETS_BASE in paths
    assert "post" in paths[_DATASETS_BASE]
    assert "get" in paths[_DATASETS_BASE]

    detail = f"{_DATASETS_BASE}/{{dataset_id}}"
    assert detail in paths
    assert "get" in paths[detail]

    verify = f"{_DATASETS_BASE}/{{dataset_id}}/verify"
    assert verify in paths
    assert "post" in paths[verify]

    download = f"{_DATASETS_BASE}/{{dataset_id}}/download"
    assert download in paths
    assert "get" in paths[download]


def test_openapi_includes_datasets_tag(client: TestClient):
    payload = client.get("/openapi.json").json()
    tags = {tag["name"]: tag.get("description", "") for tag in payload["tags"]}
    assert "datasets" in tags
    assert "ultérieure" not in tags["datasets"].lower()


def test_dataset_routes_registered_exactly_once(app: FastAPI):
    """Chaque couple (path, method) datasets apparaît une seule fois."""
    counts: Counter[tuple[str, str]] = Counter()
    for route in app.routes:
        path = getattr(route, "path", None)
        methods = getattr(route, "methods", None)
        if path is None or not methods:
            continue
        if not path.startswith(_DATASETS_BASE):
            continue
        for method in methods:
            if method in {"HEAD", "OPTIONS"}:
                continue
            counts[(path, method.lower())] += 1

    assert set(counts) == _EXPECTED_OPERATIONS
    assert all(count == 1 for count in counts.values())
