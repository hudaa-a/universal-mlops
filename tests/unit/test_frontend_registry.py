"""Unit tests for frontend.services.registry (mocked ApiClient)."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock
from urllib.parse import quote

import pytest

FRONTEND_ROOT = Path(__file__).resolve().parents[2] / "frontend"
if str(FRONTEND_ROOT) not in sys.path:
    sys.path.insert(0, str(FRONTEND_ROOT))

from services.api_client import ApiError  # noqa: E402
from services.registry import (  # noqa: E402
    create_model_version,
    create_registered_model,
    delete_model_alias,
    ensure_registered_model,
    filter_registered_models_by_name,
    get_model_alias,
    get_model_version,
    get_registered_model,
    list_model_versions,
    list_registered_models,
    model_version_from_payload,
    model_versions_as_table_rows,
    register_logged_model,
    registered_model_from_payload,
    registered_models_as_table_rows,
    set_model_alias,
)


def _model_payload(**overrides):
    values = {
        "name": "churn-classifier",
        "creation_timestamp": 1_700_000_000_000,
        "last_updated_timestamp": 1_700_000_000_100,
        "description": "Baseline churn model",
        "tags": {"team": "mlops"},
        "aliases": {"champion": "2", "challenger": "1"},
    }
    values.update(overrides)
    return values


def _version_payload(**overrides):
    values = {
        "name": "churn-classifier",
        "version": "2",
        "creation_timestamp": 1_700_000_000_050,
        "last_updated_timestamp": 1_700_000_000_080,
        "description": "Tuned xgb",
        "user_id": "mlops",
        "source": "runs:/abc123/model",
        "run_id": "abc123",
        "status": "READY",
        "tags": {"framework": "sklearn"},
        "aliases": ["champion"],
    }
    values.update(overrides)
    return values


def test_registered_model_from_payload_parses():
    model = registered_model_from_payload(_model_payload())
    assert model.name == "churn-classifier"
    assert model.tags["team"] == "mlops"
    assert model.aliases["champion"] == "2"
    assert model.description == "Baseline churn model"


def test_registered_model_from_payload_defaults_empty_maps():
    model = registered_model_from_payload({"name": "only-name"})
    assert model.tags == {}
    assert model.aliases == {}
    assert model.creation_timestamp is None


def test_registered_model_from_payload_rejects_incomplete():
    with pytest.raises(ApiError, match="Incomplete"):
        registered_model_from_payload({"description": "no-name"})
    with pytest.raises(ApiError, match="Unexpected registered-model"):
        registered_model_from_payload(["not", "a", "dict"])
    with pytest.raises(ApiError, match="Unexpected registered-model tags"):
        registered_model_from_payload({"name": "x", "tags": ["bad"]})


def test_model_version_from_payload_parses():
    version = model_version_from_payload(_version_payload())
    assert version.version == "2"
    assert version.run_id == "abc123"
    assert version.aliases == ["champion"]
    assert version.tags["framework"] == "sklearn"


def test_model_version_from_payload_rejects_incomplete():
    with pytest.raises(ApiError, match="Incomplete"):
        model_version_from_payload({"name": "only-name"})
    with pytest.raises(ApiError, match="Unexpected model-version aliases"):
        model_version_from_payload(
            _version_payload(aliases={"champion": "1"})
        )


def test_list_registered_models_empty():
    client = MagicMock()
    client.get.return_value = {"items": []}
    assert list_registered_models(client) == []
    client.get.assert_called_once_with(
        "/api/v1/registered-models",
        params={"max_results": 100},
    )


def test_list_registered_models_success():
    client = MagicMock()
    client.get.return_value = {"items": [_model_payload()]}
    models = list_registered_models(
        client,
        filter_string="name='churn-classifier'",
        max_results=50,
    )
    assert len(models) == 1
    assert models[0].name == "churn-classifier"
    client.get.assert_called_once_with(
        "/api/v1/registered-models",
        params={
            "max_results": 50,
            "filter_string": "name='churn-classifier'",
        },
    )


def test_list_registered_models_rejects_non_object():
    client = MagicMock()
    client.get.return_value = []
    with pytest.raises(ApiError, match="Unexpected registered-model list"):
        list_registered_models(client)


def test_list_registered_models_rejects_missing_items():
    client = MagicMock()
    client.get.return_value = {"models": []}
    with pytest.raises(ApiError, match="Unexpected registered-model list"):
        list_registered_models(client)


def test_get_registered_model():
    client = MagicMock()
    client.get.return_value = _model_payload()
    model = get_registered_model(client, "churn-classifier")
    assert model.name == "churn-classifier"
    client.get.assert_called_once_with(
        "/api/v1/registered-models/churn-classifier"
    )


def test_get_registered_model_requires_name():
    client = MagicMock()
    with pytest.raises(ApiError, match="Model name is required"):
        get_registered_model(client, "  ")
    client.get.assert_not_called()


def test_create_registered_model():
    client = MagicMock()
    client.post.return_value = _model_payload()
    model = create_registered_model(
        client,
        name="churn-classifier",
        tags={"team": "mlops"},
        description="Baseline churn model",
    )
    assert model.name == "churn-classifier"
    client.post.assert_called_once_with(
        "/api/v1/registered-models",
        json={
            "name": "churn-classifier",
            "tags": {"team": "mlops"},
            "description": "Baseline churn model",
        },
    )


def test_ensure_registered_model():
    client = MagicMock()
    client.post.return_value = _model_payload()
    model = ensure_registered_model(client, name="churn-classifier")
    assert model.name == "churn-classifier"
    client.post.assert_called_once_with(
        "/api/v1/registered-models/ensure",
        json={"name": "churn-classifier"},
    )


def test_create_model_version_success():
    client = MagicMock()
    client.post.return_value = _version_payload()
    version = create_model_version(
        client,
        "churn-classifier",
        source="runs:/abc123/model",
        run_id="abc123",
        tags={"framework": "sklearn"},
        description="Tuned xgb",
        await_creation_for=120,
    )
    assert version.version == "2"
    client.post.assert_called_once_with(
        "/api/v1/registered-models/churn-classifier/versions",
        json={
            "source": "runs:/abc123/model",
            "await_creation_for": 120,
            "run_id": "abc123",
            "tags": {"framework": "sklearn"},
            "description": "Tuned xgb",
        },
    )


def test_create_model_version_rejects_non_runs_source():
    client = MagicMock()
    with pytest.raises(ApiError, match="runs:/"):
        create_model_version(
            client,
            "churn-classifier",
            source="s3://bucket/model",
        )
    client.post.assert_not_called()


def test_list_model_versions():
    client = MagicMock()
    client.get.return_value = {"items": [_version_payload()]}
    versions = list_model_versions(
        client,
        "churn-classifier",
        max_results=25,
        order_by=["version_number DESC"],
    )
    assert len(versions) == 1
    client.get.assert_called_once_with(
        "/api/v1/registered-models/churn-classifier/versions",
        params={
            "max_results": 25,
            "order_by": ["version_number DESC"],
        },
    )


def test_list_model_versions_empty():
    client = MagicMock()
    client.get.return_value = {"items": []}
    assert list_model_versions(client, "churn-classifier") == []


def test_list_model_versions_rejects_bad_payload():
    client = MagicMock()
    client.get.return_value = [_version_payload()]
    with pytest.raises(ApiError, match="Unexpected model-version list"):
        list_model_versions(client, "churn-classifier")


def test_get_model_version():
    client = MagicMock()
    client.get.return_value = _version_payload()
    version = get_model_version(client, "churn-classifier", "2")
    assert version.version == "2"
    client.get.assert_called_once_with(
        "/api/v1/registered-models/churn-classifier/versions/2"
    )


def test_set_model_alias():
    client = MagicMock()
    client.request.return_value = None
    set_model_alias(
        client,
        "churn-classifier",
        "champion",
        version="2",
    )
    client.request.assert_called_once_with(
        "PUT",
        "/api/v1/registered-models/churn-classifier/aliases/champion",
        json={"version": "2"},
    )


def test_get_model_alias():
    client = MagicMock()
    client.get.return_value = _version_payload()
    version = get_model_alias(client, "churn-classifier", "champion")
    assert version.version == "2"
    client.get.assert_called_once_with(
        "/api/v1/registered-models/churn-classifier/aliases/champion"
    )


def test_delete_model_alias():
    client = MagicMock()
    client.request.return_value = None
    delete_model_alias(client, "churn-classifier", "champion")
    client.request.assert_called_once_with(
        "DELETE",
        "/api/v1/registered-models/churn-classifier/aliases/champion",
    )


def test_register_logged_model():
    client = MagicMock()
    client.post.return_value = _version_payload()
    version = register_logged_model(
        client,
        "abc123",
        registered_model_name="churn-classifier",
        model_uri="runs:/abc123/model",
        artifact_path="model",
        await_creation_for=60,
        tags={"origin": "ui"},
        description="from run",
    )
    assert version.name == "churn-classifier"
    client.post.assert_called_once_with(
        "/api/v1/runs/abc123/models/register",
        json={
            "registered_model_name": "churn-classifier",
            "artifact_path": "model",
            "await_creation_for": 60,
            "model_uri": "runs:/abc123/model",
            "tags": {"origin": "ui"},
            "description": "from run",
        },
    )


def test_register_logged_model_requires_run_id():
    client = MagicMock()
    with pytest.raises(ApiError, match="run_id is required"):
        register_logged_model(
            client,
            " ",
            registered_model_name="churn-classifier",
        )
    client.post.assert_not_called()


def test_url_encoding_for_model_name_and_alias():
    client = MagicMock()
    client.get.return_value = _model_payload(name="acme/model v1")
    name = "acme/model v1"
    encoded = quote(name, safe="")
    get_registered_model(client, name)
    client.get.assert_called_with(f"/api/v1/registered-models/{encoded}")

    client.get.return_value = _version_payload()
    alias = "prod/live"
    get_model_alias(client, name, alias)
    client.get.assert_called_with(
        f"/api/v1/registered-models/{encoded}/aliases/{quote(alias, safe='')}"
    )

    client.request.return_value = None
    set_model_alias(client, name, alias, version="3")
    client.request.assert_called_with(
        "PUT",
        f"/api/v1/registered-models/{encoded}/aliases/{quote(alias, safe='')}",
        json={"version": "3"},
    )

    delete_model_alias(client, name, alias)
    client.request.assert_called_with(
        "DELETE",
        f"/api/v1/registered-models/{encoded}/aliases/{quote(alias, safe='')}",
    )


def test_api_error_propagates_from_client():
    client = MagicMock()
    client.get.side_effect = ApiError("Cannot reach API", status_code=None)
    with pytest.raises(ApiError, match="Cannot reach API"):
        list_registered_models(client)


def test_filter_and_table_helpers():
    models = [
        registered_model_from_payload(_model_payload(name="alpha")),
        registered_model_from_payload(_model_payload(name="beta-churn")),
    ]
    filtered = filter_registered_models_by_name(models, "churn")
    assert [item.name for item in filtered] == ["beta-churn"]
    rows = registered_models_as_table_rows(models)
    assert rows[0]["name"] == "alpha"
    assert rows[0]["aliases_count"] == 2

    versions = [model_version_from_payload(_version_payload())]
    version_rows = model_versions_as_table_rows(versions)
    assert version_rows[0]["version"] == "2"
    assert "champion" in version_rows[0]["aliases"]
