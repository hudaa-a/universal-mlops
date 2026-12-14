"""Tests unitaires du Model Registry (MlflowClient simulé)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from mlflow.exceptions import (
    RESOURCE_ALREADY_EXISTS,
    RESOURCE_DOES_NOT_EXIST,
    MlflowException,
)

from model_artifacts.errors import (
    ModelArtifactError,
    ModelArtifactValidationError,
    ModelVersionNotFoundError,
    RegisteredModelNotFoundError,
)
from model_artifacts.registry import (
    create_model_version,
    create_registered_model,
    delete_model_alias,
    ensure_registered_model,
    get_model_version,
    get_model_version_by_alias,
    get_registered_model,
    search_model_versions,
    search_registered_models,
    set_model_alias,
    validate_runs_artifact_uri,
)
from tracking.config import MlflowSettings


def _settings() -> MlflowSettings:
    return MlflowSettings(tracking_uri="http://127.0.0.1:5000")


def _client_patch(client: MagicMock):
    return patch(
        "model_artifacts.registry.get_tracking_client",
        return_value=client,
    )


@pytest.mark.parametrize(
    "uri",
    [
        "runs:/abc123/model",
        "runs:/abc123/models/classifier",
        "  runs:/abc123/model  ",
    ],
)
def test_validate_runs_artifact_uri_accepts_runs(uri):
    result = validate_runs_artifact_uri(uri)
    assert result.startswith("runs:/")
    assert "/model" in result or "/models/" in result


@pytest.mark.parametrize(
    "uri",
    [
        "s3://bucket/path",
        "s3a://bucket/path",
        "minio://bucket/path",
        "file:///tmp/model",
        "http://example.com/model",
        "mlflow-artifacts:/0/model",
        "runs:/only-run-id",
        "runs:/",
        "",
        "   ",
    ],
)
def test_validate_runs_artifact_uri_rejects_invalid(uri):
    with pytest.raises(ModelArtifactValidationError):
        validate_runs_artifact_uri(uri)


def test_create_model_version_rejects_s3_before_client_call():
    client = MagicMock()
    with _client_patch(client):
        with pytest.raises(ModelArtifactValidationError, match="refusée"):
            create_model_version(
                "demo",
                "s3://mlflow-artifacts/x",
                run_id="run-1",
                settings=_settings(),
            )
    client.create_model_version.assert_not_called()


def test_create_model_version_calls_client_with_runs_uri():
    client = MagicMock()
    expected = MagicMock(name="ModelVersion")
    client.create_model_version.return_value = expected
    with _client_patch(client):
        result = create_model_version(
            "demo",
            "runs:/run-1/model",
            run_id="run-1",
            settings=_settings(),
        )
    assert result is expected
    client.create_model_version.assert_called_once()
    args, kwargs = client.create_model_version.call_args
    assert args[0] == "demo"
    assert args[1] == "runs:/run-1/model"
    assert kwargs["run_id"] == "run-1"


def test_create_registered_model_maps_already_exists():
    client = MagicMock()
    client.create_registered_model.side_effect = MlflowException(
        "exists",
        error_code=RESOURCE_ALREADY_EXISTS,
    )
    with _client_patch(client):
        with pytest.raises(ModelArtifactValidationError, match="existe déjà"):
            create_registered_model("demo", settings=_settings())


def test_get_registered_model_maps_not_found():
    client = MagicMock()
    client.get_registered_model.side_effect = MlflowException(
        "missing",
        error_code=RESOURCE_DOES_NOT_EXIST,
    )
    with _client_patch(client):
        with pytest.raises(RegisteredModelNotFoundError):
            get_registered_model("missing", settings=_settings())


def test_ensure_registered_model_returns_existing():
    client = MagicMock()
    existing = MagicMock(name="RegisteredModel")
    client.get_registered_model.return_value = existing
    with _client_patch(client):
        result = ensure_registered_model("demo", settings=_settings())
    assert result is existing
    client.create_registered_model.assert_not_called()


def test_ensure_registered_model_creates_when_missing():
    client = MagicMock()
    created = MagicMock(name="RegisteredModel")
    client.get_registered_model.side_effect = MlflowException(
        "missing",
        error_code=RESOURCE_DOES_NOT_EXIST,
    )
    client.create_registered_model.return_value = created
    with _client_patch(client):
        result = ensure_registered_model("demo", settings=_settings())
    assert result is created


def test_get_model_version_maps_not_found():
    client = MagicMock()
    client.get_model_version.side_effect = MlflowException(
        "missing",
        error_code=RESOURCE_DOES_NOT_EXIST,
    )
    with _client_patch(client):
        with pytest.raises(ModelVersionNotFoundError, match="v3"):
            get_model_version("demo", "3", settings=_settings())


def test_set_and_get_alias():
    client = MagicMock()
    version = MagicMock(name="ModelVersion")
    client.get_model_version_by_alias.return_value = version
    with _client_patch(client):
        set_model_alias("demo", "champion", "2", settings=_settings())
        result = get_model_version_by_alias(
            "demo",
            "champion",
            settings=_settings(),
        )
    client.set_registered_model_alias.assert_called_once_with(
        "demo",
        "champion",
        "2",
    )
    assert result is version


def test_delete_model_alias_calls_client():
    client = MagicMock()
    with _client_patch(client):
        delete_model_alias("demo", "champion", settings=_settings())
    client.delete_registered_model_alias.assert_called_once_with(
        "demo",
        "champion",
    )


def test_search_registered_models_wraps_errors():
    client = MagicMock()
    client.search_registered_models.side_effect = RuntimeError("boom")
    with _client_patch(client):
        with pytest.raises(ModelArtifactError, match="Recherche"):
            search_registered_models(settings=_settings())


def test_search_model_versions_calls_client():
    client = MagicMock()
    client.search_model_versions.return_value = []
    with _client_patch(client):
        result = search_model_versions(
            filter_string="name='demo'",
            max_results=10,
            settings=_settings(),
        )
    assert result == []
    client.search_model_versions.assert_called_once_with(
        filter_string="name='demo'",
        max_results=10,
        order_by=None,
    )


def test_set_model_alias_rejects_blank_alias():
    with pytest.raises(ModelArtifactValidationError, match="alias"):
        set_model_alias("demo", "  ", "1", settings=_settings())
