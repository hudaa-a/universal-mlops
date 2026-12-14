"""Tests unitaires des opérations d'artefacts (MlflowClient simulé)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from mlflow.entities import FileInfo
from mlflow.exceptions import RESOURCE_DOES_NOT_EXIST, MlflowException

from model_artifacts.artifacts import (
    download_artifacts,
    list_artifacts,
    log_artifact,
    log_artifacts,
)
from model_artifacts.errors import (
    ArtifactNotFoundError,
    ModelArtifactError,
    ModelArtifactValidationError,
)
from tracking.config import MlflowSettings


def _settings() -> MlflowSettings:
    return MlflowSettings(tracking_uri="http://127.0.0.1:5000")


def _client_patch(client: MagicMock):
    return patch(
        "model_artifacts.artifacts.get_tracking_client",
        return_value=client,
    )


def test_log_artifact_calls_client(tmp_path: Path):
    local = tmp_path / "metrics.json"
    local.write_text("{}", encoding="utf-8")
    client = MagicMock()
    with _client_patch(client):
        log_artifact(
            "run-1",
            str(local),
            artifact_path="reports",
            settings=_settings(),
        )
    client.log_artifact.assert_called_once_with(
        "run-1",
        str(local),
        artifact_path="reports",
    )


def test_log_artifacts_calls_client(tmp_path: Path):
    folder = tmp_path / "bundle"
    folder.mkdir()
    (folder / "a.txt").write_text("a", encoding="utf-8")
    client = MagicMock()
    with _client_patch(client):
        log_artifacts(
            "run-1",
            str(folder),
            artifact_path="out",
            settings=_settings(),
        )
    client.log_artifacts.assert_called_once_with(
        "run-1",
        str(folder),
        artifact_path="out",
    )


def test_list_artifacts_returns_file_infos():
    client = MagicMock()
    expected = [FileInfo("reports/a.txt", False, 12)]
    client.list_artifacts.return_value = expected
    with _client_patch(client):
        result = list_artifacts(
            "run-1",
            path="reports",
            settings=_settings(),
        )
    assert result == expected
    client.list_artifacts.assert_called_once_with("run-1", path="reports")


def test_download_artifacts_returns_local_path(tmp_path: Path):
    client = MagicMock()
    dest = str(tmp_path / "downloaded.txt")
    client.download_artifacts.return_value = dest
    with _client_patch(client):
        result = download_artifacts(
            "run-1",
            "reports/a.txt",
            dst_path=str(tmp_path),
            settings=_settings(),
        )
    assert result == dest
    client.download_artifacts.assert_called_once_with(
        "run-1",
        "reports/a.txt",
        dst_path=str(tmp_path),
    )


@pytest.mark.parametrize("run_id", ["", "   ", None])
def test_log_artifact_rejects_invalid_run_id(run_id, tmp_path: Path):
    local = tmp_path / "f.txt"
    local.write_text("x", encoding="utf-8")
    with pytest.raises(ModelArtifactValidationError):
        if run_id is None:
            log_artifact(None, str(local), settings=_settings())  # type: ignore[arg-type]
        else:
            log_artifact(run_id, str(local), settings=_settings())


def test_log_artifact_rejects_missing_file(tmp_path: Path):
    missing = tmp_path / "missing.txt"
    with pytest.raises(ModelArtifactValidationError, match="introuvable"):
        log_artifact("run-1", str(missing), settings=_settings())


def test_log_artifacts_rejects_missing_directory(tmp_path: Path):
    missing = tmp_path / "missing-dir"
    with pytest.raises(ModelArtifactValidationError, match="introuvable"):
        log_artifacts("run-1", str(missing), settings=_settings())


def test_log_artifact_rejects_blank_artifact_path(tmp_path: Path):
    local = tmp_path / "f.txt"
    local.write_text("x", encoding="utf-8")
    with pytest.raises(ModelArtifactValidationError, match="vide"):
        log_artifact(
            "run-1",
            str(local),
            artifact_path="  ",
            settings=_settings(),
        )


def test_download_artifacts_rejects_blank_path():
    with pytest.raises(ModelArtifactValidationError, match="obligatoire"):
        download_artifacts("run-1", "  ", settings=_settings())


def test_log_artifact_maps_missing_run():
    client = MagicMock()
    client.log_artifact.side_effect = MlflowException(
        "missing",
        error_code=RESOURCE_DOES_NOT_EXIST,
    )
    with (
        _client_patch(client),
        patch(
            "model_artifacts.artifacts._validate_existing_file",
            return_value="/tmp/f.txt",
        ),
    ):
        with pytest.raises(ArtifactNotFoundError, match="Run introuvable"):
            log_artifact("missing-run", "/tmp/f.txt", settings=_settings())


def test_download_artifacts_maps_not_found():
    client = MagicMock()
    client.download_artifacts.side_effect = MlflowException(
        "missing artifact",
        error_code=RESOURCE_DOES_NOT_EXIST,
    )
    with _client_patch(client):
        with pytest.raises(ArtifactNotFoundError, match="Artefact introuvable"):
            download_artifacts(
                "run-1",
                "reports/missing.txt",
                settings=_settings(),
            )


def test_list_artifacts_wraps_unexpected_errors():
    client = MagicMock()
    client.list_artifacts.side_effect = RuntimeError("boom")
    with _client_patch(client):
        with pytest.raises(ModelArtifactError, match="Listing") as caught:
            list_artifacts("run-1", settings=_settings())
    assert isinstance(caught.value.__cause__, RuntimeError)


def test_artifact_helpers_do_not_import_storage():
    """Garantit l'absence de couplage MinIO / storage / Fluent."""
    import model_artifacts.artifacts as mod

    source_lines = [
        line
        for line in Path(mod.__file__).read_text(encoding="utf-8").splitlines()
        if line.lstrip().startswith(("import ", "from "))
    ]
    joined = "\n".join(source_lines).lower()
    assert "storage" not in joined
    assert "minio" not in joined
    assert "boto3" not in joined
    assert "mlflow.sklearn" not in joined
    assert "mlflow.set_tracking_uri" not in joined
