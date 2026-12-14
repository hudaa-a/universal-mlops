"""Tests unitaires du logging de répertoires modèles MLflow."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from model_artifacts.errors import ModelArtifactValidationError
from model_artifacts.models import log_model_directory, register_logged_model
from tracking.config import MlflowSettings


def _settings() -> MlflowSettings:
    return MlflowSettings(tracking_uri="http://127.0.0.1:5000")


def _make_mlmodel_dir(tmp_path: Path) -> Path:
    model_dir = tmp_path / "ml_model"
    model_dir.mkdir()
    (model_dir / "MLmodel").write_text(
        "artifact_path: model\nflavors: {}\n",
        encoding="utf-8",
    )
    (model_dir / "conda.yaml").write_text("name: env\n", encoding="utf-8")
    return model_dir


def test_log_model_directory_requires_mlmodel_file(tmp_path: Path):
    bare = tmp_path / "not-a-model"
    bare.mkdir()
    (bare / "weights.pkl").write_bytes(b"raw")
    with pytest.raises(ModelArtifactValidationError, match="MLmodel"):
        log_model_directory("run-1", str(bare), settings=_settings())


def test_log_model_directory_rejects_missing_dir(tmp_path: Path):
    missing = tmp_path / "missing"
    with pytest.raises(ModelArtifactValidationError, match="introuvable"):
        log_model_directory("run-1", str(missing), settings=_settings())


def test_log_model_directory_logs_and_returns_runs_uri(tmp_path: Path):
    model_dir = _make_mlmodel_dir(tmp_path)
    with patch("model_artifacts.models.log_artifacts") as log_arts:
        uri = log_model_directory(
            "run-abc",
            str(model_dir),
            artifact_path="model",
            settings=_settings(),
        )
    assert uri == "runs:/run-abc/model"
    log_arts.assert_called_once_with(
        "run-abc",
        str(model_dir),
        artifact_path="model",
        settings=_settings(),
    )


def test_log_model_directory_rejects_blank_artifact_path(tmp_path: Path):
    model_dir = _make_mlmodel_dir(tmp_path)
    with pytest.raises(ModelArtifactValidationError, match="vide"):
        log_model_directory(
            "run-1",
            str(model_dir),
            artifact_path="  ",
            settings=_settings(),
        )


def test_register_logged_model_uses_default_runs_uri():
    expected = MagicMock(name="ModelVersion")
    with (
        patch(
            "model_artifacts.models.ensure_registered_model",
        ) as ensure,
        patch(
            "model_artifacts.models.create_model_version",
            return_value=expected,
        ) as create_version,
    ):
        result = register_logged_model(
            "run-abc",
            registered_model_name="demo-model",
            settings=_settings(),
        )
    assert result is expected
    ensure.assert_called_once_with("demo-model", settings=_settings())
    create_version.assert_called_once_with(
        "demo-model",
        "runs:/run-abc/model",
        run_id="run-abc",
        tags=None,
        description=None,
        await_creation_for=300,
        settings=_settings(),
    )


def test_register_logged_model_rejects_s3_uri():
    with pytest.raises(ModelArtifactValidationError, match="refusée"):
        register_logged_model(
            "run-abc",
            model_uri="s3://mlflow-artifacts/models/x",
            registered_model_name="demo-model",
            settings=_settings(),
        )
