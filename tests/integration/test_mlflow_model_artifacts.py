"""Tests d'intégration Model & Artifact Management.

Utilisent le Tracking Server Docker réel via ``MLFLOW_TRACKING_URI``.
Couvrent artefacts (upload/download), logging de répertoire modèle,
enregistrement Registry, versions et alias.

Aucun accès MinIO / S3 côté client. Aucun ``docker compose down``.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from uuid import uuid4

import pytest

from model_artifacts.artifacts import (
    download_artifacts,
    list_artifacts,
    log_artifact,
)
from model_artifacts.errors import ModelArtifactValidationError
from model_artifacts.models import log_model_directory, register_logged_model
from model_artifacts.registry import (
    create_model_version,
    get_model_version,
    get_model_version_by_alias,
    set_model_alias,
)
from tracking.client import get_tracking_client
from tracking.experiments import ensure_experiment
from tracking.runs import end_run, start_run

pytestmark = pytest.mark.integration


def _unique_experiment(suffix: str) -> str:
    return f"pytest/model-artifacts/{suffix}-{uuid4().hex}"


def _unique_model_name(suffix: str) -> str:
    # Noms Registry : caractères alphanumériques / underscore / tiret.
    return f"pytest-ma-{suffix}-{uuid4().hex[:12]}"


def _fail_if_unavailable(exc: BaseException) -> None:
    pytest.fail(
        "Le Tracking Server MLflow est indisponible. "
        "Depuis universal-mlops : "
        ".\\scripts\\init_mlflow_postgres.ps1 ; "
        ".\\scripts\\init_mlflow_minio.ps1 ; "
        "docker compose up -d --build mlflow. "
        "Vérifier curl.exe http://127.0.0.1:5000/health. "
        "Aucun volume n'a été supprimé. "
        f"Message : {exc}"
    )


def _write_mlmodel_dir(tmp_path: Path) -> Path:
    """Répertoire modèle MLflow minimal valide (fichier MLmodel requis)."""
    model_dir = tmp_path / "ml_model"
    model_dir.mkdir()
    (model_dir / "MLmodel").write_text(
        "\n".join(
            [
                "artifact_path: model",
                "flavors:",
                "  python_function:",
                "    loader_module: mlflow.pyfunc.model",
                "    python_version: '3.12'",
                "model_uuid: 00000000-0000-0000-0000-000000000001",
                "utc_time_created: '2026-01-01 00:00:00.000000'",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (model_dir / "python_model.pkl").write_bytes(b"placeholder-model-bytes")
    return model_dir


@pytest.fixture
def cleanup_registered_model(mlflow_integration_settings):
    """Supprime uniquement les modèles enregistrés créés par le test."""
    tracked: list[str] = []

    def track(name: str) -> str:
        tracked.append(name)
        return name

    yield track

    client = get_tracking_client(mlflow_integration_settings)
    for name in reversed(tracked):
        try:
            client.delete_registered_model(name)
        except Exception as exc:
            warnings.warn(
                "Nettoyage modèle enregistré incomplet "
                f"(name={name}): {exc}",
                stacklevel=1,
            )


def test_artifact_upload_list_download_roundtrip(
    mlflow_integration_settings,
    cleanup_mlflow_experiment,
    tmp_path: Path,
):
    """log_artifact → list_artifacts → download_artifacts via le proxy."""
    name = _unique_experiment("artifacts")
    try:
        experiment_id = ensure_experiment(
            name, settings=mlflow_integration_settings
        )
    except Exception as exc:
        _fail_if_unavailable(exc)

    cleanup_mlflow_experiment(experiment_id)

    run = start_run(
        experiment_id=experiment_id,
        run_name="artifact-roundtrip",
        tags={"suite": "integration", "owner": "sabrine"},
        settings=mlflow_integration_settings,
    )
    run_id = run.info.run_id

    local = tmp_path / "report.txt"
    local.write_text("artifact-proxy-ok", encoding="utf-8")
    log_artifact(
        run_id,
        str(local),
        artifact_path="reports",
        settings=mlflow_integration_settings,
    )

    listed = list_artifacts(
        run_id,
        path="reports",
        settings=mlflow_integration_settings,
    )
    paths = {item.path for item in listed}
    assert any(p.endswith("report.txt") for p in paths)

    dest_dir = tmp_path / "downloaded"
    dest_dir.mkdir()
    downloaded = download_artifacts(
        run_id,
        "reports/report.txt",
        dst_path=str(dest_dir),
        settings=mlflow_integration_settings,
    )
    content = Path(downloaded).read_text(encoding="utf-8")
    assert content == "artifact-proxy-ok"

    end_run(run_id, status="FINISHED", settings=mlflow_integration_settings)


def test_model_directory_register_version_and_alias(
    mlflow_integration_settings,
    cleanup_mlflow_experiment,
    cleanup_registered_model,
    tmp_path: Path,
):
    """log_model_directory → register → get version → alias champion."""
    exp_name = _unique_experiment("registry")
    model_name = _unique_model_name("reg")
    cleanup_registered_model(model_name)

    try:
        experiment_id = ensure_experiment(
            exp_name, settings=mlflow_integration_settings
        )
    except Exception as exc:
        _fail_if_unavailable(exc)

    cleanup_mlflow_experiment(experiment_id)

    run = start_run(
        experiment_id=experiment_id,
        run_name="model-register",
        tags={"suite": "integration", "owner": "sabrine"},
        settings=mlflow_integration_settings,
    )
    run_id = run.info.run_id

    model_dir = _write_mlmodel_dir(tmp_path)
    model_uri = log_model_directory(
        run_id,
        str(model_dir),
        artifact_path="model",
        settings=mlflow_integration_settings,
    )
    assert model_uri == f"runs:/{run_id}/model"

    end_run(run_id, status="FINISHED", settings=mlflow_integration_settings)

    version = register_logged_model(
        run_id,
        model_uri=model_uri,
        registered_model_name=model_name,
        tags={"suite": "integration"},
        description="integration model artifacts",
        settings=mlflow_integration_settings,
    )
    assert version.name == model_name
    assert str(version.version)

    loaded = get_model_version(
        model_name,
        str(version.version),
        settings=mlflow_integration_settings,
    )
    assert loaded.name == model_name
    assert str(loaded.version) == str(version.version)

    set_model_alias(
        model_name,
        "champion",
        str(version.version),
        settings=mlflow_integration_settings,
    )
    by_alias = get_model_version_by_alias(
        model_name,
        "champion",
        settings=mlflow_integration_settings,
    )
    assert str(by_alias.version) == str(version.version)


def test_create_model_version_rejects_s3_source(
    mlflow_integration_settings,
):
    """Les URI s3:// sont refusées avant tout appel réseau Registry."""
    with pytest.raises(ModelArtifactValidationError, match="refusée"):
        create_model_version(
            "pytest-should-not-create",
            "s3://mlflow-artifacts/models/x",
            settings=mlflow_integration_settings,
        )
