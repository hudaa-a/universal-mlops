"""Logging de modèles MLflow (répertoires Model) et aide à l'enregistrement.

``log_model_directory`` attend un **répertoire modèle MLflow valide**
(contenant un fichier ``MLmodel``), pas un fichier modèle arbitraire
ni un dossier quelconque. Aucun algorithme / framework n'est imposé.

L'enregistrement Registry réutilise ``registry`` et n'accepte que des
URI ``runs:/...`` (proxy Tracking Server).
"""

from __future__ import annotations

from pathlib import Path

from mlflow.entities.model_registry import ModelVersion

from model_artifacts.artifacts import log_artifacts
from model_artifacts.errors import ModelArtifactError, ModelArtifactValidationError
from model_artifacts.registry import (
    create_model_version,
    ensure_registered_model,
    validate_runs_artifact_uri,
)
from tracking.config import MlflowSettings

_MLMODEL_FILENAME = "MLmodel"


def log_model_directory(
    run_id: str,
    local_model_dir: str,
    *,
    artifact_path: str = "model",
    settings: MlflowSettings | None = None,
) -> str:
    """Enregistre un répertoire modèle MLflow comme artefact du run.

    Le dossier ``local_model_dir`` doit être un répertoire modèle MLflow
    valide : il **doit** contenir un fichier ``MLmodel`` à la racine.
    Les fichiers arbitraires (``.pkl``, ``.joblib``, etc.) ou dossiers
    sans ``MLmodel`` sont refusés.

    Retourne l'URI ``runs:/<run_id>/<artifact_path>`` utilisable pour
    ``create_model_version`` / ``register_logged_model``.
    """
    validated_run_id = _validate_run_id(run_id)
    validated_dir = _validate_mlflow_model_directory(local_model_dir)
    validated_artifact_path = _validate_artifact_path(artifact_path)

    try:
        log_artifacts(
            validated_run_id,
            validated_dir,
            artifact_path=validated_artifact_path,
            settings=settings,
        )
    except ModelArtifactValidationError:
        raise
    except ModelArtifactError:
        raise
    except Exception as exc:
        raise ModelArtifactError(
            "Logging du répertoire modèle MLflow impossible."
        ) from exc

    return f"runs:/{validated_run_id}/{validated_artifact_path}"


def register_logged_model(
    run_id: str,
    *,
    model_uri: str | None = None,
    artifact_path: str = "model",
    registered_model_name: str,
    await_creation_for: int = 300,
    tags: dict[str, str] | None = None,
    description: str | None = None,
    settings: MlflowSettings | None = None,
) -> ModelVersion:
    """Enregistre dans le Model Registry un modèle déjà loggé sur un run.

    Si ``model_uri`` est omis, utilise ``runs:/<run_id>/<artifact_path>``.
    Seules les URI ``runs:/...`` sont acceptées.
    """
    validated_run_id = _validate_run_id(run_id)
    validated_artifact_path = _validate_artifact_path(artifact_path)
    if model_uri is None:
        resolved_uri = f"runs:/{validated_run_id}/{validated_artifact_path}"
    else:
        resolved_uri = validate_runs_artifact_uri(model_uri)

    ensure_registered_model(
        registered_model_name,
        settings=settings,
    )
    return create_model_version(
        registered_model_name,
        resolved_uri,
        run_id=validated_run_id,
        tags=tags,
        description=description,
        await_creation_for=await_creation_for,
        settings=settings,
    )


def _validate_run_id(run_id: str) -> str:
    if not isinstance(run_id, str):
        raise ModelArtifactValidationError(
            "run_id doit être une chaîne de caractères."
        )
    cleaned = run_id.strip()
    if not cleaned:
        raise ModelArtifactValidationError("run_id est obligatoire.")
    return cleaned


def _validate_artifact_path(artifact_path: str) -> str:
    if not isinstance(artifact_path, str):
        raise ModelArtifactValidationError(
            "artifact_path doit être une chaîne de caractères."
        )
    cleaned = artifact_path.strip().strip("/")
    if not cleaned:
        raise ModelArtifactValidationError(
            "artifact_path ne peut pas être vide."
        )
    if "\\" in cleaned:
        raise ModelArtifactValidationError(
            "artifact_path doit utiliser des séparateurs '/'."
        )
    return cleaned


def _validate_mlflow_model_directory(local_model_dir: str) -> str:
    if not isinstance(local_model_dir, str):
        raise ModelArtifactValidationError(
            "local_model_dir doit être une chaîne de caractères."
        )
    cleaned = local_model_dir.strip()
    if not cleaned:
        raise ModelArtifactValidationError("local_model_dir est obligatoire.")

    path = Path(cleaned)
    if not path.is_dir():
        raise ModelArtifactValidationError(
            f"Répertoire modèle introuvable : {cleaned}."
        )

    mlmodel = path / _MLMODEL_FILENAME
    if not mlmodel.is_file():
        raise ModelArtifactValidationError(
            "Répertoire modèle MLflow invalide : fichier MLmodel manquant. "
            "log_model_directory attend un répertoire modèle MLflow valide, "
            "pas un fichier ou dossier arbitraire."
        )
    return str(path)
