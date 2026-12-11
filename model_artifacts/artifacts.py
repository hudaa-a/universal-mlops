"""Opérations génériques d'artefacts MLflow via MlflowClient.

Les artefacts transitent par le Tracking Server (``--serve-artifacts``).
Aucun accès direct à MinIO / S3 depuis ce module.
"""

from __future__ import annotations

import os
from pathlib import Path

from mlflow.entities import FileInfo
from mlflow.exceptions import RESOURCE_DOES_NOT_EXIST, ErrorCode, MlflowException

from model_artifacts.errors import (
    ArtifactNotFoundError,
    ModelArtifactError,
    ModelArtifactValidationError,
)
from tracking.client import get_tracking_client
from tracking.config import MlflowSettings

_NOT_FOUND = ErrorCode.Name(RESOURCE_DOES_NOT_EXIST)


def log_artifact(
    run_id: str,
    local_path: str,
    *,
    artifact_path: str | None = None,
    settings: MlflowSettings | None = None,
) -> None:
    """Enregistre un fichier local comme artefact du run.

    ``artifact_path`` est un préfixe optionnel sous le run (dossier logique).
    """
    validated_run_id = _validate_run_id(run_id)
    validated_local = _validate_existing_file(local_path)
    validated_prefix = _validate_optional_artifact_path(artifact_path)

    client = get_tracking_client(settings)
    try:
        client.log_artifact(
            validated_run_id,
            validated_local,
            artifact_path=validated_prefix,
        )
    except MlflowException as exc:
        if _error_code(exc) == _NOT_FOUND:
            raise ArtifactNotFoundError(
                f"Run introuvable pour le logging d'artefact : {validated_run_id}."
            ) from exc
        raise ModelArtifactError(
            "Logging d'artefact MLflow impossible."
        ) from exc
    except Exception as exc:
        raise ModelArtifactError(
            "Logging d'artefact MLflow impossible."
        ) from exc


def log_artifacts(
    run_id: str,
    local_dir: str,
    *,
    artifact_path: str | None = None,
    settings: MlflowSettings | None = None,
) -> None:
    """Enregistre récursivement un dossier local comme artefacts du run."""
    validated_run_id = _validate_run_id(run_id)
    validated_dir = _validate_existing_directory(local_dir)
    validated_prefix = _validate_optional_artifact_path(artifact_path)

    client = get_tracking_client(settings)
    try:
        client.log_artifacts(
            validated_run_id,
            validated_dir,
            artifact_path=validated_prefix,
        )
    except MlflowException as exc:
        if _error_code(exc) == _NOT_FOUND:
            raise ArtifactNotFoundError(
                f"Run introuvable pour le logging d'artefacts : {validated_run_id}."
            ) from exc
        raise ModelArtifactError(
            "Logging d'artefacts MLflow impossible."
        ) from exc
    except Exception as exc:
        raise ModelArtifactError(
            "Logging d'artefacts MLflow impossible."
        ) from exc


def list_artifacts(
    run_id: str,
    *,
    path: str | None = None,
    settings: MlflowSettings | None = None,
) -> list[FileInfo]:
    """Liste les artefacts d'un run (optionnellement sous ``path``)."""
    validated_run_id = _validate_run_id(run_id)
    validated_path = _validate_optional_artifact_path(path)

    client = get_tracking_client(settings)
    try:
        return list(
            client.list_artifacts(validated_run_id, path=validated_path)
        )
    except MlflowException as exc:
        if _error_code(exc) == _NOT_FOUND:
            raise ArtifactNotFoundError(
                f"Run ou chemin d'artefact introuvable : {validated_run_id}."
            ) from exc
        raise ModelArtifactError(
            "Listing des artefacts MLflow impossible."
        ) from exc
    except Exception as exc:
        raise ModelArtifactError(
            "Listing des artefacts MLflow impossible."
        ) from exc


def download_artifacts(
    run_id: str,
    path: str,
    *,
    dst_path: str | None = None,
    settings: MlflowSettings | None = None,
) -> str:
    """Télécharge un artefact (fichier ou dossier) via le proxy Tracking.

    Retourne le chemin local du fichier ou dossier téléchargé.
    """
    validated_run_id = _validate_run_id(run_id)
    validated_path = _validate_required_artifact_path(path)
    validated_dst = _validate_optional_dst_path(dst_path)

    client = get_tracking_client(settings)
    try:
        return client.download_artifacts(
            validated_run_id,
            validated_path,
            dst_path=validated_dst,
        )
    except MlflowException as exc:
        if _error_code(exc) == _NOT_FOUND:
            raise ArtifactNotFoundError(
                f"Artefact introuvable : {validated_path}."
            ) from exc
        raise ModelArtifactError(
            "Téléchargement d'artefact MLflow impossible."
        ) from exc
    except Exception as exc:
        # Certains backends lèvent OSError / IOError si le chemin n'existe pas.
        message = str(exc).lower()
        if "not found" in message or "does not exist" in message:
            raise ArtifactNotFoundError(
                f"Artefact introuvable : {validated_path}."
            ) from exc
        raise ModelArtifactError(
            "Téléchargement d'artefact MLflow impossible."
        ) from exc


def _validate_run_id(run_id: str) -> str:
    if not isinstance(run_id, str):
        raise ModelArtifactValidationError(
            "run_id doit être une chaîne de caractères."
        )
    cleaned = run_id.strip()
    if not cleaned:
        raise ModelArtifactValidationError("run_id est obligatoire.")
    return cleaned


def _validate_existing_file(local_path: str) -> str:
    if not isinstance(local_path, str):
        raise ModelArtifactValidationError(
            "local_path doit être une chaîne de caractères."
        )
    cleaned = local_path.strip()
    if not cleaned:
        raise ModelArtifactValidationError("local_path est obligatoire.")
    path = Path(cleaned)
    if not path.is_file():
        raise ModelArtifactValidationError(
            f"Fichier local introuvable : {cleaned}."
        )
    return str(path)


def _validate_existing_directory(local_dir: str) -> str:
    if not isinstance(local_dir, str):
        raise ModelArtifactValidationError(
            "local_dir doit être une chaîne de caractères."
        )
    cleaned = local_dir.strip()
    if not cleaned:
        raise ModelArtifactValidationError("local_dir est obligatoire.")
    path = Path(cleaned)
    if not path.is_dir():
        raise ModelArtifactValidationError(
            f"Dossier local introuvable : {cleaned}."
        )
    return str(path)


def _validate_optional_artifact_path(artifact_path: str | None) -> str | None:
    if artifact_path is None:
        return None
    if not isinstance(artifact_path, str):
        raise ModelArtifactValidationError(
            "artifact_path doit être une chaîne ou None."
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


def _validate_required_artifact_path(path: str) -> str:
    if not isinstance(path, str):
        raise ModelArtifactValidationError(
            "path doit être une chaîne de caractères."
        )
    cleaned = path.strip().strip("/")
    if not cleaned:
        raise ModelArtifactValidationError("path est obligatoire.")
    if "\\" in cleaned:
        raise ModelArtifactValidationError(
            "path doit utiliser des séparateurs '/'."
        )
    return cleaned


def _validate_optional_dst_path(dst_path: str | None) -> str | None:
    if dst_path is None:
        return None
    if not isinstance(dst_path, str):
        raise ModelArtifactValidationError(
            "dst_path doit être une chaîne ou None."
        )
    cleaned = dst_path.strip()
    if not cleaned:
        raise ModelArtifactValidationError(
            "dst_path ne peut pas être vide."
        )
    # Création éventuelle du parent : laissée au SDK / appelant.
    parent = os.path.dirname(cleaned)
    if parent and not os.path.isdir(parent) and not os.path.isdir(cleaned):
        # Accepte un chemin dont le dossier parent n'existe pas encore
        # uniquement si le chemin cible lui-même n'est pas un dossier existant
        # — le SDK peut créer ; on ne bloque pas ici.
        pass
    return cleaned


def _error_code(exc: MlflowException) -> str | None:
    code = getattr(exc, "error_code", None)
    if code is None:
        return None
    return str(code)
