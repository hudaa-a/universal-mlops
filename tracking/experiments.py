"""Gestion des expériences MLflow via MlflowClient.

API générique : aucun nom d'expérience, dataset ou algorithme n'est
imposé. Les artefacts restent sous le proxy du Tracking Server
(``docs/mlflow.md``) : ne pas forcer une ``artifact_location`` S3
directe sauf demande explicite de l'appelant.
"""

from __future__ import annotations

from typing import Any

from mlflow.entities import Experiment
from mlflow.exceptions import (
    RESOURCE_ALREADY_EXISTS,
    RESOURCE_DOES_NOT_EXIST,
    ErrorCode,
    MlflowException,
)

from tracking.client import get_tracking_client
from tracking.config import MlflowSettings
from tracking.errors import (
    ExperimentNotFoundError,
    TrackingError,
    TrackingValidationError,
    reraise_mlflow_failure,
)

_NOT_FOUND = ErrorCode.Name(RESOURCE_DOES_NOT_EXIST)
_ALREADY_EXISTS = ErrorCode.Name(RESOURCE_ALREADY_EXISTS)


def create_experiment(
    name: str,
    *,
    artifact_location: str | None = None,
    tags: dict[str, str] | None = None,
    settings: MlflowSettings | None = None,
) -> str:
    """Crée une expérience et retourne son identifiant.

    ``artifact_location`` est optionnel. ``None`` laisse le Tracking
    Server appliquer la racine proxifiée (``mlflow-artifacts:/``).
    """
    validated_name = _validate_experiment_name(name)
    validated_location = _validate_optional_artifact_location(artifact_location)
    validated_tags = _validate_tags(tags)

    client = get_tracking_client(settings)
    try:
        return client.create_experiment(
            validated_name,
            artifact_location=validated_location,
            tags=validated_tags,
        )
    except MlflowException as exc:
        if _error_code(exc) == _ALREADY_EXISTS:
            raise TrackingValidationError(
                "Une expérience portant ce nom existe déjà."
            ) from exc
        reraise_mlflow_failure(
            exc,
            failure_message="Création de l'expérience MLflow impossible.",
        )
    except Exception as exc:
        reraise_mlflow_failure(
            exc,
            failure_message="Création de l'expérience MLflow impossible.",
        )


def get_experiment(
    experiment_id: str,
    *,
    settings: MlflowSettings | None = None,
) -> Experiment:
    """Retourne une expérience par identifiant."""
    validated_id = _validate_experiment_id(experiment_id)
    client = get_tracking_client(settings)
    try:
        return client.get_experiment(validated_id)
    except MlflowException as exc:
        if _error_code(exc) == _NOT_FOUND:
            raise ExperimentNotFoundError(
                f"Aucune expérience pour l'identifiant {validated_id}."
            ) from exc
        reraise_mlflow_failure(
            exc,
            failure_message="Lecture de l'expérience MLflow impossible.",
        )
    except Exception as exc:
        reraise_mlflow_failure(
            exc,
            failure_message="Lecture de l'expérience MLflow impossible.",
        )


def get_experiment_by_name(
    name: str,
    *,
    settings: MlflowSettings | None = None,
) -> Experiment | None:
    """Retourne l'expérience du nom donné, ou ``None`` si absente.

    Les erreurs réseau / serveur ne sont pas converties en ``None``.
    """
    validated_name = _validate_experiment_name(name)
    client = get_tracking_client(settings)
    try:
        return client.get_experiment_by_name(validated_name)
    except MlflowException as exc:
        if _error_code(exc) == _NOT_FOUND:
            return None
        reraise_mlflow_failure(
            exc,
            failure_message=(
                "Recherche de l'expérience MLflow par nom impossible."
            ),
        )
    except Exception as exc:
        reraise_mlflow_failure(
            exc,
            failure_message=(
                "Recherche de l'expérience MLflow par nom impossible."
            ),
        )


def ensure_experiment(
    name: str,
    *,
    tags: dict[str, str] | None = None,
    settings: MlflowSettings | None = None,
) -> str:
    """Retourne l'ID d'une expérience existante, ou la crée.

    Idempotent. En cas de course (création concurrente du même nom),
    récupère l'expérience déjà créée plutôt que d'échouer.
    """
    validated_name = _validate_experiment_name(name)
    validated_tags = _validate_tags(tags)

    existing = get_experiment_by_name(validated_name, settings=settings)
    if existing is not None:
        return existing.experiment_id

    try:
        return create_experiment(
            validated_name,
            tags=validated_tags,
            settings=settings,
        )
    except TrackingValidationError as exc:
        # Nom déjà pris entre le get et le create.
        raced = get_experiment_by_name(validated_name, settings=settings)
        if raced is not None:
            return raced.experiment_id
        raise TrackingError(
            "Expérience introuvable après conflit de création concurrent."
        ) from exc


def search_experiments(
    *,
    filter_string: str = "",
    max_results: int = 1000,
    settings: MlflowSettings | None = None,
) -> list[Experiment]:
    """Liste les expériences selon un filtre MLflow optionnel."""
    if filter_string is None:
        raise TrackingValidationError("filter_string ne peut pas être None.")
    if not isinstance(filter_string, str):
        raise TrackingValidationError(
            "filter_string doit être une chaîne de caractères."
        )
    validated_max = _validate_max_results(max_results)

    client = get_tracking_client(settings)
    try:
        results = client.search_experiments(
            filter_string=filter_string or None,
            max_results=validated_max,
        )
    except MlflowException as exc:
        reraise_mlflow_failure(
            exc,
            failure_message="Recherche des expériences MLflow impossible.",
        )
    except Exception as exc:
        reraise_mlflow_failure(
            exc,
            failure_message="Recherche des expériences MLflow impossible.",
        )

    return list(results)


# ---------------------------------------------------------------------------
# Validation / helpers
# ---------------------------------------------------------------------------


def _validate_experiment_name(name: str) -> str:
    if not isinstance(name, str):
        raise TrackingValidationError(
            "Le nom d'expérience doit être une chaîne de caractères."
        )
    cleaned = name.strip()
    if not cleaned:
        raise TrackingValidationError(
            "Le nom d'expérience est obligatoire."
        )
    return cleaned


def _validate_experiment_id(experiment_id: str) -> str:
    if not isinstance(experiment_id, str):
        raise TrackingValidationError(
            "experiment_id doit être une chaîne de caractères."
        )
    cleaned = experiment_id.strip()
    if not cleaned:
        raise TrackingValidationError("experiment_id est obligatoire.")
    return cleaned


def _validate_optional_artifact_location(
    artifact_location: str | None,
) -> str | None:
    if artifact_location is None:
        return None
    if not isinstance(artifact_location, str):
        raise TrackingValidationError(
            "artifact_location doit être une chaîne ou None."
        )
    cleaned = artifact_location.strip()
    if not cleaned:
        raise TrackingValidationError(
            "artifact_location ne peut pas être vide."
        )
    return cleaned


def _validate_tags(tags: dict[str, str] | None) -> dict[str, str] | None:
    if tags is None:
        return None
    if not isinstance(tags, dict):
        raise TrackingValidationError(
            "tags doit être un dictionnaire str -> str."
        )
    validated: dict[str, str] = {}
    for key, value in tags.items():
        if not isinstance(key, str) or not key.strip():
            raise TrackingValidationError(
                "Chaque clé de tag doit être une chaîne non vide."
            )
        if not isinstance(value, str):
            raise TrackingValidationError(
                "Chaque valeur de tag doit être une chaîne de caractères."
            )
        validated[key.strip()] = value
    return validated


def _validate_max_results(max_results: int) -> int:
    if isinstance(max_results, bool) or not isinstance(max_results, int):
        raise TrackingValidationError(
            "max_results doit être un entier >= 1."
        )
    if max_results < 1:
        raise TrackingValidationError(
            "max_results doit être un entier >= 1."
        )
    return max_results


def _error_code(exc: MlflowException) -> str:
    code: Any = getattr(exc, "error_code", "") or ""
    return str(code)
