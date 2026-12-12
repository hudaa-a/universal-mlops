"""Gestion du cycle de vie des runs MLflow via MlflowClient.

API générique : aucun dataset, algorithme ou métrique métier n'est
imposé. Pas d'API Fluent, pas d'état de run global, pas d'accès
direct PostgreSQL / MinIO, pas de logging d'artefacts ou de modèles.
"""

from __future__ import annotations

import math
import time
from typing import Any

from mlflow.entities import Metric, Param, Run, RunTag
from mlflow.exceptions import (
    INVALID_PARAMETER_VALUE,
    RESOURCE_DOES_NOT_EXIST,
    ErrorCode,
    MlflowException,
)

from tracking.client import get_tracking_client
from tracking.config import MlflowSettings
from tracking.errors import (
    ExperimentNotFoundError,
    RunNotFoundError,
    TrackingValidationError,
    reraise_mlflow_failure,
)
from tracking.experiments import ensure_experiment

_NOT_FOUND = ErrorCode.Name(RESOURCE_DOES_NOT_EXIST)
_INVALID_PARAMETER = ErrorCode.Name(INVALID_PARAMETER_VALUE)
_TERMINAL_STATUSES = frozenset({"FINISHED", "FAILED", "KILLED"})


def start_run(
    *,
    experiment_id: str | None = None,
    experiment_name: str | None = None,
    run_name: str | None = None,
    tags: dict[str, str] | None = None,
    settings: MlflowSettings | None = None,
) -> Run:
    """Crée un run ``RUNNING`` dans une expérience.

    Exactement un de ``experiment_id`` ou ``experiment_name`` doit être
    fourni. Un nom d'expérience est résolu via ``ensure_experiment``.
    """
    resolved_experiment_id = _resolve_experiment_id(
        experiment_id=experiment_id,
        experiment_name=experiment_name,
        settings=settings,
    )
    validated_run_name = _validate_optional_run_name(run_name)
    validated_tags = _validate_tags(tags)

    client = get_tracking_client(settings)
    try:
        return client.create_run(
            resolved_experiment_id,
            tags=validated_tags,
            run_name=validated_run_name,
        )
    except MlflowException as exc:
        if _error_code(exc) == _NOT_FOUND:
            raise ExperimentNotFoundError(
                f"Aucune expérience pour l'identifiant {resolved_experiment_id}."
            ) from exc
        reraise_mlflow_failure(
            exc,
            failure_message="Création du run MLflow impossible.",
        )
    except Exception as exc:
        reraise_mlflow_failure(
            exc,
            failure_message="Création du run MLflow impossible.",
        )


def get_run(
    run_id: str,
    *,
    settings: MlflowSettings | None = None,
) -> Run:
    """Retourne un run par identifiant."""
    validated_id = _validate_run_id(run_id)
    client = get_tracking_client(settings)
    try:
        return client.get_run(validated_id)
    except MlflowException as exc:
        if _error_code(exc) == _NOT_FOUND:
            raise RunNotFoundError(
                f"Aucun run pour l'identifiant {validated_id}."
            ) from exc
        reraise_mlflow_failure(
            exc,
            failure_message="Lecture du run MLflow impossible.",
        )
    except Exception as exc:
        reraise_mlflow_failure(
            exc,
            failure_message="Lecture du run MLflow impossible.",
        )


def search_runs(
    experiment_ids: list[str],
    *,
    filter_string: str = "",
    max_results: int = 1000,
    order_by: list[str] | None = None,
    settings: MlflowSettings | None = None,
) -> list[Run]:
    """Recherche des runs dans une ou plusieurs expériences."""
    validated_ids = _validate_experiment_ids(experiment_ids)
    validated_filter = _validate_filter_string(filter_string)
    validated_max = _validate_max_results(max_results)
    validated_order = _validate_order_by(order_by)

    client = get_tracking_client(settings)
    try:
        results = client.search_runs(
            validated_ids,
            filter_string=validated_filter,
            max_results=validated_max,
            order_by=validated_order,
        )
    except MlflowException as exc:
        reraise_mlflow_failure(
            exc,
            failure_message="Recherche des runs MLflow impossible.",
        )
    except Exception as exc:
        reraise_mlflow_failure(
            exc,
            failure_message="Recherche des runs MLflow impossible.",
        )

    return list(results)


def end_run(
    run_id: str,
    status: str = "FINISHED",
    *,
    settings: MlflowSettings | None = None,
) -> None:
    """Termine un run avec un statut terminal.

    Statuts acceptés : ``FINISHED``, ``FAILED``, ``KILLED``.
    """
    validated_id = _validate_run_id(run_id)
    validated_status = _validate_terminal_status(status)

    client = get_tracking_client(settings)
    try:
        client.set_terminated(validated_id, status=validated_status)
    except MlflowException as exc:
        if _error_code(exc) == _NOT_FOUND:
            raise RunNotFoundError(
                f"Aucun run pour l'identifiant {validated_id}."
            ) from exc
        reraise_mlflow_failure(
            exc,
            failure_message="Terminaison du run MLflow impossible.",
        )
    except Exception as exc:
        reraise_mlflow_failure(
            exc,
            failure_message="Terminaison du run MLflow impossible.",
        )


def log_param(
    run_id: str,
    key: str,
    value: str,
    *,
    settings: MlflowSettings | None = None,
) -> None:
    """Enregistre un paramètre (chaîne). Respecte l'immutabilité MLflow."""
    validated_id = _validate_run_id(run_id)
    validated_key = _validate_nonempty_key(key, label="paramètre")
    validated_value = _validate_nonempty_str_value(value, label="paramètre")

    client = get_tracking_client(settings)
    try:
        client.log_param(validated_id, validated_key, validated_value)
    except MlflowException as exc:
        _raise_run_write_error(
            exc,
            missing_message=f"Aucun run pour l'identifiant {validated_id}.",
            failure_message="Enregistrement du paramètre MLflow impossible.",
            treat_invalid_parameter_as_validation=True,
        )
    except Exception as exc:
        reraise_mlflow_failure(
            exc,
            failure_message="Enregistrement du paramètre MLflow impossible.",
        )


def log_params(
    run_id: str,
    params: dict[str, str],
    *,
    settings: MlflowSettings | None = None,
) -> None:
    """Enregistre plusieurs paramètres via ``log_batch``."""
    validated_id = _validate_run_id(run_id)
    validated_params = _validate_str_str_dict(
        params,
        empty_message="params ne peut pas être un dictionnaire vide.",
        label="paramètre",
    )
    batch = [
        Param(key, value) for key, value in validated_params.items()
    ]

    client = get_tracking_client(settings)
    try:
        client.log_batch(validated_id, params=batch)
    except MlflowException as exc:
        _raise_run_write_error(
            exc,
            missing_message=f"Aucun run pour l'identifiant {validated_id}.",
            failure_message="Enregistrement des paramètres MLflow impossible.",
            treat_invalid_parameter_as_validation=True,
        )
    except Exception as exc:
        reraise_mlflow_failure(
            exc,
            failure_message="Enregistrement des paramètres MLflow impossible.",
        )


def log_metric(
    run_id: str,
    key: str,
    value: float,
    *,
    timestamp: int | None = None,
    step: int | None = None,
    settings: MlflowSettings | None = None,
) -> None:
    """Enregistre une métrique numérique finie."""
    validated_id = _validate_run_id(run_id)
    validated_key = _validate_nonempty_key(key, label="métrique")
    validated_value = _validate_metric_value(value)
    validated_timestamp = _validate_optional_nonneg_int(
        timestamp, label="timestamp"
    )
    validated_step = _validate_optional_nonneg_int(step, label="step")

    client = get_tracking_client(settings)
    try:
        client.log_metric(
            validated_id,
            validated_key,
            validated_value,
            timestamp=validated_timestamp,
            step=validated_step,
        )
    except MlflowException as exc:
        _raise_run_write_error(
            exc,
            missing_message=f"Aucun run pour l'identifiant {validated_id}.",
            failure_message="Enregistrement de la métrique MLflow impossible.",
            treat_invalid_parameter_as_validation=True,
        )
    except Exception as exc:
        reraise_mlflow_failure(
            exc,
            failure_message="Enregistrement de la métrique MLflow impossible.",
        )


def log_metrics(
    run_id: str,
    metrics: dict[str, float],
    *,
    step: int | None = None,
    settings: MlflowSettings | None = None,
) -> None:
    """Enregistre plusieurs métriques via ``log_batch``."""
    validated_id = _validate_run_id(run_id)
    validated_metrics = _validate_metrics_dict(metrics)
    validated_step = _validate_optional_nonneg_int(step, label="step")
    step_value = 0 if validated_step is None else validated_step
    timestamp_ms = int(time.time() * 1000)
    batch = [
        Metric(key, value, timestamp_ms, step_value)
        for key, value in validated_metrics.items()
    ]

    client = get_tracking_client(settings)
    try:
        client.log_batch(validated_id, metrics=batch)
    except MlflowException as exc:
        _raise_run_write_error(
            exc,
            missing_message=f"Aucun run pour l'identifiant {validated_id}.",
            failure_message="Enregistrement des métriques MLflow impossible.",
            treat_invalid_parameter_as_validation=True,
        )
    except Exception as exc:
        reraise_mlflow_failure(
            exc,
            failure_message="Enregistrement des métriques MLflow impossible.",
        )


def set_tag(
    run_id: str,
    key: str,
    value: str,
    *,
    settings: MlflowSettings | None = None,
) -> None:
    """Définit un tag de run (clé et valeur non vides)."""
    validated_id = _validate_run_id(run_id)
    validated_key = _validate_nonempty_key(key, label="tag")
    validated_value = _validate_nonempty_str_value(value, label="tag")

    client = get_tracking_client(settings)
    try:
        client.set_tag(validated_id, validated_key, validated_value)
    except MlflowException as exc:
        _raise_run_write_error(
            exc,
            missing_message=f"Aucun run pour l'identifiant {validated_id}.",
            failure_message="Enregistrement du tag MLflow impossible.",
            treat_invalid_parameter_as_validation=False,
        )
    except Exception as exc:
        reraise_mlflow_failure(
            exc,
            failure_message="Enregistrement du tag MLflow impossible.",
        )


def set_tags(
    run_id: str,
    tags: dict[str, str],
    *,
    settings: MlflowSettings | None = None,
) -> None:
    """Définit plusieurs tags via ``log_batch`` (pas de ``set_tags`` SDK)."""
    validated_id = _validate_run_id(run_id)
    validated_tags = _validate_str_str_dict(
        tags,
        empty_message="tags ne peut pas être un dictionnaire vide.",
        label="tag",
    )
    batch = [
        RunTag(key, value) for key, value in validated_tags.items()
    ]

    client = get_tracking_client(settings)
    try:
        client.log_batch(validated_id, tags=batch)
    except MlflowException as exc:
        _raise_run_write_error(
            exc,
            missing_message=f"Aucun run pour l'identifiant {validated_id}.",
            failure_message="Enregistrement des tags MLflow impossible.",
            treat_invalid_parameter_as_validation=False,
        )
    except Exception as exc:
        reraise_mlflow_failure(
            exc,
            failure_message="Enregistrement des tags MLflow impossible.",
        )


# ---------------------------------------------------------------------------
# Validation / helpers
# ---------------------------------------------------------------------------


def _resolve_experiment_id(
    *,
    experiment_id: str | None,
    experiment_name: str | None,
    settings: MlflowSettings | None,
) -> str:
    has_id = experiment_id is not None
    has_name = experiment_name is not None
    if has_id == has_name:
        raise TrackingValidationError(
            "Fournir exactement un de experiment_id ou experiment_name."
        )
    if has_name:
        return ensure_experiment(experiment_name, settings=settings)
    return _validate_experiment_id(experiment_id)


def _validate_experiment_id(experiment_id: str | None) -> str:
    if not isinstance(experiment_id, str):
        raise TrackingValidationError(
            "experiment_id doit être une chaîne de caractères."
        )
    cleaned = experiment_id.strip()
    if not cleaned:
        raise TrackingValidationError("experiment_id est obligatoire.")
    return cleaned


def _validate_run_id(run_id: str) -> str:
    if not isinstance(run_id, str):
        raise TrackingValidationError(
            "run_id doit être une chaîne de caractères."
        )
    cleaned = run_id.strip()
    if not cleaned:
        raise TrackingValidationError("run_id est obligatoire.")
    return cleaned


def _validate_optional_run_name(run_name: str | None) -> str | None:
    if run_name is None:
        return None
    if not isinstance(run_name, str):
        raise TrackingValidationError(
            "run_name doit être une chaîne ou None."
        )
    cleaned = run_name.strip()
    if not cleaned:
        raise TrackingValidationError(
            "run_name ne peut pas être vide."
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


def _validate_experiment_ids(experiment_ids: list[str]) -> list[str]:
    if not isinstance(experiment_ids, list):
        raise TrackingValidationError(
            "experiment_ids doit être une liste non vide."
        )
    if not experiment_ids:
        raise TrackingValidationError(
            "experiment_ids doit être une liste non vide."
        )
    validated: list[str] = []
    for item in experiment_ids:
        validated.append(_validate_experiment_id(item))
    return validated


def _validate_filter_string(filter_string: str) -> str:
    if filter_string is None:
        raise TrackingValidationError("filter_string ne peut pas être None.")
    if not isinstance(filter_string, str):
        raise TrackingValidationError(
            "filter_string doit être une chaîne de caractères."
        )
    return filter_string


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


def _validate_order_by(order_by: list[str] | None) -> list[str] | None:
    if order_by is None:
        return None
    if not isinstance(order_by, list):
        raise TrackingValidationError(
            "order_by doit être une liste de chaînes ou None."
        )
    validated: list[str] = []
    for item in order_by:
        if not isinstance(item, str) or not item.strip():
            raise TrackingValidationError(
                "Chaque élément de order_by doit être une chaîne non vide."
            )
        validated.append(item.strip())
    return validated


def _validate_terminal_status(status: str) -> str:
    if not isinstance(status, str):
        raise TrackingValidationError(
            "status doit être FINISHED, FAILED ou KILLED."
        )
    cleaned = status.strip().upper()
    if cleaned not in _TERMINAL_STATUSES:
        raise TrackingValidationError(
            "status doit être FINISHED, FAILED ou KILLED."
        )
    return cleaned


def _validate_nonempty_key(key: str, *, label: str) -> str:
    if not isinstance(key, str):
        raise TrackingValidationError(
            f"La clé de {label} doit être une chaîne de caractères."
        )
    cleaned = key.strip()
    if not cleaned:
        raise TrackingValidationError(
            f"La clé de {label} est obligatoire."
        )
    return cleaned


def _validate_nonempty_str_value(value: str, *, label: str) -> str:
    if not isinstance(value, str):
        raise TrackingValidationError(
            f"La valeur de {label} doit être une chaîne de caractères."
        )
    if value == "":
        raise TrackingValidationError(
            f"La valeur de {label} ne peut pas être vide."
        )
    return value


def _validate_str_str_dict(
    mapping: dict[str, str],
    *,
    empty_message: str,
    label: str,
) -> dict[str, str]:
    if not isinstance(mapping, dict):
        raise TrackingValidationError(
            f"Attendu un dictionnaire str -> str pour {label}."
        )
    if not mapping:
        raise TrackingValidationError(empty_message)
    validated: dict[str, str] = {}
    for key, value in mapping.items():
        validated_key = _validate_nonempty_key(key, label=label)
        validated_value = _validate_nonempty_str_value(value, label=label)
        validated[validated_key] = validated_value
    return validated


def _validate_metric_value(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TrackingValidationError(
            "La valeur de métrique doit être un nombre fini "
            "(int ou float, hors bool)."
        )
    number = float(value)
    if not math.isfinite(number):
        raise TrackingValidationError(
            "La valeur de métrique doit être finie (NaN et Infinity refusés)."
        )
    return number


def _validate_metrics_dict(metrics: dict[str, float]) -> dict[str, float]:
    if not isinstance(metrics, dict):
        raise TrackingValidationError(
            "metrics doit être un dictionnaire str -> nombre."
        )
    if not metrics:
        raise TrackingValidationError(
            "metrics ne peut pas être un dictionnaire vide."
        )
    validated: dict[str, float] = {}
    for key, value in metrics.items():
        validated_key = _validate_nonempty_key(key, label="métrique")
        validated[validated_key] = _validate_metric_value(value)
    return validated


def _validate_optional_nonneg_int(
    value: int | None,
    *,
    label: str,
) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise TrackingValidationError(
            f"{label} doit être un entier >= 0."
        )
    if value < 0:
        raise TrackingValidationError(
            f"{label} doit être un entier >= 0."
        )
    return value


def _raise_run_write_error(
    exc: MlflowException,
    *,
    missing_message: str,
    failure_message: str,
    treat_invalid_parameter_as_validation: bool,
) -> None:
    code = _error_code(exc)
    if code == _NOT_FOUND:
        raise RunNotFoundError(missing_message) from exc
    if treat_invalid_parameter_as_validation and code == _INVALID_PARAMETER:
        raise TrackingValidationError(
            "Paramètre ou valeur MLflow invalide "
            "(conflit d'immutabilité possible)."
        ) from exc
    reraise_mlflow_failure(exc, failure_message=failure_message)


def _error_code(exc: MlflowException) -> str:
    code: Any = getattr(exc, "error_code", "") or ""
    return str(code)
