"""Sérialisation des objets métier vers des dictionnaires JSON-safe.

Aucune logique métier : lecture d'attributs et conversion de types
(UUID, datetime, tags MLflow). Utilisé par les routeurs des PR suivantes.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID

from datasets.models import Dataset


def _datetime_to_iso(value: datetime | None) -> str | None:
    if value is None:
        return None
    return value.isoformat()


def _tags_to_dict(tags: Any) -> dict[str, str]:
    """Normalise les tags MLflow (dict ou objets ``key``/``value``)."""
    if tags is None:
        return {}
    if isinstance(tags, dict):
        return {str(k): str(v) for k, v in tags.items()}
    result: dict[str, str] = {}
    for item in tags:
        key = getattr(item, "key", None)
        value = getattr(item, "value", None)
        if key is not None:
            result[str(key)] = str(value)
    return result


def serialize_dataset(dataset: Dataset) -> dict[str, Any]:
    """Convertit un ``Dataset`` dataclass en dict JSON-compatible."""
    return {
        "id": str(dataset.id) if isinstance(dataset.id, UUID) else dataset.id,
        "name": dataset.name,
        "format": dataset.format,
        "bucket": dataset.bucket,
        "object_key": dataset.object_key,
        "original_filename": dataset.original_filename,
        "content_type": dataset.content_type,
        "size_bytes": dataset.size_bytes,
        "checksum_sha256": dataset.checksum_sha256,
        "status": dataset.status,
        "created_at": _datetime_to_iso(dataset.created_at),
        "updated_at": _datetime_to_iso(dataset.updated_at),
    }


def serialize_experiment(experiment: Any) -> dict[str, Any]:
    """Sérialise une entité ``mlflow.entities.Experiment``."""
    return {
        "experiment_id": str(experiment.experiment_id),
        "name": experiment.name,
        "artifact_location": experiment.artifact_location,
        "lifecycle_stage": experiment.lifecycle_stage,
        "tags": _tags_to_dict(getattr(experiment, "tags", None)),
        "creation_time": getattr(experiment, "creation_time", None),
        "last_update_time": getattr(experiment, "last_update_time", None),
    }


def serialize_run(run: Any) -> dict[str, Any]:
    """Sérialise une entité ``mlflow.entities.Run``."""
    info = run.info
    data = run.data
    metrics_raw = getattr(data, "metrics", None) or {}
    params_raw = getattr(data, "params", None) or {}
    return {
        "info": {
            "run_id": info.run_id,
            "experiment_id": info.experiment_id,
            "run_name": getattr(info, "run_name", None),
            "status": info.status,
            "start_time": getattr(info, "start_time", None),
            "end_time": getattr(info, "end_time", None),
            "artifact_uri": getattr(info, "artifact_uri", None),
            "lifecycle_stage": getattr(info, "lifecycle_stage", None),
        },
        "data": {
            "params": {str(k): str(v) for k, v in dict(params_raw).items()},
            "metrics": {
                str(k): float(v) for k, v in dict(metrics_raw).items()
            },
            "tags": _tags_to_dict(getattr(data, "tags", None)),
        },
    }


def serialize_file_info(file_info: Any) -> dict[str, Any]:
    """Sérialise ``mlflow.entities.FileInfo``."""
    return {
        "path": file_info.path,
        "is_dir": bool(file_info.is_dir),
        "file_size": getattr(file_info, "file_size", None),
    }


def serialize_registered_model(model: Any) -> dict[str, Any]:
    """Sérialise ``mlflow.entities.model_registry.RegisteredModel``."""
    aliases_raw = getattr(model, "aliases", None) or {}
    if isinstance(aliases_raw, dict):
        aliases = {str(k): str(v) for k, v in aliases_raw.items()}
    else:
        aliases = {
            str(getattr(a, "alias", a)): str(getattr(a, "version", ""))
            for a in aliases_raw
        }
    return {
        "name": model.name,
        "creation_timestamp": getattr(model, "creation_timestamp", None),
        "last_updated_timestamp": getattr(
            model, "last_updated_timestamp", None
        ),
        "description": getattr(model, "description", None),
        "tags": _tags_to_dict(getattr(model, "tags", None)),
        "aliases": aliases,
    }


def serialize_model_version(version: Any) -> dict[str, Any]:
    """Sérialise ``mlflow.entities.model_registry.ModelVersion``."""
    aliases = getattr(version, "aliases", None) or []
    if isinstance(aliases, dict):
        alias_list = list(aliases.keys())
    else:
        alias_list = [str(a) for a in aliases]
    return {
        "name": version.name,
        "version": str(version.version),
        "creation_timestamp": getattr(version, "creation_timestamp", None),
        "last_updated_timestamp": getattr(
            version, "last_updated_timestamp", None
        ),
        "description": getattr(version, "description", None),
        "user_id": getattr(version, "user_id", None),
        "source": getattr(version, "source", None),
        "run_id": getattr(version, "run_id", None),
        "status": getattr(version, "status", None),
        "tags": _tags_to_dict(getattr(version, "tags", None)),
        "aliases": alias_list,
    }
