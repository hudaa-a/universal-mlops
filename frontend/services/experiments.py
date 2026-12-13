"""Experiments via FastAPI ``/api/v1/experiments`` only."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from services.api_client import ApiClient, ApiError

_EXPERIMENTS_PATH = "/api/v1/experiments"


@dataclass(frozen=True)
class Experiment:
    """Experiment metadata as returned by the API."""

    experiment_id: str
    name: str
    artifact_location: str | None = None
    lifecycle_stage: str | None = None
    tags: dict[str, str] = field(default_factory=dict)
    creation_time: int | None = None
    last_update_time: int | None = None


def experiment_from_payload(payload: Any) -> Experiment:
    """Parse a single ExperimentResponse dict."""
    if not isinstance(payload, dict):
        raise ApiError("Unexpected experiment payload from API.")
    experiment_id = payload.get("experiment_id")
    name = payload.get("name")
    if experiment_id is None or name is None:
        raise ApiError("Incomplete experiment payload from API.")
    tags_raw = payload.get("tags") or {}
    if not isinstance(tags_raw, dict):
        raise ApiError("Unexpected experiment tags payload from API.")
    tags = {str(key): str(value) for key, value in tags_raw.items()}
    return Experiment(
        experiment_id=str(experiment_id),
        name=str(name),
        artifact_location=_optional_str(payload.get("artifact_location")),
        lifecycle_stage=_optional_str(payload.get("lifecycle_stage")),
        tags=tags,
        creation_time=_optional_int(payload.get("creation_time")),
        last_update_time=_optional_int(payload.get("last_update_time")),
    )


def list_experiments(
    client: ApiClient,
    *,
    filter_string: str = "",
    max_results: int = 1000,
) -> list[Experiment]:
    """GET /api/v1/experiments."""
    params: dict[str, Any] = {"max_results": max_results}
    if filter_string:
        params["filter_string"] = filter_string
    payload = client.get(_EXPERIMENTS_PATH, params=params)
    if not isinstance(payload, list):
        raise ApiError("Unexpected experiment list payload from API.")
    return [experiment_from_payload(item) for item in payload]


def get_experiment(client: ApiClient, experiment_id: str) -> Experiment:
    """GET /api/v1/experiments/{experiment_id}."""
    cleaned = str(experiment_id).strip()
    if not cleaned:
        raise ApiError("experiment_id is required.")
    payload = client.get(f"{_EXPERIMENTS_PATH}/{cleaned}")
    return experiment_from_payload(payload)


def create_experiment(
    client: ApiClient,
    *,
    name: str,
    artifact_location: str | None = None,
    tags: dict[str, str] | None = None,
) -> str:
    """POST /api/v1/experiments → experiment_id."""
    cleaned = str(name).strip()
    if not cleaned:
        raise ApiError("Experiment name is required.")
    body: dict[str, Any] = {"name": cleaned}
    if artifact_location is not None and str(artifact_location).strip():
        body["artifact_location"] = str(artifact_location).strip()
    if tags:
        body["tags"] = {str(k): str(v) for k, v in tags.items()}
    payload = client.post(_EXPERIMENTS_PATH, json=body)
    if not isinstance(payload, dict) or payload.get("experiment_id") is None:
        raise ApiError("Unexpected create-experiment response from API.")
    return str(payload["experiment_id"])


def filter_experiments_by_name(
    experiments: list[Experiment],
    query: str,
) -> list[Experiment]:
    """Client-side name/id contains filter (safe when MLflow filter unused)."""
    needle = query.strip().lower()
    if not needle:
        return list(experiments)
    return [
        item
        for item in experiments
        if needle in item.name.lower() or needle in item.experiment_id.lower()
    ]


def experiments_as_table_rows(
    experiments: list[Experiment],
) -> list[dict[str, Any]]:
    """Flatten experiments for table display."""
    rows: list[dict[str, Any]] = []
    for item in experiments:
        rows.append(
            {
                "experiment_id": item.experiment_id,
                "name": item.name,
                "lifecycle_stage": item.lifecycle_stage or "—",
                "artifact_location": item.artifact_location or "—",
                "tags_count": len(item.tags),
                "creation_time": item.creation_time,
                "last_update_time": item.last_update_time,
            }
        )
    return rows


def _optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _optional_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None
