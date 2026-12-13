"""Model Registry via FastAPI ``/api/v1/registered-models`` (and register-from-run).

Talks only to the Universal MLOps API — never to MLflow/PostgreSQL/MinIO directly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
from urllib.parse import quote

from services.api_client import ApiClient, ApiError

_REGISTRY_PATH = "/api/v1/registered-models"
_REGISTER_FROM_RUN_SUFFIX = "/models/register"
_RUNS_PATH = "/api/v1/runs"


@dataclass(frozen=True)
class RegisteredModel:
    """Registered model metadata as returned by the API."""

    name: str
    creation_timestamp: int | None = None
    last_updated_timestamp: int | None = None
    description: str | None = None
    tags: dict[str, str] = field(default_factory=dict)
    aliases: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ModelVersion:
    """Model version metadata as returned by the API."""

    name: str
    version: str
    creation_timestamp: int | None = None
    last_updated_timestamp: int | None = None
    description: str | None = None
    user_id: str | None = None
    source: str | None = None
    run_id: str | None = None
    status: str | None = None
    tags: dict[str, str] = field(default_factory=dict)
    aliases: list[str] = field(default_factory=list)


def registered_model_from_payload(payload: Any) -> RegisteredModel:
    """Parse a single RegisteredModelResponse dict."""
    if not isinstance(payload, dict):
        raise ApiError("Unexpected registered-model payload from API.")
    name = payload.get("name")
    if name is None or not str(name).strip():
        raise ApiError("Incomplete registered-model payload from API.")
    tags = _parse_str_dict(payload.get("tags"), label="registered-model tags")
    aliases = _parse_str_dict(
        payload.get("aliases"),
        label="registered-model aliases",
        default_empty=True,
    )
    return RegisteredModel(
        name=str(name).strip(),
        creation_timestamp=_optional_int(payload.get("creation_timestamp")),
        last_updated_timestamp=_optional_int(
            payload.get("last_updated_timestamp")
        ),
        description=_optional_str(payload.get("description")),
        tags=tags,
        aliases=aliases,
    )


def model_version_from_payload(payload: Any) -> ModelVersion:
    """Parse a single ModelVersionResponse dict."""
    if not isinstance(payload, dict):
        raise ApiError("Unexpected model-version payload from API.")
    name = payload.get("name")
    version = payload.get("version")
    if name is None or version is None:
        raise ApiError("Incomplete model-version payload from API.")
    if not str(name).strip() or not str(version).strip():
        raise ApiError("Incomplete model-version payload from API.")
    tags = _parse_str_dict(payload.get("tags"), label="model-version tags")
    aliases_raw = payload.get("aliases")
    if aliases_raw is None:
        aliases: list[str] = []
    elif not isinstance(aliases_raw, list):
        raise ApiError("Unexpected model-version aliases payload from API.")
    else:
        aliases = [str(item) for item in aliases_raw]
    return ModelVersion(
        name=str(name).strip(),
        version=str(version).strip(),
        creation_timestamp=_optional_int(payload.get("creation_timestamp")),
        last_updated_timestamp=_optional_int(
            payload.get("last_updated_timestamp")
        ),
        description=_optional_str(payload.get("description")),
        user_id=_optional_str(payload.get("user_id")),
        source=_optional_str(payload.get("source")),
        run_id=_optional_str(payload.get("run_id")),
        status=_optional_str(payload.get("status")),
        tags=tags,
        aliases=aliases,
    )


def list_registered_models(
    client: ApiClient,
    *,
    filter_string: str = "",
    max_results: int = 100,
) -> list[RegisteredModel]:
    """GET /api/v1/registered-models."""
    params: dict[str, Any] = {"max_results": max_results}
    if filter_string:
        params["filter_string"] = filter_string
    payload = client.get(_REGISTRY_PATH, params=params)
    return _parse_registered_model_list(payload)


def get_registered_model(client: ApiClient, name: str) -> RegisteredModel:
    """GET /api/v1/registered-models/{name}."""
    cleaned = _require_name(name, label="Model name")
    payload = client.get(f"{_REGISTRY_PATH}/{_path_segment(cleaned)}")
    return registered_model_from_payload(payload)


def create_registered_model(
    client: ApiClient,
    *,
    name: str,
    tags: dict[str, str] | None = None,
    description: str | None = None,
) -> RegisteredModel:
    """POST /api/v1/registered-models."""
    cleaned = _require_name(name, label="Model name")
    body = _model_write_body(cleaned, tags=tags, description=description)
    payload = client.post(_REGISTRY_PATH, json=body)
    return registered_model_from_payload(payload)


def ensure_registered_model(
    client: ApiClient,
    *,
    name: str,
    tags: dict[str, str] | None = None,
    description: str | None = None,
) -> RegisteredModel:
    """POST /api/v1/registered-models/ensure."""
    cleaned = _require_name(name, label="Model name")
    body = _model_write_body(cleaned, tags=tags, description=description)
    payload = client.post(f"{_REGISTRY_PATH}/ensure", json=body)
    return registered_model_from_payload(payload)


def create_model_version(
    client: ApiClient,
    name: str,
    *,
    source: str,
    run_id: str | None = None,
    tags: dict[str, str] | None = None,
    description: str | None = None,
    await_creation_for: int = 300,
) -> ModelVersion:
    """POST /api/v1/registered-models/{name}/versions."""
    cleaned = _require_name(name, label="Model name")
    source_cleaned = _require_runs_source(source)
    body: dict[str, Any] = {
        "source": source_cleaned,
        "await_creation_for": int(await_creation_for),
    }
    if run_id is not None and str(run_id).strip():
        body["run_id"] = str(run_id).strip()
    if tags:
        body["tags"] = {str(k): str(v) for k, v in tags.items()}
    if description is not None and str(description).strip():
        body["description"] = str(description).strip()
    payload = client.post(
        f"{_REGISTRY_PATH}/{_path_segment(cleaned)}/versions",
        json=body,
    )
    return model_version_from_payload(payload)


def list_model_versions(
    client: ApiClient,
    name: str,
    *,
    filter_string: str | None = None,
    max_results: int = 100,
    order_by: list[str] | None = None,
) -> list[ModelVersion]:
    """GET /api/v1/registered-models/{name}/versions."""
    cleaned = _require_name(name, label="Model name")
    params: dict[str, Any] = {"max_results": max_results}
    if filter_string is not None:
        params["filter_string"] = filter_string
    if order_by:
        params["order_by"] = list(order_by)
    payload = client.get(
        f"{_REGISTRY_PATH}/{_path_segment(cleaned)}/versions",
        params=params,
    )
    return _parse_model_version_list(payload)


def get_model_version(
    client: ApiClient,
    name: str,
    version: str,
) -> ModelVersion:
    """GET /api/v1/registered-models/{name}/versions/{version}."""
    cleaned = _require_name(name, label="Model name")
    version_cleaned = _require_name(version, label="Version")
    payload = client.get(
        f"{_REGISTRY_PATH}/{_path_segment(cleaned)}/versions/"
        f"{_path_segment(version_cleaned)}"
    )
    return model_version_from_payload(payload)


def set_model_alias(
    client: ApiClient,
    name: str,
    alias: str,
    *,
    version: str,
) -> None:
    """PUT /api/v1/registered-models/{name}/aliases/{alias} → 204."""
    cleaned = _require_name(name, label="Model name")
    alias_cleaned = _require_name(alias, label="Alias")
    version_cleaned = _require_name(version, label="Version")
    client.request(
        "PUT",
        (
            f"{_REGISTRY_PATH}/{_path_segment(cleaned)}/aliases/"
            f"{_path_segment(alias_cleaned)}"
        ),
        json={"version": version_cleaned},
    )


def get_model_alias(
    client: ApiClient,
    name: str,
    alias: str,
) -> ModelVersion:
    """GET /api/v1/registered-models/{name}/aliases/{alias}."""
    cleaned = _require_name(name, label="Model name")
    alias_cleaned = _require_name(alias, label="Alias")
    payload = client.get(
        f"{_REGISTRY_PATH}/{_path_segment(cleaned)}/aliases/"
        f"{_path_segment(alias_cleaned)}"
    )
    return model_version_from_payload(payload)


def delete_model_alias(
    client: ApiClient,
    name: str,
    alias: str,
) -> None:
    """DELETE /api/v1/registered-models/{name}/aliases/{alias} → 204."""
    cleaned = _require_name(name, label="Model name")
    alias_cleaned = _require_name(alias, label="Alias")
    client.request(
        "DELETE",
        (
            f"{_REGISTRY_PATH}/{_path_segment(cleaned)}/aliases/"
            f"{_path_segment(alias_cleaned)}"
        ),
    )


def register_logged_model(
    client: ApiClient,
    run_id: str,
    *,
    registered_model_name: str,
    model_uri: str | None = None,
    artifact_path: str = "model",
    await_creation_for: int = 300,
    tags: dict[str, str] | None = None,
    description: str | None = None,
) -> ModelVersion:
    """POST /api/v1/runs/{run_id}/models/register."""
    cleaned_run = _require_name(run_id, label="run_id")
    cleaned_model = _require_name(
        registered_model_name,
        label="registered_model_name",
    )
    body: dict[str, Any] = {
        "registered_model_name": cleaned_model,
        "artifact_path": str(artifact_path).strip() or "model",
        "await_creation_for": int(await_creation_for),
    }
    if model_uri is not None and str(model_uri).strip():
        body["model_uri"] = str(model_uri).strip()
    if tags:
        body["tags"] = {str(k): str(v) for k, v in tags.items()}
    if description is not None and str(description).strip():
        body["description"] = str(description).strip()
    payload = client.post(
        f"{_RUNS_PATH}/{_path_segment(cleaned_run)}{_REGISTER_FROM_RUN_SUFFIX}",
        json=body,
    )
    return model_version_from_payload(payload)


def filter_registered_models_by_name(
    models: list[RegisteredModel],
    query: str,
) -> list[RegisteredModel]:
    """Client-side name contains filter."""
    needle = query.strip().lower()
    if not needle:
        return list(models)
    return [item for item in models if needle in item.name.lower()]


def registered_models_as_table_rows(
    models: list[RegisteredModel],
) -> list[dict[str, Any]]:
    """Flatten registered models for table display."""
    rows: list[dict[str, Any]] = []
    for item in models:
        rows.append(
            {
                "name": item.name,
                "description": item.description or "—",
                "aliases_count": len(item.aliases),
                "tags_count": len(item.tags),
                "creation_timestamp": item.creation_timestamp,
                "last_updated_timestamp": item.last_updated_timestamp,
            }
        )
    return rows


def model_versions_as_table_rows(
    versions: list[ModelVersion],
) -> list[dict[str, Any]]:
    """Flatten model versions for table display."""
    rows: list[dict[str, Any]] = []
    for item in versions:
        rows.append(
            {
                "name": item.name,
                "version": item.version,
                "status": item.status or "—",
                "run_id": item.run_id or "—",
                "source": item.source or "—",
                "aliases": ", ".join(item.aliases) if item.aliases else "—",
                "creation_timestamp": item.creation_timestamp,
                "last_updated_timestamp": item.last_updated_timestamp,
            }
        )
    return rows


def _parse_registered_model_list(payload: Any) -> list[RegisteredModel]:
    if not isinstance(payload, dict):
        raise ApiError("Unexpected registered-model list payload from API.")
    raw_items = payload.get("items")
    if not isinstance(raw_items, list):
        raise ApiError("Unexpected registered-model list payload from API.")
    return [registered_model_from_payload(item) for item in raw_items]


def _parse_model_version_list(payload: Any) -> list[ModelVersion]:
    if not isinstance(payload, dict):
        raise ApiError("Unexpected model-version list payload from API.")
    raw_items = payload.get("items")
    if not isinstance(raw_items, list):
        raise ApiError("Unexpected model-version list payload from API.")
    return [model_version_from_payload(item) for item in raw_items]


def _model_write_body(
    name: str,
    *,
    tags: dict[str, str] | None,
    description: str | None,
) -> dict[str, Any]:
    body: dict[str, Any] = {"name": name}
    if tags:
        body["tags"] = {str(k): str(v) for k, v in tags.items()}
    if description is not None and str(description).strip():
        body["description"] = str(description).strip()
    return body


def _require_runs_source(source: str) -> str:
    cleaned = str(source).strip()
    if not cleaned:
        raise ApiError("source is required.")
    if not cleaned.startswith("runs:/"):
        raise ApiError(
            "source must be a runs:/ URI (for example runs:/<run_id>/model)."
        )
    return cleaned


def _require_name(value: str, *, label: str) -> str:
    cleaned = str(value).strip()
    if not cleaned:
        raise ApiError(f"{label} is required.")
    return cleaned


def _path_segment(value: str) -> str:
    """Percent-encode a single URL path segment (names, aliases, versions)."""
    return quote(value, safe="")


def _parse_str_dict(
    value: Any,
    *,
    label: str,
    default_empty: bool = True,
) -> dict[str, str]:
    if value is None:
        return {} if default_empty else {}
    if not isinstance(value, dict):
        raise ApiError(f"Unexpected {label} payload from API.")
    return {str(key): str(val) for key, val in value.items()}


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
