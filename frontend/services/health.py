"""Infrastructure health / readiness via FastAPI only."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from services.api_client import ApiClient, ApiError

Status = Literal["ok", "unavailable", "unknown"]


@dataclass
class InfraStatus:
    api: Status = "unknown"
    postgres: Status = "unknown"
    minio: Status = "unknown"
    mlflow: Status = "unknown"
    error: str | None = None
    source: Literal["api", "preview", "unavailable"] = "unavailable"
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def overall_ok(self) -> bool:
        return (
            self.api == "ok"
            and self.postgres == "ok"
            and self.minio == "ok"
            and self.mlflow == "ok"
        )


def fetch_infra_status(client: ApiClient | None = None) -> InfraStatus:
    """Probe /api/v1/health and /api/v1/ready."""
    client = client or ApiClient()
    status = InfraStatus()
    try:
        health = client.get("/api/v1/health")
        if isinstance(health, dict) and health.get("status") == "ok":
            status.api = "ok"
        else:
            status.api = "unavailable"
    except ApiError as exc:
        status.api = "unavailable"
        status.error = exc.message
        status.source = "unavailable"
        return status

    try:
        # FastAPI returns 503 when a dependency is down, with a ReadyResponse body.
        ready = client.get("/api/v1/ready", accept_statuses={503})
        if not isinstance(ready, dict):
            status.postgres = status.minio = status.mlflow = "unavailable"
            status.source = "api"
            return status
        status.postgres = _as_status(ready.get("postgres"))
        status.minio = _as_status(ready.get("minio"))
        status.mlflow = _as_status(ready.get("mlflow"))
        status.raw = ready
        status.source = "api"
    except ApiError as exc:
        status.postgres = status.minio = status.mlflow = "unavailable"
        status.error = exc.message
        status.source = "api"
    return status


def _as_status(value: Any) -> Status:
    if value == "ok":
        return "ok"
    if value == "unavailable":
        return "unavailable"
    return "unknown"
