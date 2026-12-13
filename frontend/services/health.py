"""Infrastructure health / readiness via FastAPI only."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from services.api_client import ApiClient, ApiError

Status = Literal["ok", "unavailable", "unknown"]
OverallReadiness = Literal["healthy", "unhealthy", "unknown"]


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


def overall_readiness(status: InfraStatus) -> OverallReadiness:
    """Derive overall readiness from dependency probes only.

    - Healthy: every dependency reports ok.
    - Unhealthy: at least one dependency reports unavailable.
    - Unknown: readiness cannot be retrieved or fully interpreted.
    """
    deps = (status.postgres, status.minio, status.mlflow)
    if any(dep == "unavailable" for dep in deps):
        return "unhealthy"
    if any(dep == "unknown" for dep in deps):
        return "unknown"
    if all(dep == "ok" for dep in deps):
        return "healthy"
    return "unknown"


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
            status.source = "api"
            status.error = "Health endpoint did not report status=ok."
            return status
    except ApiError as exc:
        status.api = "unavailable"
        status.error = exc.message
        status.source = "unavailable"
        # Dependencies stay unknown — no reliable readiness without API.
        return status

    try:
        # FastAPI returns 503 when a dependency is down, with a ReadyResponse body.
        ready = client.get("/api/v1/ready", accept_statuses={503})
        if not isinstance(ready, dict):
            status.postgres = status.minio = status.mlflow = "unknown"
            status.error = "Readiness endpoint returned an invalid or empty body."
            status.source = "api"
            return status
        status.postgres = _as_status(ready.get("postgres"))
        status.minio = _as_status(ready.get("minio"))
        status.mlflow = _as_status(ready.get("mlflow"))
        status.raw = ready
        status.source = "api"
        if any(
            dep == "unknown"
            for dep in (status.postgres, status.minio, status.mlflow)
        ):
            missing = [
                name
                for name, value in (
                    ("postgres", status.postgres),
                    ("minio", status.minio),
                    ("mlflow", status.mlflow),
                )
                if value == "unknown"
            ]
            if missing and status.error is None:
                status.error = (
                    "Incomplete readiness payload for: " + ", ".join(missing)
                )
    except ApiError as exc:
        # Connection/timeout/HTTP failure after health succeeded — cannot interpret.
        status.postgres = status.minio = status.mlflow = "unknown"
        status.error = exc.message
        status.source = "api"
    return status


def _as_status(value: Any) -> Status:
    if value == "ok":
        return "ok"
    if value == "unavailable":
        return "unavailable"
    return "unknown"
