"""Dashboard aggregation — FastAPI only, optional labelled preview."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from config import FrontendSettings, get_settings
from services.api_client import ApiClient, ApiError
from services.health import InfraStatus, fetch_infra_status
from services.mock_data import preview_overview


@dataclass
class OverviewData:
    source: Literal["api", "preview", "empty"]
    metrics: dict[str, int | None]
    infra: InfraStatus
    recent_experiments: list[dict[str, Any]] = field(default_factory=list)
    recent_runs: list[dict[str, Any]] = field(default_factory=list)
    run_status_distribution: dict[str, int] = field(default_factory=dict)
    preview_label: str | None = None
    error: str | None = None
    partial_errors: list[str] = field(default_factory=list)


def load_overview(
    settings: FrontendSettings | None = None,
    client: ApiClient | None = None,
) -> OverviewData:
    """Build overview payload from API, preview fixtures, or empty state."""
    settings = settings or get_settings()
    client = client or ApiClient(settings)

    if settings.preview_mode:
        raw = preview_overview()
        # Preview inventory/fixtures only — do not fabricate live dependency health.
        infra = InfraStatus(source="preview")
        return OverviewData(
            source="preview",
            metrics=dict(raw["metrics"]),
            infra=infra,
            recent_experiments=list(raw["recent_experiments"]),
            recent_runs=list(raw["recent_runs"]),
            run_status_distribution=dict(raw["run_status_distribution"]),
            preview_label=str(raw["label"]),
        )

    infra = fetch_infra_status(client)
    partial: list[str] = []
    experiments: list[dict[str, Any]] = []
    runs: list[dict[str, Any]] = []
    models_count: int | None = None
    datasets_count: int | None = None

    if infra.api != "ok":
        return OverviewData(
            source="empty",
            metrics={
                "datasets": None,
                "experiments": None,
                "runs": None,
                "registered_models": None,
            },
            infra=infra,
            error=infra.error
            or "API unavailable — dashboard shows empty state until the backend is reachable.",
        )

    try:
        datasets_payload = client.get("/api/v1/datasets", params={"limit": 100})
        if isinstance(datasets_payload, dict):
            items = datasets_payload.get("items") or []
            datasets_count = len(items)
        elif isinstance(datasets_payload, list):
            datasets_count = len(datasets_payload)
    except ApiError as exc:
        partial.append(f"Datasets: {exc.message}")
        datasets_count = None

    try:
        experiments_payload = client.get(
            "/api/v1/experiments",
            params={"max_results": 100},
        )
        if isinstance(experiments_payload, list):
            experiments = [_normalize_experiment(item) for item in experiments_payload]
    except ApiError as exc:
        partial.append(f"Experiments: {exc.message}")

    experiment_ids = [
        str(item.get("experiment_id"))
        for item in experiments
        if item.get("experiment_id") is not None
    ]

    try:
        if experiment_ids:
            runs_payload = client.post(
                "/api/v1/runs/search",
                json={
                    "experiment_ids": experiment_ids[:20],
                    "filter_string": "",
                    "max_results": 50,
                    "order_by": ["start_time DESC"],
                },
            )
            if isinstance(runs_payload, list):
                runs = [_normalize_run(item) for item in runs_payload]
        else:
            runs = []
    except ApiError as exc:
        partial.append(f"Runs: {exc.message}")

    try:
        models_payload = client.get(
            "/api/v1/registered-models",
            params={"max_results": 100},
        )
        if isinstance(models_payload, dict):
            models_count = len(models_payload.get("items") or [])
        elif isinstance(models_payload, list):
            models_count = len(models_payload)
    except ApiError as exc:
        partial.append(f"Registry: {exc.message}")
        models_count = None

    status_dist: dict[str, int] = {}
    for run in runs:
        key = str(run.get("status") or "UNKNOWN").upper()
        status_dist[key] = status_dist.get(key, 0) + 1

    recent_experiments = sorted(
        experiments,
        key=lambda item: item.get("last_update_time") or item.get("creation_time") or "",
        reverse=True,
    )[:8]

    recent_runs = sorted(
        runs,
        key=lambda item: item.get("start_time") or "",
        reverse=True,
    )[:8]

    experiments_failed = any(msg.startswith("Experiments:") for msg in partial)
    runs_failed = any(msg.startswith("Runs:") for msg in partial)

    if experiments_failed:
        experiments_count: int | None = None
    else:
        experiments_count = len(experiments)

    if runs_failed:
        runs_count: int | None = None
    elif experiments_failed:
        runs_count = None
    else:
        runs_count = len(runs)

    return OverviewData(
        source="api",
        metrics={
            "datasets": datasets_count,
            "experiments": experiments_count,
            "runs": runs_count,
            "registered_models": models_count,
        },
        infra=infra,
        recent_experiments=recent_experiments,
        recent_runs=recent_runs,
        run_status_distribution=status_dist,
        partial_errors=partial,
        error="; ".join(partial) if partial and not (experiments or runs) else None,
    )


def _normalize_experiment(item: Any) -> dict[str, Any]:
    if not isinstance(item, dict):
        return {"name": str(item)}
    return {
        "name": item.get("name") or item.get("experiment_id") or "—",
        "experiment_id": item.get("experiment_id"),
        "lifecycle_stage": item.get("lifecycle_stage") or item.get("lifecycleStage"),
        "last_update_time": item.get("last_update_time")
        or item.get("lastUpdateTime")
        or item.get("creation_time"),
        "creation_time": item.get("creation_time") or item.get("creationTime"),
    }


def _normalize_run(item: Any) -> dict[str, Any]:
    if not isinstance(item, dict):
        return {"run_id": str(item)}
    info = item.get("info") if isinstance(item.get("info"), dict) else {}
    data = item.get("data") if isinstance(item.get("data"), dict) else {}
    metrics_raw = data.get("metrics") if isinstance(data.get("metrics"), dict) else {}
    params_raw = data.get("params") if isinstance(data.get("params"), dict) else {}
    metrics: dict[str, float] = {}
    for key, value in metrics_raw.items():
        try:
            metrics[str(key)] = float(value)
        except (TypeError, ValueError):
            continue
    params = {str(k): str(v) for k, v in params_raw.items()}
    return {
        "run_id": item.get("run_id") or info.get("run_id") or info.get("runId"),
        "run_name": (
            item.get("run_name")
            or info.get("run_name")
            or info.get("runName")
            or (data.get("tags") or {}).get("mlflow.runName")
        ),
        "experiment_id": item.get("experiment_id") or info.get("experiment_id"),
        "status": item.get("status") or info.get("status"),
        "start_time": item.get("start_time") or info.get("start_time") or info.get("startTime"),
        "metrics": metrics,
        "params": params,
    }
