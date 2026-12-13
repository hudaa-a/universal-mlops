"""Runs via FastAPI ``/api/v1/runs`` only."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from services.api_client import ApiClient, ApiError

_RUNS_PATH = "/api/v1/runs"
_SEARCH_PATH = "/api/v1/runs/search"

KNOWN_RUN_STATUSES = (
    "RUNNING",
    "SCHEDULED",
    "FINISHED",
    "FAILED",
    "KILLED",
)


@dataclass(frozen=True)
class RunInfo:
    run_id: str
    experiment_id: str
    run_name: str | None = None
    status: str | None = None
    start_time: int | None = None
    end_time: int | None = None
    artifact_uri: str | None = None
    lifecycle_stage: str | None = None


@dataclass(frozen=True)
class RunData:
    params: dict[str, str] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)
    tags: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Run:
    """Run as returned by the API."""

    info: RunInfo
    data: RunData


def run_from_payload(payload: Any) -> Run:
    """Parse a single RunResponse dict."""
    if not isinstance(payload, dict):
        raise ApiError("Unexpected run payload from API.")
    info_raw = payload.get("info")
    data_raw = payload.get("data")
    if not isinstance(info_raw, dict):
        raise ApiError("Incomplete run payload from API (missing info).")
    if data_raw is None:
        data_raw = {}
    if not isinstance(data_raw, dict):
        raise ApiError("Unexpected run data payload from API.")

    run_id = info_raw.get("run_id")
    experiment_id = info_raw.get("experiment_id")
    if run_id is None or experiment_id is None:
        raise ApiError("Incomplete run info from API.")

    params_raw = data_raw.get("params") or {}
    metrics_raw = data_raw.get("metrics") or {}
    tags_raw = data_raw.get("tags") or {}
    if not isinstance(params_raw, dict) or not isinstance(tags_raw, dict):
        raise ApiError("Unexpected run params/tags payload from API.")
    if not isinstance(metrics_raw, dict):
        raise ApiError("Unexpected run metrics payload from API.")

    params = {str(k): str(v) for k, v in params_raw.items()}
    tags = {str(k): str(v) for k, v in tags_raw.items()}
    metrics: dict[str, float] = {}
    for key, value in metrics_raw.items():
        try:
            metrics[str(key)] = float(value)
        except (TypeError, ValueError):
            continue

    info = RunInfo(
        run_id=str(run_id),
        experiment_id=str(experiment_id),
        run_name=_optional_str(info_raw.get("run_name")),
        status=_optional_str(info_raw.get("status")),
        start_time=_optional_int(info_raw.get("start_time")),
        end_time=_optional_int(info_raw.get("end_time")),
        artifact_uri=_optional_str(info_raw.get("artifact_uri")),
        lifecycle_stage=_optional_str(info_raw.get("lifecycle_stage")),
    )
    return Run(info=info, data=RunData(params=params, metrics=metrics, tags=tags))


def search_runs(
    client: ApiClient,
    *,
    experiment_ids: list[str],
    filter_string: str = "",
    max_results: int = 1000,
    order_by: list[str] | None = None,
) -> list[Run]:
    """POST /api/v1/runs/search — requires non-empty experiment_ids."""
    cleaned_ids = [str(item).strip() for item in experiment_ids if str(item).strip()]
    if not cleaned_ids:
        raise ApiError(
            "experiment_ids is required and must contain at least one id."
        )
    body: dict[str, Any] = {
        "experiment_ids": cleaned_ids,
        "filter_string": filter_string or "",
        "max_results": max_results,
    }
    if order_by:
        body["order_by"] = list(order_by)
    payload = client.post(_SEARCH_PATH, json=body)
    if not isinstance(payload, list):
        raise ApiError("Unexpected run search payload from API.")
    return [run_from_payload(item) for item in payload]


def get_run(client: ApiClient, run_id: str) -> Run:
    """GET /api/v1/runs/{run_id}."""
    cleaned = str(run_id).strip()
    if not cleaned:
        raise ApiError("run_id is required.")
    payload = client.get(f"{_RUNS_PATH}/{cleaned}")
    return run_from_payload(payload)


def filter_runs_by_status(runs: list[Run], status: str | None) -> list[Run]:
    """Client-side status filter (case-insensitive)."""
    if status is None or not str(status).strip() or str(status).strip().upper() == "ALL":
        return list(runs)
    wanted = str(status).strip().upper()
    return [
        run
        for run in runs
        if (run.info.status or "").upper() == wanted
    ]


def filter_runs_by_query(runs: list[Run], query: str) -> list[Run]:
    """Client-side filter on run_id / run_name."""
    needle = query.strip().lower()
    if not needle:
        return list(runs)
    matched: list[Run] = []
    for run in runs:
        name = (run.info.run_name or "").lower()
        rid = run.info.run_id.lower()
        if needle in name or needle in rid:
            matched.append(run)
    return matched


def status_distribution(runs: list[Run]) -> dict[str, int]:
    """Count runs by status from returned payloads only."""
    counter: Counter[str] = Counter()
    for run in runs:
        key = (run.info.status or "UNKNOWN").upper()
        counter[key] += 1
    return dict(counter)


def collect_metric_keys(runs: list[Run]) -> list[str]:
    """Sorted unique metric keys present on the given runs."""
    keys: set[str] = set()
    for run in runs:
        keys.update(run.data.metrics.keys())
    return sorted(keys)


def runs_as_table_rows(runs: list[Run]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for run in runs:
        rows.append(
            {
                "run_id": run.info.run_id,
                "run_name": run.info.run_name or "—",
                "experiment_id": run.info.experiment_id,
                "status": run.info.status or "—",
                "lifecycle_stage": run.info.lifecycle_stage or "—",
                "start_time": run.info.start_time,
                "end_time": run.info.end_time,
                "artifact_uri": run.info.artifact_uri or "—",
                "params_count": len(run.data.params),
                "metrics_count": len(run.data.metrics),
                "tags_count": len(run.data.tags),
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
