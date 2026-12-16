"""Pipeline monitoring via Houda's Pipeline API (FastAPI only).

Confirmed contract (``api/schemas/pipelines.py``)::

    GET  /api/v1/pipelines/runs?limit=&offset=
         → ``PipelineRunListResponse`` (summary rows: id, status, times)
    GET  /api/v1/pipelines/runs/{pipeline_run_id}
         → ``PipelineRunResponse`` (full ``PipelineResult`` + created/updated)

    POST /api/v1/pipelines/runs
         → ``PipelineRunConfig`` body, returns ``PipelineRunResponse`` (201)

Detail payloads include ``qa_report``, ``quality_gate``, ``node_meta``.
List payloads are summaries without nested QA/gate.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

from services.api_client import ApiClient, ApiError

_PIPELINES_PATH = "/api/v1/pipelines/runs"


@dataclass(frozen=True)
class NodeMetaView:
    node: str
    request_id: str | None
    started_at: str | None
    finished_at: str | None
    status: str | None
    error_code: str | None


@dataclass
class PipelineRunView:
    pipeline_run_id: str
    status: str
    stopped_at: str | None = None
    node_meta: list[NodeMetaView] = field(default_factory=list)
    qa_decision: str | None = None
    qa_reasons: list[str] = field(default_factory=list)
    gate_release_eligible: bool | None = None
    gate_qa_decision: str | None = None
    gate_reasons: list[str] = field(default_factory=list)
    run_id: str | None = None
    model_uri: str | None = None
    processed_dataset_id: str | None = None
    started_at: str | None = None
    finished_at: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class PipelineListResult:
    items: list[PipelineRunView]
    limit: int
    offset: int


def _node_meta(raw: Any) -> list[NodeMetaView]:
    if not isinstance(raw, list):
        return []
    out: list[NodeMetaView] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        out.append(
            NodeMetaView(
                node=str(item.get("node") or ""),
                request_id=item.get("request_id"),
                started_at=item.get("started_at"),
                finished_at=item.get("finished_at"),
                status=item.get("status"),
                error_code=item.get("error_code"),
            )
        )
    return out


def pipeline_from_payload(payload: Any) -> PipelineRunView:
    if not isinstance(payload, dict):
        raise ApiError("Invalid pipeline payload from API.")
    qa = payload.get("qa_report") if isinstance(payload.get("qa_report"), dict) else {}
    gate = (
        payload.get("quality_gate")
        if isinstance(payload.get("quality_gate"), dict)
        else {}
    )
    training = (
        payload.get("training_result")
        if isinstance(payload.get("training_result"), dict)
        else {}
    )
    return PipelineRunView(
        pipeline_run_id=str(payload.get("pipeline_run_id") or ""),
        status=str(payload.get("status") or ""),
        stopped_at=payload.get("stopped_at"),
        node_meta=_node_meta(payload.get("node_meta")),
        qa_decision=qa.get("decision") if qa else None,
        qa_reasons=list(qa.get("reasons") or []) if qa else [],
        gate_release_eligible=gate.get("release_eligible") if gate else None,
        gate_qa_decision=gate.get("qa_decision") if gate else None,
        gate_reasons=list(gate.get("reasons") or []) if gate else [],
        run_id=gate.get("run_id") or training.get("run_id"),
        model_uri=gate.get("model_uri"),
        processed_dataset_id=gate.get("processed_dataset_id"),
        started_at=payload.get("started_at"),
        finished_at=payload.get("finished_at"),
        raw=payload,
    )


# Mirrors ``contracts.enums.TaskType`` (the frontend must not import backend
# packages). A unit test checks this tuple against the backend Literal.
TASK_TYPES: tuple[str, ...] = ("classification", "regression")


def build_pipeline_run_payload(
    *,
    source_dataset_id: str,
    task_type: str,
    target_column: str,
    release_eligible: bool = False,
    pipeline_run_id: str | None = None,
    request_id: str | None = None,
) -> dict[str, Any]:
    """Build the JSON body of ``POST /api/v1/pipelines/runs``.

    Shape follows ``orchestration.state.PipelineRunConfig``. Only the required
    fields are sent, plus ``quality_gate`` when eligibility is requested; every
    other option (cleaning, hyperparams, qa_policy, ...) keeps the backend
    default. ``pipeline_run_id`` and ``request_id`` use ``str(uuid4())`` like
    the rest of the project.
    """
    dataset_id = (source_dataset_id or "").strip()
    if not dataset_id:
        raise ApiError("Select a dataset first.")
    if task_type not in TASK_TYPES:
        raise ApiError(f"task_type must be one of: {', '.join(TASK_TYPES)}.")
    target = (target_column or "").strip()
    if not target:
        raise ApiError("Target column is required.")

    run_id = pipeline_run_id or str(uuid4())
    payload: dict[str, Any] = {
        "pipeline_run_id": run_id,
        "data": {
            "pipeline_run_id": run_id,
            "request_id": request_id or str(uuid4()),
            "source_dataset_id": dataset_id,
        },
        "training": {
            "task_type": task_type,
            "target_column": target,
        },
    }
    if release_eligible:
        payload["quality_gate"] = {"release_eligible": True}
    return payload


def start_pipeline_run(
    client: ApiClient, payload: dict[str, Any]
) -> PipelineRunView:
    """POST /api/v1/pipelines/runs (synchronous on the backend).

    The endpoint runs the whole pipeline before answering, so the long
    client timeout (``FRONTEND_API_UPLOAD_TIMEOUT_SECONDS``) is used instead
    of the short default read timeout.
    """
    response = client.request("POST", _PIPELINES_PATH, json=payload, upload=True)
    return pipeline_from_payload(response)


def get_pipeline_run(
    client: ApiClient, pipeline_run_id: str
) -> PipelineRunView:
    """GET one pipeline run. Raises ``ApiError`` if Houda's API is missing."""
    payload = client.get(f"{_PIPELINES_PATH}/{pipeline_run_id}")
    return pipeline_from_payload(payload)


def list_pipeline_runs(
    client: ApiClient,
    *,
    limit: int = 50,
    offset: int = 0,
) -> PipelineListResult:
    payload = client.get(
        _PIPELINES_PATH, params={"limit": limit, "offset": offset}
    )
    if isinstance(payload, list):
        items = [pipeline_from_payload(item) for item in payload]
        return PipelineListResult(items=items, limit=limit, offset=offset)
    if not isinstance(payload, dict):
        raise ApiError("Invalid pipeline list payload from API.")
    items_raw = payload.get("items") or payload.get("runs") or []
    if not isinstance(items_raw, list):
        raise ApiError("Invalid pipeline list items from API.")
    return PipelineListResult(
        items=[pipeline_from_payload(item) for item in items_raw],
        limit=int(payload.get("limit") or limit),
        offset=int(payload.get("offset") or offset),
    )
