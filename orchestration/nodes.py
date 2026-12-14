"""LangGraph node functions calling existing agent public APIs."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Callable

from contracts.data import DataAgentResult
from contracts.qa import QAReport
from contracts.training import TrainingResult
from orchestration.mapping import (
    build_qa_request,
    build_quality_gate_decision,
    build_training_request,
)
from orchestration.state import (
    NodeExecutionMeta,
    PipelineState,
    PipelineStatus,
)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _append_meta(
    state: PipelineState,
    *,
    node: str,
    request_id: str | None,
    started_at: datetime,
    finished_at: datetime,
    status: str | None,
    error_code: str | None = None,
) -> list[NodeExecutionMeta]:
    meta = list(state.get("node_meta") or [])
    meta.append(
        NodeExecutionMeta(
            node=node,  # type: ignore[arg-type]
            request_id=request_id,
            started_at=started_at,
            finished_at=finished_at,
            status=status,
            error_code=error_code,
        )
    )
    return meta


def _pipeline_status_from_agent(status: str) -> PipelineStatus:
    if status == "SUCCEEDED":
        return "RUNNING"
    if status == "FAILED":
        return "FAILED"
    return "ERROR"


def data_node(state: PipelineState) -> dict[str, Any]:
    """Execute the Data Agent."""
    runtime = state["runtime"]
    prepare_dataset: Callable[..., DataAgentResult] = runtime["prepare_dataset"]
    config = state["config"]
    started = _now()

    data_request = config.data.model_copy(
        update={"pipeline_run_id": config.pipeline_run_id}
    )
    result = prepare_dataset(
        data_request,
        postgres_settings=runtime.get("postgres_settings"),
        minio_settings=runtime.get("minio_settings"),
    )
    finished = _now()
    error_code = result.error.code if result.error else None
    updates: dict[str, Any] = {
        "data_result": result,
        "node_meta": _append_meta(
            state,
            node="data",
            request_id=data_request.request_id,
            started_at=started,
            finished_at=finished,
            status=result.status,
            error_code=error_code,
        ),
    }
    if result.status != "SUCCEEDED":
        updates["status"] = _pipeline_status_from_agent(result.status)
        updates["stopped_at"] = "data"
        updates["finished_at"] = finished
    return updates


def training_node(state: PipelineState) -> dict[str, Any]:
    """Execute the Training Agent after a successful Data step."""
    runtime = state["runtime"]
    train_model: Callable[..., TrainingResult] = runtime["train_model"]
    config = state["config"]
    data_result = state.get("data_result")
    if data_result is None or data_result.status != "SUCCEEDED":
        finished = _now()
        return {
            "status": "ERROR",
            "stopped_at": "training",
            "finished_at": finished,
            "node_meta": _append_meta(
                state,
                node="training",
                request_id=config.training_request_id(),
                started_at=finished,
                finished_at=finished,
                status="ERROR",
                error_code="MISSING_DATA_RESULT",
            ),
        }

    started = _now()
    training_request = build_training_request(data_result, config=config)
    result = train_model(
        training_request,
        postgres_settings=runtime.get("postgres_settings"),
        minio_settings=runtime.get("minio_settings"),
        mlflow_settings=runtime.get("mlflow_settings"),
    )
    finished = _now()
    error_code = result.error.code if result.error else None
    updates: dict[str, Any] = {
        "training_result": result,
        "node_meta": _append_meta(
            state,
            node="training",
            request_id=training_request.request_id,
            started_at=started,
            finished_at=finished,
            status=result.status,
            error_code=error_code,
        ),
    }
    if result.status != "SUCCEEDED":
        updates["status"] = _pipeline_status_from_agent(result.status)
        updates["stopped_at"] = "training"
        updates["finished_at"] = finished
    return updates


def qa_node(state: PipelineState) -> dict[str, Any]:
    """Execute the QA Agent after a successful Training step."""
    runtime = state["runtime"]
    evaluate_qa: Callable[..., QAReport] = runtime["evaluate_qa"]
    config = state["config"]
    training_result = state.get("training_result")
    if training_result is None or training_result.status != "SUCCEEDED":
        finished = _now()
        return {
            "status": "ERROR",
            "stopped_at": "qa",
            "finished_at": finished,
            "node_meta": _append_meta(
                state,
                node="qa",
                request_id=config.resolved_qa_request_id(),
                started_at=finished,
                finished_at=finished,
                status="ERROR",
                error_code="MISSING_TRAINING_RESULT",
            ),
        }

    started = _now()
    qa_request = build_qa_request(training_result, config=config)
    report = evaluate_qa(
        qa_request,
        mlflow_settings=runtime.get("mlflow_settings"),
        postgres_settings=runtime.get("postgres_settings"),
        verify_mlflow_run=runtime.get("verify_mlflow_run", True),
        verify_dataset=runtime.get("verify_dataset", True),
    )
    finished = _now()
    error_code = report.error.code if report.error else None
    updates: dict[str, Any] = {
        "qa_report": report,
        "node_meta": _append_meta(
            state,
            node="qa",
            request_id=qa_request.request_id,
            started_at=started,
            finished_at=finished,
            status=report.decision,
            error_code=error_code,
        ),
    }
    if report.decision == "ERROR":
        updates["status"] = "ERROR"
        updates["stopped_at"] = "qa"
        updates["finished_at"] = finished
    elif report.decision == "FAIL":
        # Continue to Quality Gate (technical ERROR is the only QA stop).
        updates["status"] = "RUNNING"
    return updates


def quality_gate_node(state: PipelineState) -> dict[str, Any]:
    """Apply Quality Gate via ``evaluate_quality_gate`` after a non-ERROR QA report."""
    runtime = state["runtime"]
    config = state["config"]
    qa_report = state.get("qa_report")
    started = _now()
    if qa_report is None or qa_report.decision == "ERROR":
        finished = _now()
        return {
            "status": "ERROR",
            "stopped_at": "apply_gate",
            "finished_at": finished,
            "node_meta": _append_meta(
                state,
                node="apply_gate",
                request_id=None,
                started_at=started,
                finished_at=finished,
                status="ERROR",
                error_code="QA_ERROR_SKIPPED_GATE",
            ),
        }

    evaluate_gate = runtime.get("evaluate_quality_gate") or build_quality_gate_decision
    persist = bool(runtime.get("persist_quality_gate", True))
    decision = evaluate_gate(
        qa_report,
        spec=config.quality_gate,
        persist=persist,
        postgres_settings=runtime.get("postgres_settings"),
    )
    finished = _now()
    final_status: PipelineStatus
    if qa_report.decision == "FAIL":
        final_status = "FAILED"
    else:
        final_status = "SUCCEEDED"

    return {
        "quality_gate": decision,
        "status": final_status,
        "stopped_at": None,
        "finished_at": finished,
        "node_meta": _append_meta(
            state,
            node="apply_gate",
            request_id=None,
            started_at=started,
            finished_at=finished,
            status=(
                "ELIGIBLE" if decision.release_eligible else "INELIGIBLE"
            ),
            error_code=None,
        ),
    }


def route_after_data(state: PipelineState) -> str:
    result = state.get("data_result")
    if result is not None and result.status == "SUCCEEDED":
        return "training"
    return "end"


def route_after_training(state: PipelineState) -> str:
    result = state.get("training_result")
    if result is not None and result.status == "SUCCEEDED":
        return "qa"
    return "end"


def route_after_qa(state: PipelineState) -> str:
    report = state.get("qa_report")
    if report is None:
        return "end"
    if report.decision == "ERROR":
        return "end"
    # PASS and FAIL both proceed to the Quality Gate node.
    return "apply_gate"
