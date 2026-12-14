"""Build and run the LangGraph Data → Training → QA → Quality Gate workflow."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Callable

from langgraph.graph import END, START, StateGraph

from data_agent.service import prepare_dataset
from db.config import PostgresSettings
from orchestration.nodes import (
    data_node,
    quality_gate_node,
    qa_node,
    route_after_data,
    route_after_qa,
    route_after_training,
    training_node,
)
from orchestration.state import (
    PipelineResult,
    PipelineRunConfig,
    PipelineState,
)
from qa_agent.service import evaluate_qa
from storage.config import MinioSettings
from tracking.config import MlflowSettings
from training_agent.service import train_model


def build_pipeline_graph() -> Any:
    """Compile the deterministic multi-agent StateGraph."""
    graph = StateGraph(PipelineState)
    graph.add_node("data", data_node)
    graph.add_node("training", training_node)
    graph.add_node("qa", qa_node)
    # Node id must not collide with state key ``quality_gate``.
    graph.add_node("apply_gate", quality_gate_node)

    graph.add_edge(START, "data")
    graph.add_conditional_edges(
        "data",
        route_after_data,
        {"training": "training", "end": END},
    )
    graph.add_conditional_edges(
        "training",
        route_after_training,
        {"qa": "qa", "end": END},
    )
    graph.add_conditional_edges(
        "qa",
        route_after_qa,
        {"apply_gate": "apply_gate", "end": END},
    )
    graph.add_edge("apply_gate", END)
    return graph.compile()


def run_pipeline(
    config: PipelineRunConfig,
    *,
    postgres_settings: PostgresSettings | None = None,
    minio_settings: MinioSettings | None = None,
    mlflow_settings: MlflowSettings | None = None,
    prepare_dataset_fn: Callable[..., Any] | None = None,
    train_model_fn: Callable[..., Any] | None = None,
    evaluate_qa_fn: Callable[..., Any] | None = None,
    evaluate_quality_gate_fn: Callable[..., Any] | None = None,
    persist_quality_gate: bool = True,
    verify_mlflow_run: bool = True,
    verify_dataset: bool = True,
) -> PipelineResult:
    """Execute Data → Training → QA → Quality Gate and return ``PipelineResult``.

    The Quality Gate node calls ``quality_gate.evaluate_quality_gate`` (via
    ``build_quality_gate_decision``) and persists when ``persist_quality_gate``
    is true. Human approval and Kubernetes release remain out of scope.
    """
    if not isinstance(config, PipelineRunConfig):
        config = PipelineRunConfig.model_validate(config)

    started = datetime.now(timezone.utc)
    runtime = {
        "postgres_settings": postgres_settings,
        "minio_settings": minio_settings,
        "mlflow_settings": mlflow_settings,
        "prepare_dataset": prepare_dataset_fn or prepare_dataset,
        "train_model": train_model_fn or train_model,
        "evaluate_qa": evaluate_qa_fn or evaluate_qa,
        "evaluate_quality_gate": evaluate_quality_gate_fn,
        "persist_quality_gate": persist_quality_gate,
        "verify_mlflow_run": verify_mlflow_run,
        "verify_dataset": verify_dataset,
    }
    initial: PipelineState = {
        "pipeline_run_id": config.pipeline_run_id,
        "config": config,
        "status": "RUNNING",
        "stopped_at": None,
        "data_result": None,
        "training_result": None,
        "qa_report": None,
        "quality_gate": None,
        "node_meta": [],
        "started_at": started,
        "finished_at": None,
        "runtime": runtime,
    }

    compiled = build_pipeline_graph()
    final_state: PipelineState = compiled.invoke(initial)

    finished = final_state.get("finished_at") or datetime.now(timezone.utc)
    status = final_state.get("status") or "ERROR"
    if status == "RUNNING":
        # Graph ended unexpectedly without a terminal status.
        status = "ERROR"

    return PipelineResult(
        pipeline_run_id=final_state["pipeline_run_id"],
        status=status,  # type: ignore[arg-type]
        stopped_at=final_state.get("stopped_at"),
        data_result=final_state.get("data_result"),
        training_result=final_state.get("training_result"),
        qa_report=final_state.get("qa_report"),
        quality_gate=final_state.get("quality_gate"),
        node_meta=list(final_state.get("node_meta") or []),
        started_at=final_state["started_at"],
        finished_at=finished,
    )
