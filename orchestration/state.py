"""Typed pipeline configuration, LangGraph state, and final result."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, NotRequired, TypedDict

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from contracts.data import DataAgentRequest, DataAgentResult
from contracts.enums import TaskType
from contracts.gate import QualityGateDecision
from contracts.qa import QAPolicy, QAReport
from contracts.training import TrainingResult

PipelineStatus = Literal["RUNNING", "SUCCEEDED", "FAILED", "ERROR"]
# Graph node names must not collide with PipelineState keys (LangGraph rule).
# The decision payload remains state key ``quality_gate``.
PipelineNodeName = Literal["data", "training", "qa", "apply_gate"]


class TrainingSpec(BaseModel):
    """Training parameters supplied by the orchestrator (not by Data)."""

    model_config = ConfigDict(extra="forbid")

    task_type: TaskType
    target_column: str = Field(..., min_length=1)
    feature_columns: list[str] | None = None
    model_type: str | None = None
    random_seed: int = 42
    hyperparams: dict[str, str | int | float | bool] = Field(default_factory=dict)
    experiment_name: str | None = None
    register_candidate: bool = False
    registered_model_name: str | None = None
    request_id: str | None = Field(
        default=None,
        description="Optional Training request_id; default {pipeline_run_id}:training.",
    )

    @field_validator("target_column")
    @classmethod
    def _target(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("target_column must be non-empty.")
        return cleaned


class QualityGateSpec(BaseModel):
    """Explicit Quality Gate policy inputs (eligibility is never inferred alone)."""

    model_config = ConfigDict(extra="forbid")

    policy_id: str = Field(default="default-v1", min_length=1)
    release_eligible: bool = Field(
        default=False,
        description=(
            "Explicit eligibility flag applied only when QA decision is PASS; "
            "ignored (forced false) when QA is FAIL."
        ),
    )


class PipelineRunConfig(BaseModel):
    """Input configuration for one end-to-end pipeline execution."""

    model_config = ConfigDict(extra="forbid")

    pipeline_run_id: str = Field(..., min_length=1)
    data: DataAgentRequest
    training: TrainingSpec
    qa_policy: QAPolicy = Field(default_factory=QAPolicy)
    qa_request_id: str | None = None
    quality_gate: QualityGateSpec = Field(default_factory=QualityGateSpec)

    @field_validator("pipeline_run_id")
    @classmethod
    def _pipeline_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("pipeline_run_id must be non-empty.")
        return cleaned

    @model_validator(mode="after")
    def _align_data_pipeline_id(self) -> PipelineRunConfig:
        if self.data.pipeline_run_id != self.pipeline_run_id:
            self.data = self.data.model_copy(
                update={"pipeline_run_id": self.pipeline_run_id}
            )
        return self

    def data_request_id(self) -> str:
        return self.data.request_id

    def training_request_id(self) -> str:
        if self.training.request_id:
            return self.training.request_id
        return f"{self.pipeline_run_id}:training"

    def resolved_qa_request_id(self) -> str:
        if self.qa_request_id:
            return self.qa_request_id
        return f"{self.pipeline_run_id}:qa"


class NodeExecutionMeta(BaseModel):
    """Trace metadata for one node execution."""

    model_config = ConfigDict(extra="forbid")

    node: PipelineNodeName
    request_id: str | None = None
    started_at: datetime
    finished_at: datetime | None = None
    status: str | None = None
    error_code: str | None = None


class PipelineResult(BaseModel):
    """Final orchestration outcome (public API return type)."""

    model_config = ConfigDict(extra="forbid")

    pipeline_run_id: str
    status: PipelineStatus
    stopped_at: PipelineNodeName | None = None
    data_result: DataAgentResult | None = None
    training_result: TrainingResult | None = None
    qa_report: QAReport | None = None
    quality_gate: QualityGateDecision | None = None
    node_meta: list[NodeExecutionMeta] = Field(default_factory=list)
    started_at: datetime
    finished_at: datetime


class PipelineState(TypedDict):
    """LangGraph shared state for Data → Training → QA → Quality Gate."""

    pipeline_run_id: str
    config: PipelineRunConfig
    status: PipelineStatus
    stopped_at: NotRequired[PipelineNodeName | None]
    data_result: NotRequired[DataAgentResult | None]
    training_result: NotRequired[TrainingResult | None]
    qa_report: NotRequired[QAReport | None]
    quality_gate: NotRequired[QualityGateDecision | None]
    node_meta: list[NodeExecutionMeta]
    started_at: datetime
    finished_at: NotRequired[datetime | None]
    # Injected runtime settings / callables (not serialized as contracts).
    runtime: dict[str, Any]
