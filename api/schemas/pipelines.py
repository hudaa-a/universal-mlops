"""Schémas Pydantic pour l'API Pipeline runs.

Aligned with ``orchestration.state.PipelineResult`` so the nested
``quality_gate`` field stays the shared ``QualityGateDecision`` contract
(Sabrine). Request body reuses ``PipelineRunConfig``.
"""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from contracts.data import DataAgentResult
from contracts.gate import QualityGateDecision
from contracts.qa import QAReport
from contracts.training import TrainingResult
from orchestration.state import (
    NodeExecutionMeta,
    PipelineNodeName,
    PipelineRunConfig,
    PipelineStatus,
)

# Re-export for OpenAPI / router imports.
PipelineRunCreateRequest = PipelineRunConfig


class PipelineRunResponse(BaseModel):
    """HTTP representation of one pipeline execution.

    Field layout mirrors ``PipelineResult``. ``quality_gate`` is the same
    contract Sabrine persists under ``quality_gate_decisions``.
    """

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
    finished_at: datetime | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None


class PipelineRunSummary(BaseModel):
    """Compact row for execution history listings."""

    model_config = ConfigDict(extra="forbid")

    pipeline_run_id: str
    status: PipelineStatus
    stopped_at: PipelineNodeName | None = None
    started_at: datetime
    finished_at: datetime | None = None
    created_at: datetime
    updated_at: datetime


class PipelineRunListResponse(BaseModel):
    """Paginated recent pipeline runs."""

    model_config = ConfigDict(extra="forbid")

    items: list[PipelineRunSummary]
    limit: int = Field(..., ge=1)
    offset: int = Field(..., ge=0)
