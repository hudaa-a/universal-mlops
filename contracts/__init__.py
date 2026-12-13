"""Shared multi-agent pipeline contracts (Pydantic v2).

These models define handoff payloads between Data, Training, QA, Quality
Gate, Human Approval and Release. They are intentionally separate from
``api.schemas`` HTTP DTOs and do not implement agent business logic.
"""

from contracts.common import (
    AgentError,
    ColumnSchema,
    DatasetSchema,
    PipelineRef,
    json_ready,
)
from contracts.data import (
    CleaningConfig,
    DataAgentRequest,
    DataAgentResult,
    DatasetLineage,
    QualityGates,
    QualityReport,
)
from contracts.enums import (
    AgentStatus,
    InvalidValueStrategy,
    NullStrategy,
    QACheckStatus,
    QADecision,
    RegistryOutcome,
    TaskType,
)
from contracts.gate import HumanApproval, QualityGateDecision, ReleaseRequest
from contracts.qa import (
    MetricBound,
    QACheckResult,
    QAEvaluationRequest,
    QAPolicy,
    QAReport,
)
from contracts.training import TrainingRequest, TrainingResult

__all__ = [
    "AgentError",
    "AgentStatus",
    "CleaningConfig",
    "ColumnSchema",
    "DataAgentRequest",
    "DataAgentResult",
    "DatasetLineage",
    "DatasetSchema",
    "HumanApproval",
    "InvalidValueStrategy",
    "MetricBound",
    "NullStrategy",
    "PipelineRef",
    "QACheckResult",
    "QACheckStatus",
    "QADecision",
    "QAEvaluationRequest",
    "QAPolicy",
    "QAReport",
    "QualityGateDecision",
    "QualityGates",
    "QualityReport",
    "RegistryOutcome",
    "ReleaseRequest",
    "TaskType",
    "TrainingRequest",
    "TrainingResult",
    "json_ready",
]
