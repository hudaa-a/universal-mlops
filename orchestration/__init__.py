"""LangGraph orchestration: Data → Training → QA → Quality Gate.

Public API
----------
``run_pipeline(config: PipelineRunConfig, ...) -> PipelineResult``
``build_pipeline_graph()``

Agents are invoked only through their public entry points
(``prepare_dataset``, ``train_model``, ``evaluate_qa``) and the Quality
Gate service (``evaluate_quality_gate``). Human approval and Kubernetes
release are out of scope.
"""

from orchestration.errors import OrchestrationError, OrchestrationValidationError
from orchestration.graph import build_pipeline_graph, run_pipeline
from orchestration.mapping import (
    build_qa_request,
    build_quality_gate_decision,
    build_training_request,
    quality_gate_policy_from_spec,
)
from orchestration.state import (
    NodeExecutionMeta,
    PipelineResult,
    PipelineRunConfig,
    PipelineState,
    QualityGateSpec,
    TrainingSpec,
)

__all__ = [
    "NodeExecutionMeta",
    "OrchestrationError",
    "OrchestrationValidationError",
    "PipelineResult",
    "PipelineRunConfig",
    "PipelineState",
    "QualityGateSpec",
    "TrainingSpec",
    "build_pipeline_graph",
    "build_qa_request",
    "build_quality_gate_decision",
    "build_training_request",
    "quality_gate_policy_from_spec",
    "run_pipeline",
]
