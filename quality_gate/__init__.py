"""Quality Gate: QAReport → QualityGateDecision (release eligibility).

Public API
----------
``evaluate_quality_gate(report, ...) -> QualityGateDecision``
``get_quality_gate_decision(pipeline_run_id, ...) -> QualityGateDecision``

Example::

    from quality_gate import evaluate_quality_gate, QualityGatePolicy

    decision = evaluate_quality_gate(qa_report, persist=True)
"""

from quality_gate.errors import (
    QualityGateConflictError,
    QualityGateError,
    QualityGateNotFoundError,
    QualityGatePersistenceError,
    QualityGateValidationError,
)
from quality_gate.policy import QualityGatePolicy
from quality_gate.service import evaluate_quality_gate, get_quality_gate_decision

__all__ = [
    "QualityGateConflictError",
    "QualityGateError",
    "QualityGateNotFoundError",
    "QualityGatePersistenceError",
    "QualityGatePolicy",
    "QualityGateValidationError",
    "evaluate_quality_gate",
    "get_quality_gate_decision",
]
