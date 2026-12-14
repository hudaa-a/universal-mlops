"""QA Agent: evaluate TrainingResult under QAPolicy → QAReport.

Public API
----------
``evaluate_qa(request: QAEvaluationRequest, ...) -> QAReport``

Example::

    from contracts import QAEvaluationRequest
    from qa_agent import evaluate_qa

    report = evaluate_qa(qa_request)
"""

from qa_agent.errors import (
    QAAgentError,
    QADatasetError,
    QATrackingError,
    QAValidationError,
)
from qa_agent.service import evaluate_qa

__all__ = [
    "QAAgentError",
    "QADatasetError",
    "QATrackingError",
    "QAValidationError",
    "evaluate_qa",
]
