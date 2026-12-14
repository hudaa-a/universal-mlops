"""Domain exceptions for the QA Agent."""

from __future__ import annotations


class QAAgentError(Exception):
    """Base error for QA Agent failures."""


class QAValidationError(QAAgentError):
    """Request or TrainingResult cannot be evaluated under the contracts."""


class QATrackingError(QAAgentError):
    """MLflow run lookup or tracking infrastructure failed."""


class QADatasetError(QAAgentError):
    """Dataset metadata / checksum verification failed."""
