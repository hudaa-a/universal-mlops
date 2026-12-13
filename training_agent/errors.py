"""Domain exceptions for the Training Agent."""

from __future__ import annotations


class TrainingAgentError(Exception):
    """Base error for Training Agent failures."""


class TrainingValidationError(TrainingAgentError):
    """Request, schema, columns or hyperparameters are invalid."""


class TrainingDatasetError(TrainingAgentError):
    """Processed dataset retrieval, integrity or load failed."""


class TrainingModelError(TrainingAgentError):
    """Estimator construction, fit, metrics or model logging failed."""


class TrainingTrackingError(TrainingAgentError):
    """MLflow experiment / run lifecycle failed."""
