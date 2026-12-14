"""Domain exceptions for the Quality Gate."""

from __future__ import annotations


class QualityGateError(Exception):
    """Base error for Quality Gate failures."""


class QualityGateValidationError(QualityGateError):
    """Incoming QA report or policy input is invalid."""


class QualityGateConflictError(QualityGateError):
    """A contradictory gate decision already exists for the pipeline run."""


class QualityGatePersistenceError(QualityGateError):
    """Persisting or reading a Quality Gate decision failed."""


class QualityGateNotFoundError(QualityGateError):
    """No gate decision exists for the given pipeline_run_id."""
