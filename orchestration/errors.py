"""Domain errors for the pipeline orchestration layer."""

from __future__ import annotations


class OrchestrationError(Exception):
    """Base orchestration failure."""


class OrchestrationValidationError(OrchestrationError):
    """Invalid pipeline configuration or state transition."""
