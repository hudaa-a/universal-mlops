"""Domain exceptions for pipeline execution tracking."""

from __future__ import annotations


class PipelineRunError(Exception):
    """Base error for pipeline run persistence / execution."""


class PipelineRunValidationError(PipelineRunError):
    """Invalid pipeline run identifier or payload."""


class PipelineRunConflictError(PipelineRunError):
    """A pipeline run already exists for the given pipeline_run_id."""


class PipelineRunNotFoundError(PipelineRunError):
    """No pipeline run exists for the given pipeline_run_id."""


class PipelineRunPersistenceError(PipelineRunError):
    """Reading or writing pipeline_runs failed."""
