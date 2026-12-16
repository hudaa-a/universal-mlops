"""Pipeline execution tracking and API-facing service.

Public API
----------
``execute_pipeline_run(config, ...) -> PipelineResult``
``get_pipeline_run(pipeline_run_id, ...) -> StoredPipelineRun``
``list_pipeline_runs(...) -> list[StoredPipelineRun]``

Orchestration remains in ``orchestration.run_pipeline``. Quality Gate
persistence stays in ``quality_gate`` (sql/003). A release-eligible
SUCCEEDED run then calls ``human_approval.create_approval_request``.
"""

from pipeline_runs.errors import (
    PipelineRunConflictError,
    PipelineRunError,
    PipelineRunNotFoundError,
    PipelineRunPersistenceError,
    PipelineRunValidationError,
)
from pipeline_runs.repository import StoredPipelineRun
from pipeline_runs.service import (
    execute_pipeline_run,
    get_pipeline_run,
    list_pipeline_runs,
)

__all__ = [
    "PipelineRunConflictError",
    "PipelineRunError",
    "PipelineRunNotFoundError",
    "PipelineRunPersistenceError",
    "PipelineRunValidationError",
    "StoredPipelineRun",
    "execute_pipeline_run",
    "get_pipeline_run",
    "list_pipeline_runs",
]
