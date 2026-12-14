"""Structured release outcomes.

NOTE (contract gap): ``contracts/`` defines ``ReleaseRequest`` but no
``ReleaseResult``. This agent-local model mirrors other agents' status
vocabulary (``AgentStatus``) without modifying shared contracts.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from contracts.common import AgentError
from contracts.enums import AgentStatus

ReleasePhase = Literal[
    "VALIDATION",
    "ARTIFACT",
    "DEPLOY",
    "PROMOTE",
    "ROLLBACK",
    "COMPLETED",
]


class ReleaseResult(BaseModel):
    """Outcome of ``release_model`` (agent-local; not yet in contracts/)."""

    model_config = ConfigDict(extra="forbid")

    status: AgentStatus
    pipeline_run_id: str = Field(..., min_length=1)
    request_id: str = Field(..., min_length=1)
    phase: ReleasePhase
    run_id: str | None = None
    model_uri: str | None = None
    processed_dataset_id: str | None = None
    deployment_target: str | None = None
    deployment_name: str | None = None
    namespace: str | None = None
    revision: str | None = None
    previous_revision: str | None = None
    rolled_back: bool = False
    artifact_path: str | None = None
    promoted_alias: str | None = None
    registered_model_name: str | None = None
    model_version: str | None = None
    metadata: dict[str, str] = Field(default_factory=dict)
    error: AgentError | None = None

    @field_validator("pipeline_run_id", "request_id")
    @classmethod
    def _ids(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("must be non-empty.")
        return cleaned

    @model_validator(mode="after")
    def _status_rules(self) -> ReleaseResult:
        if self.status == "SUCCEEDED":
            if self.error is not None:
                raise ValueError("SUCCEEDED ReleaseResult must not set error.")
            required = [
                ("run_id", bool(self.run_id)),
                ("model_uri", bool(self.model_uri)),
                ("processed_dataset_id", bool(self.processed_dataset_id)),
                ("deployment_name", bool(self.deployment_name)),
                ("artifact_path", bool(self.artifact_path)),
            ]
            missing = [name for name, ok in required if not ok]
            if missing:
                raise ValueError(
                    "SUCCEEDED ReleaseResult requires: " + ", ".join(missing)
                )
            if self.phase != "COMPLETED":
                raise ValueError("SUCCEEDED ReleaseResult requires phase=COMPLETED.")
            return self
        if self.error is None:
            raise ValueError(f"{self.status} ReleaseResult requires error.")
        return self

    def model_dump_json_ready(self) -> dict[str, Any]:
        return self.model_dump(mode="json")
