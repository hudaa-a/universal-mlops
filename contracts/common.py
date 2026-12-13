"""Cross-cutting contract primitives."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class PipelineRef(BaseModel):
    """End-to-end correlation identifiers for one pipeline execution."""

    model_config = ConfigDict(extra="forbid")

    pipeline_run_id: str = Field(
        ...,
        min_length=1,
        description="Shared correlation id for Data → Training → QA → Release.",
    )
    request_id: str = Field(
        ...,
        min_length=1,
        description="Idempotency key for the current agent invocation.",
    )

    @field_validator("pipeline_run_id", "request_id")
    @classmethod
    def _non_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("identifier must be non-empty.")
        return cleaned


class AgentError(BaseModel):
    """Structured failure payload returned by any agent."""

    model_config = ConfigDict(extra="forbid")

    code: str = Field(..., min_length=1, description="Stable machine code.")
    message: str = Field(..., min_length=1, description="Safe human message.")
    retryable: bool = False
    details: dict[str, str] = Field(default_factory=dict)

    @field_validator("code", "message")
    @classmethod
    def _strip_required(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("must be non-empty.")
        return cleaned


class ColumnSchema(BaseModel):
    """One column in a tabular dataset schema."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1)
    dtype: str = Field(..., min_length=1)
    nullable: bool = True

    @field_validator("name", "dtype")
    @classmethod
    def _strip(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("must be non-empty.")
        return cleaned


class DatasetSchema(BaseModel):
    """Tabular schema produced by the Data Agent for Training."""

    model_config = ConfigDict(extra="forbid")

    columns: list[ColumnSchema] = Field(..., min_length=1)
    row_count: int = Field(..., ge=0)

    @property
    def column_names(self) -> list[str]:
        return [column.name for column in self.columns]


def json_ready(model: BaseModel) -> dict[str, Any]:
    """Serialize a contract model to plain JSON-compatible data."""
    return model.model_dump(mode="json")
