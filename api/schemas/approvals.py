"""HTTP DTOs for Human Approval endpoints."""

from __future__ import annotations

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

ApprovalStatusFilter = Literal["PENDING", "APPROVED", "REJECTED"]


class HumanApprovalDecisionBody(BaseModel):
    """Final decision payload embedded in responses."""

    model_config = ConfigDict(extra="forbid")

    pipeline_run_id: str
    approved: bool
    approver: str
    comment: str | None = None
    approved_at: datetime | None = None


class ApprovalRequestResponse(BaseModel):
    """One human-approval request as returned by the API."""

    model_config = ConfigDict(extra="forbid")

    id: UUID
    pipeline_run_id: str
    quality_gate_decision_id: UUID
    status: ApprovalStatusFilter
    run_id: str
    model_uri: str
    processed_dataset_id: str
    created_at: datetime
    updated_at: datetime
    decision: HumanApprovalDecisionBody | None = None
    release_ready: bool | None = None


class ApprovalListResponse(BaseModel):
    """Paginated approval list."""

    model_config = ConfigDict(extra="forbid")

    items: list[ApprovalRequestResponse]
    limit: int
    offset: int
    status: ApprovalStatusFilter | None = None


class CreateApprovalRequestBody(BaseModel):
    """Create a PENDING approval from a persisted Quality Gate decision."""

    model_config = ConfigDict(extra="forbid")

    pipeline_run_id: str = Field(..., min_length=1)

    @field_validator("pipeline_run_id")
    @classmethod
    def _strip_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("pipeline_run_id must be non-empty.")
        return cleaned


class DecideApprovalBody(BaseModel):
    """Explicit approve/reject payload.

    ``approver`` is an audit attribution string, **not** authentication.
    The decide endpoint requires ``X-Approval-Api-Key``.
    """

    model_config = ConfigDict(extra="forbid")

    approved: bool
    approver: str = Field(..., min_length=1)
    comment: str | None = None

    @field_validator("approver")
    @classmethod
    def _strip_approver(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("approver must be non-empty.")
        return cleaned
