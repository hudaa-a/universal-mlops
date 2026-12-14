"""Application-level approval request models.

``contracts.HumanApproval`` only models the final boolean decision
(``approved`` + ``approver`` + optional ``comment`` / ``approved_at``).
There is no PENDING enum in shared contracts — request lifecycle status
lives here for persistence and orchestrator queries.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Literal
from uuid import UUID

from contracts.gate import HumanApproval

# Persistence / orchestrator status — not a contracts.enums value.
ApprovalRequestStatus = Literal["PENDING", "APPROVED", "REJECTED"]


@dataclass(frozen=True)
class ApprovalRequest:
    """Stored human-approval request bound to an eligible Quality Gate."""

    id: UUID
    pipeline_run_id: str
    quality_gate_decision_id: UUID
    status: ApprovalRequestStatus
    run_id: str
    model_uri: str
    processed_dataset_id: str
    created_at: datetime
    updated_at: datetime
    decision: HumanApproval | None = None
