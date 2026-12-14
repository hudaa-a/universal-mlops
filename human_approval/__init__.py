"""Human Approval: explicit APPROVED / REJECTED after Quality Gate.

Public API
----------
``create_approval_request(gate) -> ApprovalRequest`` (status PENDING)
``submit_approval_decision(pipeline_run_id, *, approved, approver) -> HumanApproval``
``get_approval_request(pipeline_run_id) -> ApprovalRequest``
``list_approval_requests(*, status="PENDING") -> list[ApprovalRequest]``
``is_release_ready(pipeline_run_id) -> bool``
``build_release_request(pipeline_run_id) -> ReleaseRequest``

PENDING is an application/persistence status. Shared contracts only
model the final ``HumanApproval(approved: bool, ...)``.
"""

from human_approval.errors import (
    HumanApprovalConflictError,
    HumanApprovalError,
    HumanApprovalNotEligibleError,
    HumanApprovalNotFoundError,
    HumanApprovalPersistenceError,
    HumanApprovalValidationError,
)
from human_approval.models import ApprovalRequest, ApprovalRequestStatus
from human_approval.service import (
    build_release_request,
    create_approval_request,
    get_approval_request,
    is_release_ready,
    list_approval_requests,
    submit_approval_decision,
)

__all__ = [
    "ApprovalRequest",
    "ApprovalRequestStatus",
    "HumanApprovalConflictError",
    "HumanApprovalError",
    "HumanApprovalNotEligibleError",
    "HumanApprovalNotFoundError",
    "HumanApprovalPersistenceError",
    "HumanApprovalValidationError",
    "build_release_request",
    "create_approval_request",
    "get_approval_request",
    "is_release_ready",
    "list_approval_requests",
    "submit_approval_decision",
]
