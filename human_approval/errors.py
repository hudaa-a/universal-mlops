"""Domain exceptions for Human Approval."""

from __future__ import annotations


class HumanApprovalError(Exception):
    """Base error for Human Approval failures."""


class HumanApprovalValidationError(HumanApprovalError):
    """Invalid input for creating or deciding an approval."""


class HumanApprovalNotEligibleError(HumanApprovalError):
    """Quality Gate did not permit creating an approval request."""


class HumanApprovalConflictError(HumanApprovalError):
    """Duplicate or contradictory approval decision."""


class HumanApprovalNotFoundError(HumanApprovalError):
    """No approval request exists for the pipeline run."""


class HumanApprovalPersistenceError(HumanApprovalError):
    """Persisting or reading approval state failed."""
