"""Domain exceptions for the Release Agent."""

from __future__ import annotations


class ReleaseAgentError(Exception):
    """Base error for Release Agent failures."""


class ReleaseValidationError(ReleaseAgentError):
    """Request, gate, approval or candidate metadata is invalid."""


class ReleaseApprovalError(ReleaseAgentError):
    """Human approval missing, pending, rejected or inconsistent."""


class ReleaseGateError(ReleaseAgentError):
    """Quality Gate decision is not eligible for release."""


class ReleaseMetadataError(ReleaseAgentError):
    """MLflow run / registry candidate metadata is inconsistent."""


class ReleaseDeployError(ReleaseAgentError):
    """Kubernetes deploy or rollback failed."""


class ReleaseReadinessError(ReleaseDeployError):
    """The model server did not become ready after rollout."""


class ReleaseInferenceError(ReleaseDeployError):
    """The optional prediction check failed after the server was ready."""


class ReleaseConfigurationError(ReleaseAgentError):
    """Kubernetes / release configuration is missing or invalid."""
