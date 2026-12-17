"""Release Agent: approved Kubernetes deployment of MLflow model candidates.

Public API
----------
``release_model(request: ReleaseRequest, ...) -> ReleaseResult``

Example::

    from contracts import ReleaseRequest
    from release_agent import release_model

    result = release_model(release_request, deployer=in_memory_deployer)

Security
--------
- Only this package may talk to Kubernetes.
- No deploy without Quality Gate eligibility and explicit human approval.
- Champion alias is set only after a successful rollout and health check.
"""

from release_agent.errors import (
    ReleaseAgentError,
    ReleaseApprovalError,
    ReleaseConfigurationError,
    ReleaseDeployError,
    ReleaseGateError,
    ReleaseMetadataError,
    ReleaseValidationError,
)
from release_agent.k8s import InMemoryDeployer, KubectlDeployer, ReleaseKubeSettings
from release_agent.results import ReleaseResult
from release_agent.service import release_model

__all__ = [
    "InMemoryDeployer",
    "KubectlDeployer",
    "ReleaseAgentError",
    "ReleaseApprovalError",
    "ReleaseConfigurationError",
    "ReleaseDeployError",
    "ReleaseGateError",
    "ReleaseKubeSettings",
    "ReleaseMetadataError",
    "ReleaseResult",
    "ReleaseValidationError",
    "release_model",
]
