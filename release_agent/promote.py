"""Post-approval Model Registry promotion (champion alias only after deploy).

Training may assign ``candidate``. Only the Release Agent may set
``champion`` after Quality Gate eligibility, human approval, and a
successful rollout (and health checks, when they are enabled).
"""

from __future__ import annotations

from model_artifacts.errors import (
    ModelArtifactError,
    ModelArtifactValidationError,
)
from model_artifacts.registry import set_model_alias
from release_agent.errors import ReleaseDeployError
from tracking.config import MlflowSettings

CHAMPION_ALIAS = "champion"
FORBIDDEN_PRE_APPROVAL_ALIASES = frozenset({"champion", "production"})


def promote_champion_alias(
    *,
    registered_model_name: str,
    model_version: str,
    settings: MlflowSettings | None = None,
) -> str:
    """Set the ``champion`` alias on an approved, deployed model version."""
    try:
        set_model_alias(
            registered_model_name,
            CHAMPION_ALIAS,
            str(model_version),
            settings=settings,
        )
    except (ModelArtifactError, ModelArtifactValidationError) as exc:
        raise ReleaseDeployError(
            f"Failed to promote champion alias: {exc}"
        ) from exc
    return CHAMPION_ALIAS
