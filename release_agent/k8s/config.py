"""Kubernetes settings for the Release Agent only.

Credentials and cluster endpoints come from the process environment
(or an injected ``ReleaseKubeSettings``). Nothing is hardcoded for
production. Other agents must not import or reuse these settings.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from release_agent.errors import ReleaseConfigurationError


@dataclass(frozen=True)
class ReleaseKubeSettings:
    """Validated Kubernetes release settings (no secrets in repr by design)."""

    namespace: str
    kubeconfig_path: str | None
    context: str | None
    container_image: str
    mlflow_tracking_uri: str
    dry_run: bool = False

    def client_env(self) -> dict[str, str]:
        """Environment fragment for kubectl subprocess (no password fields)."""
        env: dict[str, str] = {}
        if self.kubeconfig_path:
            env["KUBECONFIG"] = self.kubeconfig_path
        return env


def get_kube_settings(
    *,
    environ: dict[str, str] | None = None,
) -> ReleaseKubeSettings:
    """Build settings from environment variables.

    Recognised variables (all optional except when deploying for real):

    - ``RELEASE_K8S_NAMESPACE`` (default: ``mlops-release``)
    - ``RELEASE_KUBECONFIG`` (path; unset → kubectl default discovery)
    - ``RELEASE_K8S_CONTEXT``
    - ``RELEASE_K8S_CONTAINER_IMAGE`` (default: ``mlops-model-server:local``)
    - ``RELEASE_MLFLOW_TRACKING_URI`` (preferred) or ``MLFLOW_TRACKING_URI``
      (injected into pods so ``runs:/`` URIs resolve)
    - ``RELEASE_K8S_DRY_RUN`` (``true``/``1``/``yes`` → server-side dry-run)
    """
    env = environ if environ is not None else dict(os.environ)
    namespace = (env.get("RELEASE_K8S_NAMESPACE") or "mlops-release").strip()
    if not namespace:
        raise ReleaseConfigurationError("RELEASE_K8S_NAMESPACE is empty.")

    kubeconfig = (env.get("RELEASE_KUBECONFIG") or "").strip() or None
    context = (env.get("RELEASE_K8S_CONTEXT") or "").strip() or None
    image = (
        env.get("RELEASE_K8S_CONTAINER_IMAGE") or "mlops-model-server:local"
    ).strip()
    if not image:
        raise ReleaseConfigurationError("RELEASE_K8S_CONTAINER_IMAGE is empty.")

    tracking = (
        (env.get("RELEASE_MLFLOW_TRACKING_URI") or "").strip()
        or (env.get("MLFLOW_TRACKING_URI") or "").strip()
    )
    if not tracking:
        raise ReleaseConfigurationError(
            "RELEASE_MLFLOW_TRACKING_URI or MLFLOW_TRACKING_URI is required "
            "so pods can resolve MODEL_URI (runs:/…)."
        )

    dry_raw = (env.get("RELEASE_K8S_DRY_RUN") or "false").strip().lower()
    dry_run = dry_raw in {"1", "true", "yes", "on"}

    return ReleaseKubeSettings(
        namespace=namespace,
        kubeconfig_path=kubeconfig,
        context=context,
        container_image=image,
        mlflow_tracking_uri=tracking,
        dry_run=dry_run,
    )
