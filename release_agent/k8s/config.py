"""Kubernetes settings for the Release Agent only.

Credentials and cluster endpoints come from the process environment
(or an injected ``ReleaseKubeSettings``). Nothing is hardcoded for
production. Other agents must not import or reuse these settings.
"""

from __future__ import annotations

import ipaddress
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
    # Optional pod hostAliases IP for host.minikube.internal (local fallback).
    host_alias_ip: str | None = None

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
    - ``RELEASE_K8S_HOST_ALIAS_IP`` (optional IPv4 for ``hostAliases``;
      unset/empty → no aliases; never defaulted to a Docker Desktop gateway)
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
    host_alias_ip = _optional_ipv4(
        env.get("RELEASE_K8S_HOST_ALIAS_IP"),
        name="RELEASE_K8S_HOST_ALIAS_IP",
    )

    return ReleaseKubeSettings(
        namespace=namespace,
        kubeconfig_path=kubeconfig,
        context=context,
        container_image=image,
        mlflow_tracking_uri=tracking,
        dry_run=dry_run,
        host_alias_ip=host_alias_ip,
    )


def _optional_ipv4(raw: str | None, *, name: str) -> str | None:
    """Return a normalized IPv4 string, or ``None`` when unset/blank."""
    if raw is None:
        return None
    cleaned = raw.strip()
    if not cleaned:
        return None
    try:
        return str(ipaddress.IPv4Address(cleaned))
    except (ipaddress.AddressValueError, ValueError) as exc:
        raise ReleaseConfigurationError(
            f"{name} must be a valid IPv4 address when set "
            f"(got {cleaned!r}). Prefer CoreDNS for host.minikube.internal "
            "when available; leave this unset in other environments."
        ) from exc
