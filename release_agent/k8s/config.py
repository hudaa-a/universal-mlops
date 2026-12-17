"""Kubernetes settings for the Release Agent only.

Credentials and cluster endpoints come from the process environment
(or an injected ``ReleaseKubeSettings``). Nothing is hardcoded for
production. Other agents must not import or reuse these settings.
"""

from __future__ import annotations

import ipaddress
import json
import os
from dataclasses import dataclass
from typing import Any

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
    rollout_timeout_seconds: int = 120
    health_timeout_seconds: float = 5.0
    health_retries: int = 3
    health_retry_interval_seconds: float = 1.0
    verify_health: bool = True
    predict_payload: dict[str, Any] | None = None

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
    - ``RELEASE_K8S_ROLLOUT_TIMEOUT_SECONDS`` (default: ``120``, max ``600``)
    - ``RELEASE_K8S_VERIFY_HEALTH`` (default: true; ``/ready`` after rollout)
    - ``RELEASE_K8S_HEALTH_TIMEOUT_SECONDS`` (default: ``5``)
    - ``RELEASE_K8S_HEALTH_RETRIES`` (default: ``3``)
    - ``RELEASE_K8S_HEALTH_RETRY_INTERVAL_SECONDS`` (default: ``1``; ``0`` disables sleep)
    - ``RELEASE_K8S_PREDICT_PAYLOAD`` (optional JSON object with exactly one of
      ``records`` or ``instances``; unset → no ``/predict`` check)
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
    rollout_timeout = _bounded_int(
        env.get("RELEASE_K8S_ROLLOUT_TIMEOUT_SECONDS"),
        name="RELEASE_K8S_ROLLOUT_TIMEOUT_SECONDS",
        default=120,
        upper=600,
    )
    health_timeout = _bounded_float(
        env.get("RELEASE_K8S_HEALTH_TIMEOUT_SECONDS"),
        name="RELEASE_K8S_HEALTH_TIMEOUT_SECONDS",
        default=5.0,
        upper=120.0,
    )
    health_retries = _bounded_int(
        env.get("RELEASE_K8S_HEALTH_RETRIES"),
        name="RELEASE_K8S_HEALTH_RETRIES",
        default=3,
        upper=10,
    )
    health_interval = _bounded_float(
        env.get("RELEASE_K8S_HEALTH_RETRY_INTERVAL_SECONDS"),
        name="RELEASE_K8S_HEALTH_RETRY_INTERVAL_SECONDS",
        default=1.0,
        upper=30.0,
        allow_zero=True,
    )
    verify_health = _optional_bool(
        env.get("RELEASE_K8S_VERIFY_HEALTH"),
        default=True,
    )
    predict_payload = _optional_predict_payload(
        env.get("RELEASE_K8S_PREDICT_PAYLOAD")
    )

    return ReleaseKubeSettings(
        namespace=namespace,
        kubeconfig_path=kubeconfig,
        context=context,
        container_image=image,
        mlflow_tracking_uri=tracking,
        dry_run=dry_run,
        host_alias_ip=host_alias_ip,
        rollout_timeout_seconds=rollout_timeout,
        health_timeout_seconds=health_timeout,
        health_retries=health_retries,
        health_retry_interval_seconds=health_interval,
        verify_health=verify_health,
        predict_payload=predict_payload,
    )


def _bounded_int(
    raw: str | None,
    *,
    name: str,
    default: int,
    upper: int,
) -> int:
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise ReleaseConfigurationError(f"{name} must be an integer.") from exc
    if value < 1 or value > upper:
        raise ReleaseConfigurationError(f"{name} must be between 1 and {upper}.")
    return value


def _bounded_float(
    raw: str | None,
    *,
    name: str,
    default: float,
    upper: float,
    allow_zero: bool = False,
) -> float:
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw.strip())
    except ValueError as exc:
        raise ReleaseConfigurationError(f"{name} must be a number.") from exc
    lower = 0.0 if allow_zero else 0.1
    if value < lower or value > upper:
        raise ReleaseConfigurationError(
            f"{name} must be between {lower:g} and {upper:g}."
        )
    return value


def _optional_bool(raw: str | None, *, default: bool) -> bool:
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _optional_predict_payload(raw: str | None) -> dict[str, Any] | None:
    """Parse an explicit /predict body. Unset means the check stays off."""
    if raw is None or not raw.strip():
        return None
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ReleaseConfigurationError(
            "RELEASE_K8S_PREDICT_PAYLOAD must be a JSON object."
        ) from exc
    if not isinstance(payload, dict):
        raise ReleaseConfigurationError(
            "RELEASE_K8S_PREDICT_PAYLOAD must be a JSON object."
        )
    records = payload.get("records")
    instances = payload.get("instances")
    if (records is None) == (instances is None):
        raise ReleaseConfigurationError(
            "RELEASE_K8S_PREDICT_PAYLOAD must set exactly one of "
            "records or instances."
        )
    if records is not None and not isinstance(records, list):
        raise ReleaseConfigurationError(
            "RELEASE_K8S_PREDICT_PAYLOAD records must be a list."
        )
    if instances is not None and not isinstance(instances, list):
        raise ReleaseConfigurationError(
            "RELEASE_K8S_PREDICT_PAYLOAD instances must be a list."
        )
    return payload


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
