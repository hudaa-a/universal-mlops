"""Kubernetes deploy / rollback adapters used only by the Release Agent.

There is no existing cluster chart in the repository. This module provides:

- ``Deployer`` protocol
- ``InMemoryDeployer`` for unit tests
- ``KubectlDeployer`` for real clusters via ``kubectl`` + env-based kubeconfig

No credentials are embedded. Cluster access uses ``RELEASE_KUBECONFIG`` /
default kubectl discovery only inside this package.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from typing import Any, Protocol

from release_agent.errors import ReleaseDeployError
from release_agent.k8s.config import ReleaseKubeSettings


@dataclass(frozen=True)
class DeployOutcome:
    deployment_name: str
    namespace: str
    revision: str
    previous_revision: str | None
    dry_run: bool = False
    details: dict[str, str] = field(default_factory=dict)


class Deployer(Protocol):
    def current_revision(self, deployment_name: str) -> str | None:
        """Return the active revision if the deployment exists."""

    def apply(
        self,
        documents: list[dict[str, Any]],
        *,
        deployment_name: str,
    ) -> DeployOutcome:
        """Apply manifests; return new revision metadata."""

    def rollback(
        self,
        *,
        deployment_name: str,
        previous_revision: str | None = None,
    ) -> DeployOutcome:
        """Roll back to the previous (or specified) revision."""

    def wait_for_rollout(self, deployment_name: str) -> None:
        """Block until the deployment rollout succeeds.

        Raise ``ReleaseDeployError`` on timeout, a failed rollout, or a
        subprocess error. A successful ``apply`` does not call this.
        """


class InMemoryDeployer:
    """Test double that records applies/rollbacks without touching a cluster."""

    def __init__(
        self,
        *,
        fail_on_apply: bool = False,
        fail_on_rollout: bool = False,
        rollout_timeout: bool = False,
        fail_on_rollback: bool = False,
        rollout_failures: int | None = None,
    ) -> None:
        self.fail_on_apply = fail_on_apply
        self.rollout_timeout = rollout_timeout
        self.fail_on_rollback = fail_on_rollback
        self.applies: list[list[dict[str, Any]]] = []
        self.rollbacks: list[str] = []
        self.rollout_checks: list[str] = []
        self._revision = 0
        self._names: set[str] = set()
        self.namespace = "mlops-release"
        if rollout_failures is not None:
            self.rollout_failures_left = rollout_failures
        elif fail_on_rollout or rollout_timeout:
            self.rollout_failures_left = 1
        else:
            self.rollout_failures_left = 0

    def current_revision(self, deployment_name: str) -> str | None:
        if deployment_name not in self._names or self._revision <= 0:
            return None
        return str(self._revision)

    def apply(
        self,
        documents: list[dict[str, Any]],
        *,
        deployment_name: str,
    ) -> DeployOutcome:
        previous = self.current_revision(deployment_name)
        if self.fail_on_apply:
            raise ReleaseDeployError(
                f"Simulated deploy failure for {deployment_name}."
            )
        self._revision += 1
        self._names.add(deployment_name)
        self.applies.append(documents)
        return DeployOutcome(
            deployment_name=deployment_name,
            namespace=self.namespace,
            revision=str(self._revision),
            previous_revision=previous,
            dry_run=False,
            details={"mode": "in_memory"},
        )

    def rollback(
        self,
        *,
        deployment_name: str,
        previous_revision: str | None = None,
    ) -> DeployOutcome:
        self.rollbacks.append(deployment_name)
        if self.fail_on_rollback:
            raise ReleaseDeployError(
                f"Simulated rollback failure for {deployment_name}."
            )
        target = previous_revision or str(max(self._revision - 1, 0))
        self._revision = int(target) if target.isdigit() else self._revision
        return DeployOutcome(
            deployment_name=deployment_name,
            namespace=self.namespace,
            revision=str(self._revision),
            previous_revision=None,
            details={"mode": "in_memory_rollback"},
        )

    def wait_for_rollout(self, deployment_name: str) -> None:
        self.rollout_checks.append(deployment_name)
        if self.rollout_failures_left <= 0:
            return
        self.rollout_failures_left -= 1
        if self.rollout_timeout:
            raise ReleaseDeployError(
                f"Rollout timed out for deployment/{deployment_name}."
            )
        raise ReleaseDeployError(
            f"Rollout failed for deployment/{deployment_name}."
        )


class KubectlDeployer:
    """Apply / rollout undo via ``kubectl`` (Release Agent only)."""

    def __init__(
        self,
        settings: ReleaseKubeSettings,
        *,
        runner: Any | None = None,
    ) -> None:
        self.settings = settings
        self._runner = runner or subprocess.run

    def current_revision(self, deployment_name: str) -> str | None:
        return self._read_revision(deployment_name)

    def apply(
        self,
        documents: list[dict[str, Any]],
        *,
        deployment_name: str,
    ) -> DeployOutcome:
        previous = self.current_revision(deployment_name)
        # kubectl rejects a bare JSON array; wrap as a v1 List.
        payload = json.dumps(
            {"apiVersion": "v1", "kind": "List", "items": documents}
        )
        args = self._base_args() + ["apply", "-f", "-"]
        if self.settings.dry_run:
            args.extend(["--dry-run=server"])
        self._run(args, input_text=payload, failure="kubectl apply failed.")
        revision = self.current_revision(deployment_name) or "1"
        return DeployOutcome(
            deployment_name=deployment_name,
            namespace=self.settings.namespace,
            revision=revision,
            previous_revision=previous,
            dry_run=self.settings.dry_run,
            details={"tool": "kubectl"},
        )

    def rollback(
        self,
        *,
        deployment_name: str,
        previous_revision: str | None = None,
    ) -> DeployOutcome:
        args = self._base_args() + [
            "rollout",
            "undo",
            f"deployment/{deployment_name}",
            "-n",
            self.settings.namespace,
        ]
        if previous_revision:
            args.extend([f"--to-revision={previous_revision}"])
        self._run(args, failure="kubectl rollout undo failed.")
        revision = self.current_revision(deployment_name) or (
            previous_revision or "unknown"
        )
        return DeployOutcome(
            deployment_name=deployment_name,
            namespace=self.settings.namespace,
            revision=revision,
            previous_revision=None,
            details={"tool": "kubectl", "action": "rollback"},
        )

    def wait_for_rollout(self, deployment_name: str) -> None:
        name = deployment_name.strip()
        if not name:
            raise ReleaseDeployError(
                "deployment name is required for rollout status."
            )
        timeout = int(self.settings.rollout_timeout_seconds)
        args = self._base_args() + [
            "rollout",
            "status",
            f"deployment/{name}",
            f"--timeout={timeout}s",
        ]
        # Outlive kubectl's own --timeout so a hung client is still bounded.
        self._run(
            args,
            failure="kubectl rollout status failed.",
            timeout=float(timeout) + 15.0,
        )

    def _base_args(self) -> list[str]:
        args = ["kubectl"]
        if self.settings.kubeconfig_path:
            args.extend(["--kubeconfig", self.settings.kubeconfig_path])
        if self.settings.context:
            args.extend(["--context", self.settings.context])
        args.extend(["-n", self.settings.namespace])
        return args

    def _read_revision(self, deployment_name: str) -> str | None:
        args = self._base_args() + [
            "get",
            f"deployment/{deployment_name}",
            "-o",
            "jsonpath={.metadata.annotations.deployment\\.kubernetes\\.io/revision}",
        ]
        try:
            completed = self._run(
                args,
                failure="kubectl get revision failed.",
                check=False,
            )
        except ReleaseDeployError:
            return None
        if getattr(completed, "returncode", 1) != 0:
            return None
        text = (completed.stdout or "").strip()
        return text or None

    def _run(
        self,
        args: list[str],
        *,
        failure: str,
        input_text: str | None = None,
        check: bool = True,
        timeout: float | None = None,
    ) -> subprocess.CompletedProcess[str]:
        env = None
        extra = self.settings.client_env()
        if extra:
            import os

            env = {**os.environ, **extra}
        runner_kwargs: dict[str, Any] = {
            "input": input_text,
            "text": True,
            "capture_output": True,
            "env": env,
            "check": False,
        }
        if timeout is not None:
            runner_kwargs["timeout"] = timeout
        try:
            completed = self._runner(args, **runner_kwargs)
        except FileNotFoundError as exc:
            raise ReleaseDeployError(
                "kubectl is not available on PATH for the Release Agent."
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise ReleaseDeployError(
                f"{failure} Timed out after {timeout}s."
            ) from exc
        except Exception as exc:
            raise ReleaseDeployError(failure) from exc

        if check and getattr(completed, "returncode", 1) != 0:
            stderr = _safe_process_text(getattr(completed, "stderr", "") or "")
            raise ReleaseDeployError(f"{failure} {stderr}".strip())
        return completed


def _safe_process_text(text: str, *, limit: int = 400) -> str:
    """Keep kubectl diagnostics short and free of embedded newlines."""
    cleaned = " ".join(text.split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[:limit] + "…"
