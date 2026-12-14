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


class InMemoryDeployer:
    """Test double that records applies/rollbacks without touching a cluster."""

    def __init__(self, *, fail_on_apply: bool = False) -> None:
        self.fail_on_apply = fail_on_apply
        self.applies: list[list[dict[str, Any]]] = []
        self.rollbacks: list[str] = []
        self._revision = 0
        self._names: set[str] = set()
        self.namespace = "mlops-release"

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
        target = previous_revision or str(max(self._revision - 1, 0))
        self._revision = int(target) if target.isdigit() else self._revision
        return DeployOutcome(
            deployment_name=deployment_name,
            namespace=self.namespace,
            revision=str(self._revision),
            previous_revision=None,
            details={"mode": "in_memory_rollback"},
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
    ) -> subprocess.CompletedProcess[str]:
        env = None
        extra = self.settings.client_env()
        if extra:
            import os

            env = {**os.environ, **extra}
        try:
            completed = self._runner(
                args,
                input=input_text,
                text=True,
                capture_output=True,
                env=env,
                check=False,
            )
        except FileNotFoundError as exc:
            raise ReleaseDeployError(
                "kubectl is not available on PATH for the Release Agent."
            ) from exc
        except Exception as exc:
            raise ReleaseDeployError(failure) from exc

        if check and getattr(completed, "returncode", 1) != 0:
            stderr = getattr(completed, "stderr", "") or ""
            raise ReleaseDeployError(f"{failure} {stderr}".strip())
        return completed
