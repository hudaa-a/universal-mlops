"""Unit tests for KubectlDeployer with an injected fake subprocess runner."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from release_agent.errors import ReleaseDeployError
from release_agent.k8s.config import ReleaseKubeSettings
from release_agent.k8s.deployer import KubectlDeployer
from release_agent.k8s.manifests import render_deployment_documents
from contracts.gate import HumanApproval, QualityGateDecision, ReleaseRequest
from datetime import datetime, timezone
from uuid import uuid4


PIPELINE = str(uuid4())
REQUEST = str(uuid4())
RUN_ID = "kubectl-unit-run"
PROCESSED = str(uuid4())
MODEL_URI = f"runs:/{RUN_ID}/model"
TRACKING = "http://host.minikube.internal:5000"


def _settings(**overrides) -> ReleaseKubeSettings:
    values = {
        "namespace": "mlops-release",
        "kubeconfig_path": "C:/fake/kubeconfig",
        "context": "minikube",
        "container_image": "mlops-model-server:local",
        "mlflow_tracking_uri": TRACKING,
        "dry_run": False,
    }
    values.update(overrides)
    return ReleaseKubeSettings(**values)


def _request() -> ReleaseRequest:
    gate = QualityGateDecision(
        pipeline_run_id=PIPELINE,
        qa_decision="PASS",
        release_eligible=True,
        policy_id="unit",
        run_id=RUN_ID,
        model_uri=MODEL_URI,
        processed_dataset_id=PROCESSED,
        reasons=[],
    )
    approval = HumanApproval(
        pipeline_run_id=PIPELINE,
        approved=True,
        approver="dev@example.com",
        approved_at=datetime.now(timezone.utc),
    )
    return ReleaseRequest(
        pipeline_run_id=PIPELINE,
        request_id=REQUEST,
        quality_gate=gate,
        human_approval=approval,
        run_id=RUN_ID,
        model_uri=MODEL_URI,
        processed_dataset_id=PROCESSED,
    )


class FakeRunner:
    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.revision = "0"
        self.fail_apply = False

    def __call__(self, args, **kwargs):
        self.calls.append({"args": list(args), "kwargs": kwargs})
        arg_list = list(args)
        if self.fail_apply and "apply" in arg_list:
            return SimpleNamespace(returncode=1, stdout="", stderr="apply boom")
        if any(str(a).startswith("jsonpath=") for a in arg_list):
            return SimpleNamespace(
                returncode=0, stdout=self.revision, stderr=""
            )
        if "apply" in arg_list:
            previous = self.revision
            self.revision = str(int(previous or "0") + 1)
            return SimpleNamespace(returncode=0, stdout="configured", stderr="")
        if "rollout" in arg_list and "undo" in arg_list:
            to_rev = next(
                (a.split("=", 1)[1] for a in arg_list if str(a).startswith("--to-revision=")),
                None,
            )
            if to_rev is not None:
                self.revision = to_rev
            else:
                self.revision = str(max(int(self.revision) - 1, 0))
            return SimpleNamespace(returncode=0, stdout="undone", stderr="")
        return SimpleNamespace(returncode=0, stdout="", stderr="")


def test_manifests_inject_mlflow_tracking_uri():
    docs = render_deployment_documents(
        _request(),
        namespace="mlops-release",
        container_image="mlops-model-server:local",
        mlflow_tracking_uri=TRACKING,
    )
    env = docs[0]["spec"]["template"]["spec"]["containers"][0]["env"]
    by_name = {item["name"]: item["value"] for item in env}
    assert by_name["MODEL_URI"] == MODEL_URI
    assert by_name["MLFLOW_TRACKING_URI"] == TRACKING
    assert by_name["MLFLOW_RUN_ID"] == RUN_ID
    assert docs[0]["spec"]["template"]["spec"]["containers"][0]["ports"][0][
        "containerPort"
    ] == 8080
    probe = docs[0]["spec"]["template"]["spec"]["containers"][0]["readinessProbe"]
    assert probe["httpGet"]["path"] == "/ready"
    # Default: no hostAliases (CoreDNS / other envs unchanged).
    assert "hostAliases" not in docs[0]["spec"]["template"]["spec"]


def test_manifests_omit_host_aliases_when_ip_none_or_blank():
    for ip in (None, "", "   "):
        docs = render_deployment_documents(
            _request(),
            namespace="mlops-release",
            container_image="mlops-model-server:local",
            mlflow_tracking_uri=TRACKING,
            host_alias_ip=ip,
        )
        assert "hostAliases" not in docs[0]["spec"]["template"]["spec"]


def test_manifests_host_aliases_when_ip_configured():
    docs = render_deployment_documents(
        _request(),
        namespace="mlops-release",
        container_image="mlops-model-server:local",
        mlflow_tracking_uri=TRACKING,
        host_alias_ip="192.0.2.10",
    )
    aliases = docs[0]["spec"]["template"]["spec"]["hostAliases"]
    assert aliases == [
        {"ip": "192.0.2.10", "hostnames": ["host.minikube.internal"]}
    ]
    # Unrelated contract unchanged.
    assert docs[0]["spec"]["template"]["spec"]["containers"][0]["ports"][0][
        "containerPort"
    ] == 8080
    assert docs[1]["kind"] == "Service"


def test_kubectl_apply_uses_stdin_and_kubeconfig():
    runner = FakeRunner()
    runner.revision = "0"
    deployer = KubectlDeployer(_settings(), runner=runner)
    docs = render_deployment_documents(
        _request(),
        namespace="mlops-release",
        container_image="mlops-model-server:local",
        mlflow_tracking_uri=TRACKING,
    )
    outcome = deployer.apply(docs, deployment_name="mlops-model-abc")
    assert outcome.revision == "1"
    apply_calls = [c for c in runner.calls if "apply" in c["args"]]
    assert apply_calls
    args = apply_calls[0]["args"]
    assert args[0] == "kubectl"
    assert "--kubeconfig" in args
    assert "C:/fake/kubeconfig" in args
    assert "--context" in args
    assert "minikube" in args
    assert "-n" in args
    assert "mlops-release" in args
    stdin = apply_calls[0]["kwargs"].get("input")
    assert stdin
    body = json.loads(stdin)
    assert body["kind"] == "List"
    assert len(body["items"]) == 2


def test_kubectl_dry_run_flag():
    runner = FakeRunner()
    deployer = KubectlDeployer(_settings(dry_run=True), runner=runner)
    docs = [{"kind": "Deployment", "metadata": {"name": "x"}}]
    deployer.apply(docs, deployment_name="x")
    apply_calls = [c for c in runner.calls if "apply" in c["args"]]
    assert "--dry-run=server" in apply_calls[0]["args"]


def test_kubectl_rollback_to_revision():
    runner = FakeRunner()
    runner.revision = "3"
    deployer = KubectlDeployer(_settings(), runner=runner)
    outcome = deployer.rollback(
        deployment_name="mlops-model-abc",
        previous_revision="2",
    )
    undo = [c for c in runner.calls if "rollout" in c["args"]]
    assert undo
    assert "undo" in undo[0]["args"]
    assert "deployment/mlops-model-abc" in undo[0]["args"]
    assert "--to-revision=2" in undo[0]["args"]
    assert outcome.details["action"] == "rollback"


def test_kubectl_apply_failure_raises():
    runner = FakeRunner()
    runner.fail_apply = True
    deployer = KubectlDeployer(_settings(), runner=runner)
    with pytest.raises(ReleaseDeployError, match="apply"):
        deployer.apply([{"kind": "Deployment"}], deployment_name="x")
