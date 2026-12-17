"""Rollout, rollback, and health-check tests. No cluster is contacted."""

from __future__ import annotations

import inspect
import io
import subprocess
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

import pytest

from contracts.gate import HumanApproval, QualityGateDecision, ReleaseRequest
from release_agent import InMemoryDeployer, ReleaseResult, release_model
from release_agent.errors import ReleaseConfigurationError, ReleaseDeployError
from release_agent.k8s.config import ReleaseKubeSettings, get_kube_settings
from release_agent.k8s.deployer import KubectlDeployer
from release_agent.k8s.health import (
    KubectlPortForward,
    KubectlServiceTransport,
    ProbeConnectionError,
    ProbeResponse,
    ProbeTimeout,
    ServiceHealthChecker,
    port_forward_args,
    service_proxy_path,
)
from release_agent.k8s.manifests import deployment_name, render_deployment_documents

PIPELINE = str(uuid4())
REQUEST = str(uuid4())
RUN_ID = "rollout-unit-run"
PROCESSED = str(uuid4())
MODEL_URI = f"runs:/{RUN_ID}/model"
TRACKING = "http://host.minikube.internal:5000"


def _request(**overrides) -> ReleaseRequest:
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
        approver="reviewer@example.com",
        approved_at=datetime.now(timezone.utc),
    )
    values = {
        "pipeline_run_id": PIPELINE,
        "request_id": REQUEST,
        "quality_gate": gate,
        "human_approval": approval,
        "run_id": RUN_ID,
        "model_uri": MODEL_URI,
        "processed_dataset_id": PROCESSED,
        "deployment_target": "kubernetes",
    }
    values.update(overrides)
    return ReleaseRequest(**values)


def _kube(**overrides) -> ReleaseKubeSettings:
    values = {
        "namespace": "mlops-release-test",
        "kubeconfig_path": "C:/fake/kubeconfig",
        "context": "minikube",
        "container_image": "mlops-model-server:test",
        "mlflow_tracking_uri": TRACKING,
        "dry_run": False,
        "verify_health": True,
        "rollout_timeout_seconds": 45,
        "health_timeout_seconds": 1.0,
        "health_retries": 2,
        "health_retry_interval_seconds": 0.0,
    }
    values.update(overrides)
    return ReleaseKubeSettings(**values)


def _finished_run():
    return SimpleNamespace(
        info=SimpleNamespace(run_id=RUN_ID, status="FINISHED", experiment_id="9"),
        data=SimpleNamespace(params={}, metrics={}, tags={}),
    )


class ScriptedTransport:
    def __init__(self, script: list[object]) -> None:
        self.script = list(script)
        self.calls: list[tuple[str, str]] = []

    def request(self, method, path, *, body, timeout):
        self.calls.append((method, path))
        action = self.script.pop(0)
        if isinstance(action, Exception):
            raise action
        return action


class FakeRunner:
    def __init__(self, result=None, error=None) -> None:
        self.calls: list[dict] = []
        self.result = result or SimpleNamespace(returncode=0, stdout="", stderr="")
        self.error = error

    def __call__(self, args, **kwargs):
        self.calls.append({"args": list(args), "kwargs": kwargs})
        if self.error is not None:
            raise self.error
        return self.result


def _release(deployer, kube, checker=None, **kwargs):
    with patch("release_agent.validation.get_run", return_value=_finished_run()):
        return release_model(
            _request(),
            deployer=deployer,
            kube_settings=kube,
            health_checker=checker,
            promote_champion=False,
            require_persisted_authorization=False,
            **kwargs,
        )


def test_rollout_status_uses_generated_name_and_timeout():
    runner = FakeRunner(SimpleNamespace(returncode=0, stdout="ok", stderr=""))
    deployer = KubectlDeployer(_kube(), runner=runner)
    deployer.wait_for_rollout("mlops-model-abc123")
    args = runner.calls[0]["args"]
    assert args[0] == "kubectl"
    assert "rollout" in args
    assert "status" in args
    assert "deployment/mlops-model-abc123" in args
    assert "--timeout=45s" in args
    assert runner.calls[0]["kwargs"]["timeout"] == 60.0
    assert runner.calls[0]["kwargs"]["capture_output"] is True


def test_rollout_status_failure_includes_stderr():
    runner = FakeRunner(
        SimpleNamespace(returncode=1, stdout="", stderr="replicas unavailable")
    )
    deployer = KubectlDeployer(_kube(), runner=runner)
    with pytest.raises(ReleaseDeployError, match="replicas unavailable"):
        deployer.wait_for_rollout("mlops-model-abc123")


def test_rollout_status_timeout():
    runner = FakeRunner(error=subprocess.TimeoutExpired(cmd=["kubectl"], timeout=60))
    deployer = KubectlDeployer(_kube(), runner=runner)
    with pytest.raises(ReleaseDeployError, match="Timed out"):
        deployer.wait_for_rollout("mlops-model-abc123")


def test_rollout_status_subprocess_exception():
    runner = FakeRunner(error=OSError("broken pipe"))
    deployer = KubectlDeployer(_kube(), runner=runner)
    with pytest.raises(ReleaseDeployError, match="rollout status failed"):
        deployer.wait_for_rollout("mlops-model-abc123")


def test_first_deployment_rollout_failure_does_not_roll_back():
    deployer = InMemoryDeployer(fail_on_rollout=True)
    result = _release(deployer, _kube(verify_health=False))
    assert result.status == "FAILED"
    assert result.error is not None
    assert result.error.code == "DEPLOY_FAILED"
    assert result.rollout_verified is False
    assert result.rollback_attempted is False
    assert result.rolled_back is False
    assert deployer.rollbacks == []
    assert "No previous revision" in (result.error.message or "")
    assert result.container_image == "mlops-model-server:test"


def test_existing_deployment_rollout_failure_rolls_back_once():
    deployer = InMemoryDeployer(fail_on_rollout=True)
    name = deployment_name(_request())
    deployer._revision = 2
    deployer._names.add(name)
    result = _release(deployer, _kube(verify_health=False))
    assert result.status == "FAILED"
    assert result.previous_revision == "2"
    assert result.rollback_attempted is True
    assert result.rolled_back is True
    assert deployer.rollbacks == [name]
    assert deployer.rollout_checks.count(name) == 2
    assert "Rolled back" in (result.error.message or "")


def test_rollback_command_failure_is_recorded_once():
    deployer = InMemoryDeployer(fail_on_rollout=True, fail_on_rollback=True)
    name = deployment_name(_request())
    deployer._revision = 4
    deployer._names.add(name)
    result = _release(deployer, _kube(verify_health=False))
    assert result.rollback_attempted is True
    assert result.rolled_back is False
    assert deployer.rollbacks == [name]
    assert "did not succeed" in (result.error.message or "")


def test_rollback_confirmation_failure_does_not_retry_undo():
    deployer = InMemoryDeployer(rollout_failures=2)
    name = deployment_name(_request())
    deployer._revision = 3
    deployer._names.add(name)
    result = _release(deployer, _kube(verify_health=False))
    assert result.rollback_attempted is True
    assert result.rolled_back is False
    assert deployer.rollbacks == [name]
    assert len(deployer.rollout_checks) == 2


def test_promote_failure_after_rollout_rolls_back_once():
    request = _request(registered_model_name="demo_model", model_version="1")
    deployer = InMemoryDeployer()
    version = SimpleNamespace(version="1", run_id=RUN_ID, source=MODEL_URI)
    with (
        patch("release_agent.validation.get_run", return_value=_finished_run()),
        patch("release_agent.validation.get_model_version", return_value=version),
        patch(
            "release_agent.promote.set_model_alias",
            side_effect=__import__(
                "model_artifacts.errors", fromlist=["ModelArtifactError"]
            ).ModelArtifactError("alias failed"),
        ) as set_alias,
    ):
        result = release_model(
            request,
            deployer=deployer,
            kube_settings=_kube(verify_health=False),
            promote_champion=True,
            require_persisted_authorization=False,
        )
    assert result.status == "FAILED"
    assert result.error is not None
    assert result.error.code == "PROMOTE_FAILED"
    assert result.phase == "PROMOTE"
    assert result.rollout_verified is True
    assert result.promoted_alias is None
    assert result.rollback_attempted is True
    assert result.rolled_back is True
    assert len(deployer.rollbacks) == 1
    set_alias.assert_called_once()


def test_ready_success_records_image_and_does_not_predict():
    transport = ScriptedTransport(
        [ProbeResponse(200, '{"status":"ready","model_uri":"runs:/x/model"}')]
    )
    kube = _kube()
    checker = ServiceHealthChecker(kube, lambda name, ns: transport)
    result = _release(InMemoryDeployer(), kube, checker)
    assert result.status == "SUCCEEDED"
    assert result.rollout_verified is True
    assert result.health_check_passed is True
    assert result.predict_check_passed is None
    assert result.container_image == "mlops-model-server:test"
    assert result.promoted_alias is None
    assert result.rollback_attempted is False
    assert transport.calls == [("GET", "/ready")]


def test_ready_http_error_blocks_promotion():
    transport = ScriptedTransport([ProbeResponse(503, "unavailable")])
    kube = _kube(health_retries=1)
    checker = ServiceHealthChecker(kube, lambda name, ns: transport)
    request = _request(registered_model_name="demo_model", model_version="1")
    with (
        patch("release_agent.validation.get_run", return_value=_finished_run()),
        patch(
            "release_agent.validation.get_model_version",
            return_value=SimpleNamespace(version="1", run_id=RUN_ID, source=MODEL_URI),
        ),
        patch("release_agent.promote.set_model_alias") as set_alias,
    ):
        result = release_model(
            request,
            deployer=InMemoryDeployer(),
            kube_settings=kube,
            health_checker=checker,
            promote_champion=True,
            require_persisted_authorization=False,
        )
    assert result.status == "FAILED"
    assert result.error is not None
    assert result.error.code == "READINESS_FAILED"
    assert result.rollout_verified is True
    assert result.health_check_passed is False
    assert result.promoted_alias is None
    set_alias.assert_not_called()


def test_ready_timeout_and_connection_failure():
    kube = _kube(health_retries=1)
    timed = ServiceHealthChecker(
        kube,
        lambda name, ns: ScriptedTransport([ProbeTimeout("deadline")]),
    )
    with pytest.raises(Exception, match="timed out"):
        timed.check(service_name="svc", namespace="ns", predict_payload=None)
    offline = ServiceHealthChecker(
        kube,
        lambda name, ns: ScriptedTransport(
            [ProbeConnectionError("connection refused")]
        ),
    )
    with pytest.raises(Exception, match="could not connect"):
        offline.check(service_name="svc", namespace="ns", predict_payload=None)


def test_predict_success_invalid_response_and_disabled():
    kube = _kube(health_retries=1)
    ok = ScriptedTransport(
        [
            ProbeResponse(200, '{"status":"ready"}'),
            ProbeResponse(200, '{"predictions":[1],"model_uri":"runs:/x/model"}'),
        ]
    )
    report = ServiceHealthChecker(kube, lambda name, ns: ok).check(
        service_name="svc",
        namespace="ns",
        predict_payload={"records": [{"a": 1}]},
    )
    assert report.predict_checked is True
    assert report.predict_ok is True

    invalid = ScriptedTransport(
        [
            ProbeResponse(200, '{"status":"ready"}'),
            ProbeResponse(200, '{"error":"nope"}'),
        ]
    )
    with pytest.raises(Exception, match="predictions"):
        ServiceHealthChecker(kube, lambda name, ns: invalid).check(
            service_name="svc",
            namespace="ns",
            predict_payload={"instances": [[1]]},
        )

    ready_only = ScriptedTransport([ProbeResponse(200, '{"status":"ready"}')])
    skipped = ServiceHealthChecker(kube, lambda name, ns: ready_only).check(
        service_name="svc",
        namespace="ns",
        predict_payload=None,
    )
    assert skipped.predict_checked is False
    assert ready_only.calls == [("GET", "/ready")]


def test_predict_post_uses_the_port_forward_base_url():
    class Session:
        def __enter__(self):
            return "http://forwarder.test"

        def __exit__(self, *args):
            return False

    seen: dict[str, str] = {}

    def http(url, method, body, timeout):
        seen["url"] = url
        seen["method"] = method
        return ProbeResponse(200, '{"predictions":[0]}')

    transport = KubectlServiceTransport(
        _kube(),
        service_name="mlops-model-abc",
        namespace="mlops-release-test",
        runner=FakeRunner(),
        session_factory=lambda *args, **kwargs: Session(),
        http_request=http,
    )
    response = transport.request("POST", "/predict", body=b"{}", timeout=1)
    assert response.status_code == 200
    assert seen["method"] == "POST"
    assert seen["url"] == "http://forwarder.test/predict"


def test_kubectl_ready_uses_service_proxy_not_localhost():
    name = "mlops-model-abc123"
    runner = FakeRunner(
        SimpleNamespace(returncode=0, stdout='{"status":"ready"}', stderr="")
    )
    transport = KubectlServiceTransport(
        _kube(),
        service_name=name,
        namespace="mlops-release-test",
        runner=runner,
    )
    response = transport.request("GET", "/ready", body=None, timeout=2)
    assert response.status_code == 200
    args = runner.calls[0]["args"]
    assert service_proxy_path("mlops-release-test", name, "/ready") in args
    assert "127.0.0.1" not in " ".join(args)
    assert "port-forward" not in args


def test_port_forward_targets_the_service_and_stops():
    class FakeProc:
        def __init__(self) -> None:
            self.returncode = None
            self.terminated = False
            self.stderr = io.StringIO("")

        def poll(self):
            return self.returncode

        def terminate(self):
            self.terminated = True
            self.returncode = 0

        def wait(self, timeout=None):
            return 0

        def kill(self):
            self.returncode = -9

    proc = FakeProc()
    seen: list[list[str]] = []

    def popen(args, **kwargs):
        seen.append(list(args))
        return proc

    session = KubectlPortForward(
        _kube(),
        service_name="mlops-model-abc",
        namespace="mlops-release-test",
        timeout=1,
        popen=popen,
        connector=lambda address, timeout: None,
        local_port=4321,
    )
    with session as base:
        assert base == "http://127.0.0.1:4321"
    assert proc.terminated is True
    assert "port-forward" in seen[0]
    assert "svc/mlops-model-abc" in seen[0]
    assert "4321:80" in seen[0]
    assert port_forward_args(
        _kube(), "mlops-model-abc", "mlops-release-test", 4321
    ) == seen[0]


def test_port_forward_exited_process_is_a_connection_failure():
    class DeadProc:
        def __init__(self) -> None:
            self.stderr = io.StringIO("Unable to connect to the server")

        def poll(self):
            return 1

        def terminate(self):
            return None

        def wait(self, timeout=None):
            return 1

        def kill(self):
            return None

    session = KubectlPortForward(
        _kube(),
        service_name="mlops-model-abc",
        namespace="mlops-release-test",
        timeout=1,
        popen=lambda args, **kwargs: DeadProc(),
        local_port=4321,
    )
    with pytest.raises(ProbeConnectionError, match="Unable to connect"):
        with session:
            pass


def test_manifest_image_reference_has_no_pull_secret():
    docs = render_deployment_documents(
        _request(),
        namespace="mlops-release",
        container_image="ghcr.io/example/universal-mlops/mlops-model-server:abc",
        mlflow_tracking_uri=TRACKING,
    )
    container = docs[0]["spec"]["template"]["spec"]["containers"][0]
    assert container["image"] == "ghcr.io/example/universal-mlops/mlops-model-server:abc"
    assert "imagePullSecrets" not in docs[0]["spec"]["template"]["spec"]
    assert docs[1]["spec"].get("type", "ClusterIP") == "ClusterIP"


def test_default_image_and_predict_payload_configuration(monkeypatch):
    monkeypatch.delenv("RELEASE_K8S_CONTAINER_IMAGE", raising=False)
    monkeypatch.delenv("RELEASE_K8S_PREDICT_PAYLOAD", raising=False)
    monkeypatch.setenv("RELEASE_MLFLOW_TRACKING_URI", TRACKING)
    settings = get_kube_settings()
    assert settings.container_image == "mlops-model-server:local"
    assert settings.predict_payload is None
    monkeypatch.setenv(
        "RELEASE_K8S_PREDICT_PAYLOAD",
        '{"records":[{"a":1}],"instances":[[1]]}',
    )
    with pytest.raises(ReleaseConfigurationError, match="exactly one"):
        get_kube_settings()


def test_require_persisted_authorization_remains_the_default():
    default = inspect.signature(release_model).parameters[
        "require_persisted_authorization"
    ].default
    assert default is True


def test_succeeded_result_rejects_a_failed_health_flag():
    with pytest.raises(ValueError, match="health"):
        ReleaseResult(
            status="SUCCEEDED",
            pipeline_run_id=PIPELINE,
            request_id=REQUEST,
            phase="COMPLETED",
            run_id=RUN_ID,
            model_uri=MODEL_URI,
            processed_dataset_id=PROCESSED,
            deployment_name="mlops-model-x",
            artifact_path="C:/tmp/art",
            health_check_passed=False,
        )
