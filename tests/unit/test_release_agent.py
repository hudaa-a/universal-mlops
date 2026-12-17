"""Unit tests for the Release Agent (mocked MLflow / Kubernetes)."""

from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest

from contracts.gate import HumanApproval, QualityGateDecision, ReleaseRequest
from release_agent import InMemoryDeployer, ReleaseResult, release_model
from release_agent.k8s.config import ReleaseKubeSettings, get_kube_settings
from release_agent.k8s.manifests import deployment_name

PIPELINE = str(uuid4())
REQUEST = str(uuid4())
RUN_ID = "release-run-001"
PROCESSED = str(uuid4())
MODEL_URI = f"runs:/{RUN_ID}/model"


def _gate(**overrides) -> QualityGateDecision:
    values = {
        "pipeline_run_id": PIPELINE,
        "qa_decision": "PASS",
        "release_eligible": True,
        "policy_id": "default-v1",
        "run_id": RUN_ID,
        "model_uri": MODEL_URI,
        "processed_dataset_id": PROCESSED,
        "reasons": [],
        "decided_at": datetime.now(timezone.utc),
    }
    values.update(overrides)
    return QualityGateDecision(**values)


def _approval(**overrides) -> HumanApproval:
    values = {
        "pipeline_run_id": PIPELINE,
        "approved": True,
        "approver": "reviewer@example.com",
        "approved_at": datetime.now(timezone.utc),
        "comment": "ship it",
    }
    values.update(overrides)
    return HumanApproval(**values)


def _request(**overrides) -> ReleaseRequest:
    values = {
        "pipeline_run_id": PIPELINE,
        "request_id": REQUEST,
        "quality_gate": _gate(),
        "human_approval": _approval(),
        "run_id": RUN_ID,
        "model_uri": MODEL_URI,
        "processed_dataset_id": PROCESSED,
        "deployment_target": "kubernetes",
    }
    values.update(overrides)
    return ReleaseRequest(**values)


def _kube() -> ReleaseKubeSettings:
    return ReleaseKubeSettings(
        namespace="mlops-release-test",
        kubeconfig_path=None,
        context=None,
        container_image="mlops-model-server:test",
        mlflow_tracking_uri="http://host.minikube.internal:5000",
        dry_run=True,
    )


# Deploy-path unit tests skip Postgres persistence; that path is covered by
# test_release_agent_authorization.py. Client payload checks still run.
_NO_PERSIST = {"require_persisted_authorization": False}


def _finished_run():
    return SimpleNamespace(
        info=SimpleNamespace(
            run_id=RUN_ID,
            status="FINISHED",
            experiment_id="9",
        ),
        data=SimpleNamespace(params={}, metrics={}, tags={}),
    )


@pytest.fixture
def mock_run():
    with patch(
        "release_agent.validation.get_run",
        return_value=_finished_run(),
    ) as mocked:
        yield mocked


def test_release_refused_without_approval(mock_run):
    payload = {
        "pipeline_run_id": PIPELINE,
        "request_id": REQUEST,
        "quality_gate": _gate().model_dump(mode="json"),
        "human_approval": {
            "pipeline_run_id": PIPELINE,
            "approved": False,
            "approver": "reviewer@example.com",
        },
        "run_id": RUN_ID,
        "model_uri": MODEL_URI,
        "processed_dataset_id": PROCESSED,
    }
    result = release_model(payload, deployer=InMemoryDeployer(), kube_settings=_kube())
    assert result.status == "FAILED"
    assert result.error is not None
    assert result.error.code == "APPROVAL_REFUSED"
    assert result.phase == "VALIDATION"
    mock_run.assert_not_called()


def test_release_refused_after_rejection(mock_run):
    # Rejected approval cannot build ReleaseRequest; mapping path returns FAILED.
    payload = _request().model_dump(mode="json")
    payload["human_approval"] = {
        "pipeline_run_id": PIPELINE,
        "approved": False,
        "approver": "reviewer@example.com",
        "comment": "rejected",
    }
    result = release_model(
        payload,
        deployer=InMemoryDeployer(),
        kube_settings=_kube(),
    )
    assert result.status == "FAILED"
    assert result.error.code == "APPROVAL_REFUSED"


def test_release_refused_when_gate_not_eligible(mock_run):
    payload = _request().model_dump(mode="json")
    payload["quality_gate"]["release_eligible"] = False
    payload["quality_gate"]["reasons"] = ["policy hold"]
    result = release_model(
        payload,
        deployer=InMemoryDeployer(),
        kube_settings=_kube(),
    )
    assert result.status == "FAILED"
    assert result.error.code == "GATE_REFUSED"


def test_release_allowed_after_approval(mock_run, tmp_path):
    deployer = InMemoryDeployer()
    result = release_model(
        _request(),
        deployer=deployer,
        kube_settings=_kube(),
        artifact_dir=str(tmp_path / "art"),
        promote_champion=False,
        **_NO_PERSIST,
    )
    assert result.status == "SUCCEEDED"
    assert result.phase == "COMPLETED"
    assert result.deployment_name == deployment_name(_request())
    assert result.artifact_path
    assert (tmp_path / "art" / "manifests.json").is_file()
    assert len(deployer.applies) == 1
    assert result.promoted_alias is None


def test_invalid_model_metadata(tmp_path):
    with patch(
        "release_agent.validation.get_run",
        side_effect=__import__(
            "tracking.errors", fromlist=["RunNotFoundError"]
        ).RunNotFoundError("missing run"),
    ):
        result = release_model(
            _request(),
            deployer=InMemoryDeployer(),
            kube_settings=_kube(),
            artifact_dir=str(tmp_path),
            **_NO_PERSIST,
        )
    assert result.status == "FAILED"
    assert result.error.code == "INVALID_METADATA"


def test_invalid_registry_metadata(mock_run, tmp_path):
    request = _request(
        registered_model_name="demo_model",
        model_version="1",
    )
    with patch(
        "release_agent.validation.get_model_version",
        side_effect=__import__(
            "model_artifacts.errors", fromlist=["ModelVersionNotFoundError"]
        ).ModelVersionNotFoundError("no version"),
    ):
        result = release_model(
            request,
            deployer=InMemoryDeployer(),
            kube_settings=_kube(),
            artifact_dir=str(tmp_path),
            **_NO_PERSIST,
        )
    assert result.status == "FAILED"
    assert result.error.code == "INVALID_METADATA"


def test_deployment_success_promotes_champion(mock_run, tmp_path):
    request = _request(
        registered_model_name="demo_model",
        model_version="3",
    )
    version = SimpleNamespace(version="3", run_id=RUN_ID, source=MODEL_URI)
    with (
        patch(
            "release_agent.validation.get_model_version",
            return_value=version,
        ),
        patch(
            "release_agent.promote.set_model_alias"
        ) as set_alias,
    ):
        result = release_model(
            request,
            deployer=InMemoryDeployer(),
            kube_settings=_kube(),
            artifact_dir=str(tmp_path),
            promote_champion=True,
            **_NO_PERSIST,
        )
    assert result.status == "SUCCEEDED"
    assert result.promoted_alias == "champion"
    set_alias.assert_called_once()
    assert set_alias.call_args.args[1] == "champion"


def test_deployment_failure(mock_run, tmp_path):
    result = release_model(
        _request(),
        deployer=InMemoryDeployer(fail_on_apply=True),
        kube_settings=_kube(),
        artifact_dir=str(tmp_path),
        promote_champion=False,
        **_NO_PERSIST,
    )
    assert result.status == "FAILED"
    assert result.error.code == "DEPLOY_FAILED"
    assert result.rolled_back is False


def test_rollback_behavior_on_failed_redeploy(mock_run, tmp_path):
    request = _request()
    deployer = InMemoryDeployer()
    # Seed a prior revision for the same deployment name.
    name = deployment_name(request)
    deployer._revision = 2
    deployer._names.add(name)
    deployer.fail_on_apply = True

    result = release_model(
        request,
        deployer=deployer,
        kube_settings=_kube(),
        artifact_dir=str(tmp_path),
        promote_champion=False,
        **_NO_PERSIST,
    )
    assert result.status == "FAILED"
    assert result.error.code == "DEPLOY_FAILED"
    assert result.rolled_back is True
    assert name in deployer.rollbacks
    assert result.previous_revision == "2"


def test_promote_failure_triggers_rollback(mock_run, tmp_path):
    request = _request(
        registered_model_name="demo_model",
        model_version="1",
    )
    version = SimpleNamespace(version="1", run_id=RUN_ID, source=MODEL_URI)
    deployer = InMemoryDeployer()
    with (
        patch(
            "release_agent.validation.get_model_version",
            return_value=version,
        ),
        patch(
            "release_agent.promote.set_model_alias",
            side_effect=__import__(
                "model_artifacts.errors", fromlist=["ModelArtifactError"]
            ).ModelArtifactError("alias failed"),
        ),
    ):
        result = release_model(
            request,
            deployer=deployer,
            kube_settings=_kube(),
            artifact_dir=str(tmp_path),
            promote_champion=True,
            **_NO_PERSIST,
        )
    assert result.status == "FAILED"
    assert result.error.code == "PROMOTE_FAILED"
    assert result.rolled_back is True
    assert deployer.rollbacks


def test_get_kube_settings_from_env(monkeypatch):
    monkeypatch.setenv("RELEASE_K8S_NAMESPACE", "ns-a")
    monkeypatch.setenv("RELEASE_K8S_DRY_RUN", "true")
    monkeypatch.setenv("RELEASE_K8S_CONTAINER_IMAGE", "img:1")
    monkeypatch.setenv(
        "RELEASE_MLFLOW_TRACKING_URI",
        "http://host.minikube.internal:5000",
    )
    monkeypatch.delenv("RELEASE_K8S_HOST_ALIAS_IP", raising=False)
    monkeypatch.delenv("RELEASE_K8S_ROLLOUT_TIMEOUT_SECONDS", raising=False)
    monkeypatch.delenv("RELEASE_K8S_VERIFY_HEALTH", raising=False)
    monkeypatch.delenv("RELEASE_K8S_PREDICT_PAYLOAD", raising=False)
    settings = get_kube_settings()
    assert settings.namespace == "ns-a"
    assert settings.dry_run is True
    assert settings.container_image == "img:1"
    assert settings.mlflow_tracking_uri == "http://host.minikube.internal:5000"
    assert settings.host_alias_ip is None
    assert settings.rollout_timeout_seconds == 120
    assert settings.verify_health is True
    assert settings.predict_payload is None


def test_get_kube_settings_host_alias_empty_is_none(monkeypatch):
    monkeypatch.setenv("RELEASE_K8S_CONTAINER_IMAGE", "img:1")
    monkeypatch.setenv(
        "RELEASE_MLFLOW_TRACKING_URI",
        "http://host.minikube.internal:5000",
    )
    monkeypatch.setenv("RELEASE_K8S_HOST_ALIAS_IP", "  ")
    settings = get_kube_settings()
    assert settings.host_alias_ip is None


def test_get_kube_settings_host_alias_valid_ipv4(monkeypatch):
    monkeypatch.setenv("RELEASE_K8S_CONTAINER_IMAGE", "img:1")
    monkeypatch.setenv(
        "RELEASE_MLFLOW_TRACKING_URI",
        "http://host.minikube.internal:5000",
    )
    monkeypatch.setenv("RELEASE_K8S_HOST_ALIAS_IP", "192.0.2.10")
    settings = get_kube_settings()
    assert settings.host_alias_ip == "192.0.2.10"


def test_get_kube_settings_host_alias_invalid_rejected(monkeypatch):
    from release_agent.errors import ReleaseConfigurationError

    monkeypatch.setenv("RELEASE_K8S_CONTAINER_IMAGE", "img:1")
    monkeypatch.setenv(
        "RELEASE_MLFLOW_TRACKING_URI",
        "http://host.minikube.internal:5000",
    )
    monkeypatch.setenv("RELEASE_K8S_HOST_ALIAS_IP", "not-an-ip")
    with pytest.raises(ReleaseConfigurationError, match="IPv4"):
        get_kube_settings()


def test_release_result_contract_local():
    result = ReleaseResult(
        status="FAILED",
        pipeline_run_id=PIPELINE,
        request_id=REQUEST,
        phase="VALIDATION",
        error={
            "code": "APPROVAL_REFUSED",
            "message": "no",
            "retryable": False,
            "details": {},
        },
    )
    assert result.status == "FAILED"
