"""Integration tests for Release Agent candidate verification (live MLflow).

Kubernetes is exercised via ``InMemoryDeployer`` — the repository has no
checked-in cluster. Real kubectl paths are covered by unit tests with a
fake runner.

Requires Compose MLflow (and optional Postgres/MinIO already used by tracking).
"""

from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4

import pytest

from contracts.gate import HumanApproval, QualityGateDecision, ReleaseRequest
from release_agent import InMemoryDeployer, release_model
from release_agent.k8s.config import ReleaseKubeSettings
from tracking import end_run, ensure_experiment, log_param, start_run

pytestmark = [pytest.mark.integration]


def _fail_if_unavailable(exc: BaseException) -> None:
    pytest.fail(
        "MLflow Tracking est indisponible. docker compose up -d et "
        "vérifier MLFLOW_TRACKING_URI. Aucun volume n'a été supprimé. "
        f"Message : {exc}"
    )


def test_release_with_live_mlflow_run_and_in_memory_deploy(
    mlflow_integration_settings,
    tmp_path,
):
    pipeline = str(uuid4())
    request_id = str(uuid4())
    processed = str(uuid4())

    try:
        experiment_id = ensure_experiment(
            f"release-it-{uuid4().hex[:8]}",
            settings=mlflow_integration_settings,
        )
        run = start_run(
            experiment_id=experiment_id,
            run_name="release-candidate",
            settings=mlflow_integration_settings,
        )
        run_id = run.info.run_id
        log_param(
            run_id,
            "processed_dataset_id",
            processed,
            settings=mlflow_integration_settings,
        )
        end_run(run_id, status="FINISHED", settings=mlflow_integration_settings)
    except Exception as exc:
        _fail_if_unavailable(exc)

    model_uri = f"runs:/{run_id}/model"
    gate = QualityGateDecision(
        pipeline_run_id=pipeline,
        qa_decision="PASS",
        release_eligible=True,
        policy_id="integration-v1",
        run_id=run_id,
        model_uri=model_uri,
        processed_dataset_id=processed,
        reasons=[],
    )
    approval = HumanApproval(
        pipeline_run_id=pipeline,
        approved=True,
        approver="integration@example.com",
        approved_at=datetime.now(timezone.utc),
    )
    request = ReleaseRequest(
        pipeline_run_id=pipeline,
        request_id=request_id,
        quality_gate=gate,
        human_approval=approval,
        run_id=run_id,
        model_uri=model_uri,
        processed_dataset_id=processed,
    )

    result = release_model(
        request,
        mlflow_settings=mlflow_integration_settings,
        kube_settings=ReleaseKubeSettings(
            namespace="mlops-release-it",
            kubeconfig_path=None,
            context=None,
            container_image="mlops-model-server:it",
            mlflow_tracking_uri="http://host.minikube.internal:5000",
            dry_run=True,
        ),
        deployer=InMemoryDeployer(),
        artifact_dir=str(tmp_path / "release-art"),
        verify_registry=False,
        promote_champion=False,
        # Persistence auth is covered by unit + dedicated gate/approval ITs.
        require_persisted_authorization=False,
    )

    assert result.status == "SUCCEEDED", (
        result.error.model_dump() if result.error else result
    )
    assert result.run_id == run_id
    assert result.metadata.get("mlflow_run_status") == "FINISHED"
    assert (tmp_path / "release-art" / "manifests.json").is_file()
