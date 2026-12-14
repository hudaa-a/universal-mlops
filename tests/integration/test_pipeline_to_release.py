"""Backend integration: Data→Training→QA→Gate→Approval→Release(InMemory).

Requires Compose (Postgres, MinIO, MLflow) and SQL migrations::

  sql/001_datasets.sql
  sql/002_data_agent.sql
  sql/003_quality_gate_approval.sql

Uses ``InMemoryDeployer`` — this does **not** prove live Kubernetes apply.
"""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import pandas as pd
import pytest

from contracts.data import CleaningConfig, DataAgentRequest, QualityGates
from contracts.qa import MetricBound, QAPolicy
from db.connection import DatabaseConnectionError, connect
from human_approval import (
    create_approval_request,
    is_release_ready,
    submit_approval_decision,
)
from human_approval.errors import HumanApprovalNotEligibleError
from orchestration import (
    PipelineRunConfig,
    QualityGateSpec,
    TrainingSpec,
    run_pipeline,
)
from release_agent import InMemoryDeployer, release_model
from release_agent.k8s.config import ReleaseKubeSettings
from tests.conftest import TEST_BUCKET

pytestmark = pytest.mark.integration


def _fail_if_unavailable(exc: BaseException) -> None:
    pytest.fail(
        "Infrastructure indisponible (Postgres/MinIO/MLflow) ou schéma absent. "
        "docker compose up -d; appliquer sql/001, 002 et 003. "
        "Aucun volume n'a été supprimé. "
        f"Message : {exc}"
    )


def _write_clf_csv(path: Path, n: int = 60) -> None:
    rows = []
    for i in range(n):
        age = 20 + (i % 40)
        income = 30 + (i % 50)
        churn = 1 if age + income > 70 else 0
        rows.append({"age": age, "income": income, "churn": churn})
    pd.DataFrame(rows).to_csv(path, index=False)


@pytest.fixture
def ensure_gate_schema(ensure_dataset_schema, integration_settings):
    try:
        with connect(integration_settings) as conn:
            row = conn.execute(
                """
                SELECT COUNT(*) FROM information_schema.tables
                WHERE table_schema = 'public'
                  AND table_name IN (
                    'quality_gate_decisions',
                    'human_approval_requests',
                    'human_approvals',
                    'data_agent_requests'
                  )
                """
            ).fetchone()
    except DatabaseConnectionError as exc:
        _fail_if_unavailable(exc)
    if row is None or int(row[0]) < 4:
        pytest.fail(
            "Schémas Data Agent / Quality Gate absents. Appliquer "
            "sql/002_data_agent.sql et sql/003_quality_gate_approval.sql."
        )


def test_full_backend_pipeline_blocks_then_releases_with_persisted_approval(
    tmp_path: Path,
    ensure_gate_schema,
    cleanup_dataset,
    integration_settings,
    minio_integration_settings,
    mlflow_integration_settings,
):
    from datasets.service import register_dataset

    source_path = tmp_path / "e2e-source.csv"
    _write_clf_csv(source_path)
    try:
        source = register_dataset(
            source_path,
            name=f"e2e-src-{uuid4().hex[:8]}",
            bucket=TEST_BUCKET,
            postgres_settings=integration_settings,
            minio_settings=minio_integration_settings,
        )
    except Exception as exc:  # noqa: BLE001
        _fail_if_unavailable(exc)
        raise
    cleanup_dataset(source)

    pipeline = str(uuid4())
    with connect(integration_settings) as conn:
        conn.execute(
            "DELETE FROM quality_gate_decisions WHERE pipeline_run_id = %s",
            (pipeline,),
        )

    config = PipelineRunConfig(
        pipeline_run_id=pipeline,
        data=DataAgentRequest(
            pipeline_run_id=pipeline,
            request_id=str(uuid4()),
            source_dataset_id=str(source.id),
            cleaning=CleaningConfig(
                drop_duplicates=True,
                null_strategy="drop_rows",
            ),
            quality_gates=QualityGates(
                max_null_fraction=0.5,
                max_duplicate_fraction=0.5,
            ),
        ),
        training=TrainingSpec(
            task_type="classification",
            target_column="churn",
            feature_columns=["age", "income"],
            model_type=None,
            random_seed=42,
            hyperparams={"n_estimators": 20},
            experiment_name=f"e2e-orch-{uuid4().hex[:8]}",
            register_candidate=False,
        ),
        qa_policy=QAPolicy(
            metric_bounds=[
                MetricBound(metric_name="accuracy", minimum=0.5),
                MetricBound(metric_name="f1", minimum=0.3),
            ]
        ),
        quality_gate=QualityGateSpec(
            policy_id="default-v1",
            release_eligible=True,
        ),
    )

    try:
        result = run_pipeline(
            config,
            postgres_settings=integration_settings,
            minio_settings=minio_integration_settings,
            mlflow_settings=mlflow_integration_settings,
            persist_quality_gate=True,
            verify_mlflow_run=True,
            verify_dataset=True,
        )
    except Exception as exc:  # noqa: BLE001
        _fail_if_unavailable(exc)
        raise

    assert result.status == "SUCCEEDED", (
        f"pipeline status={result.status} stopped_at={result.stopped_at} "
        f"data={result.data_result} train={result.training_result} "
        f"qa={result.qa_report} gate={result.quality_gate}"
    )
    assert result.quality_gate is not None
    assert result.quality_gate.release_eligible is True
    assert result.quality_gate.pipeline_run_id == pipeline
    assert result.training_result is not None
    assert result.training_result.run_id == result.quality_gate.run_id
    assert (
        result.training_result.processed_dataset_id
        == result.quality_gate.processed_dataset_id
    )
    if result.data_result and result.data_result.processed_dataset_id:
        from uuid import UUID

        from datasets.service import get_dataset

        processed = get_dataset(
            UUID(result.data_result.processed_dataset_id),
            postgres_settings=integration_settings,
        )
        cleanup_dataset(processed)

    assert is_release_ready(
        pipeline, postgres_settings=integration_settings
    ) is False

    # Forged client approval must not authorize release before persistence.
    from contracts.gate import HumanApproval, ReleaseRequest
    from datetime import datetime, timezone

    forged = ReleaseRequest(
        pipeline_run_id=pipeline,
        request_id=str(uuid4()),
        quality_gate=result.quality_gate,
        human_approval=HumanApproval(
            pipeline_run_id=pipeline,
            approved=True,
            approver="attacker@example.com",
            approved_at=datetime.now(timezone.utc),
        ),
        run_id=result.quality_gate.run_id,
        model_uri=result.quality_gate.model_uri,
        processed_dataset_id=result.quality_gate.processed_dataset_id,
    )
    deployer = InMemoryDeployer()
    blocked = release_model(
        forged,
        postgres_settings=integration_settings,
        mlflow_settings=mlflow_integration_settings,
        deployer=deployer,
        verify_registry=False,
        promote_champion=False,
        kube_settings=ReleaseKubeSettings(
            namespace="mlops-release",
            kubeconfig_path=None,
            context=None,
            container_image="mlops-model-server:local",
            mlflow_tracking_uri="http://host.minikube.internal:5000",
        ),
    )
    assert blocked.status == "FAILED"
    assert deployer.applies == []

    approval_req = create_approval_request(
        result.quality_gate, postgres_settings=integration_settings
    )
    assert approval_req.status == "PENDING"

    with pytest.raises(HumanApprovalNotEligibleError):
        from human_approval import build_release_request

        build_release_request(
            pipeline, postgres_settings=integration_settings
        )

    approval = submit_approval_decision(
        pipeline,
        approved=True,
        approver="reviewer@example.com",
        comment="e2e approve",
        postgres_settings=integration_settings,
    )
    assert approval.approved is True
    assert is_release_ready(
        pipeline, postgres_settings=integration_settings
    ) is True

    from human_approval import build_release_request

    release_req = build_release_request(
        pipeline,
        request_id=str(uuid4()),
        postgres_settings=integration_settings,
    )
    assert release_req.pipeline_run_id == pipeline
    assert release_req.run_id == result.quality_gate.run_id
    assert (
        release_req.processed_dataset_id
        == result.quality_gate.processed_dataset_id
    )

    deployer2 = InMemoryDeployer()
    released = release_model(
        release_req,
        postgres_settings=integration_settings,
        mlflow_settings=mlflow_integration_settings,
        deployer=deployer2,
        verify_registry=False,
        promote_champion=False,
        kube_settings=ReleaseKubeSettings(
            namespace="mlops-release",
            kubeconfig_path=None,
            context=None,
            container_image="mlops-model-server:local",
            mlflow_tracking_uri="http://host.minikube.internal:5000",
        ),
    )
    assert released.status == "SUCCEEDED"
    assert len(deployer2.applies) == 1
    assert released.run_id == result.quality_gate.run_id
    assert released.processed_dataset_id == result.quality_gate.processed_dataset_id

    with connect(integration_settings) as conn:
        conn.execute(
            "DELETE FROM quality_gate_decisions WHERE pipeline_run_id = %s",
            (pipeline,),
        )
