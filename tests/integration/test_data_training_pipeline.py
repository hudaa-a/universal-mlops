"""End-to-end Data Agent → Training Agent integration (live stack).

Requires Compose services and both SQL migrations:

  sql/001_datasets.sql
  sql/002_data_agent.sql

Uses ``TEST_BUCKET`` only; tracks registered datasets via ``cleanup_dataset``.
Does not assign champion/production aliases.

Run::

    python -m pytest -o "addopts=" tests/integration/test_data_training_pipeline.py -v
"""

from __future__ import annotations

import math
from pathlib import Path
from uuid import UUID, uuid4

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import pytest

from contracts.data import CleaningConfig, DataAgentRequest, QualityGates
from contracts.training import TrainingRequest
from data_agent.service import prepare_dataset
from datasets.service import get_dataset, register_dataset
from db.connection import DatabaseConnectionError, connect
from tests.conftest import TEST_BUCKET
from tracking import get_run
from training_agent import train_model
from training_agent.estimators import ensure_safe_sklearn_ensemble

pytestmark = [pytest.mark.integration]


def _fail_if_unavailable(exc: BaseException) -> None:
    pytest.fail(
        "PostgreSQL, MinIO ou MLflow est indisponible, ou schéma Data Agent "
        "absent. docker compose up -d puis appliquer sql/001_datasets.sql et "
        "sql/002_data_agent.sql. Aucun volume n'a été supprimé. "
        f"Message : {exc}"
    )


@pytest.fixture
def ensure_data_agent_schema(ensure_dataset_schema, integration_settings):
    """Require data_agent_* tables (does not apply migrations)."""
    try:
        with connect(integration_settings) as conn:
            row = conn.execute(
                """
                SELECT COUNT(*) FROM information_schema.tables
                WHERE table_schema = 'public'
                  AND table_name IN (
                    'data_agent_requests',
                    'data_agent_lineage',
                    'data_agent_quality_reports'
                  )
                """
            ).fetchone()
    except DatabaseConnectionError as exc:
        _fail_if_unavailable(exc)

    if row is None or int(row[0]) < 3:
        pytest.fail(
            "Tables Data Agent absentes. Appliquer sql/002_data_agent.sql : "
            "Get-Content .\\sql\\002_data_agent.sql -Raw | "
            "docker compose exec -T postgres psql -U mlops_admin -d mlops"
        )


def _write_classification_csv(path: Path, n: int = 80) -> None:
    """Deterministic numeric features + binary target (enough for train/test)."""
    rows = []
    for i in range(n):
        age = 18 + (i % 45)
        income = 25 + (i % 60)
        tenure = i % 12
        churn = 1 if (age + income + tenure) > 95 else 0
        rows.append(
            {
                "age": age,
                "income": income,
                "tenure": tenure,
                "churn": churn,
            }
        )
    pd.DataFrame(rows).to_csv(path, index=False)


def _build_training_request_from_data(data_result, *, target_column: str = "churn"):
    """Map DataAgentResult fields into a contract-valid TrainingRequest.

    ``TrainingRequest`` does not accept ``lineage`` (extra=forbid). Lineage is
    rebuilt by the Training Agent from ``source_dataset_id``, ``transform_hash``
    and the registry source checksum, then returned on ``TrainingResult``.
    """
    assert data_result.status == "SUCCEEDED"
    assert data_result.processed_dataset_id is not None
    assert data_result.checksum_sha256 is not None
    assert data_result.dataset_schema is not None
    assert data_result.transform_hash is not None

    return TrainingRequest(
        pipeline_run_id=data_result.pipeline_run_id,
        request_id=str(uuid4()),
        processed_dataset_id=data_result.processed_dataset_id,
        dataset_checksum_sha256=data_result.checksum_sha256,
        dataset_schema=data_result.dataset_schema,
        source_dataset_id=data_result.source_dataset_id,
        transform_hash=data_result.transform_hash,
        task_type="classification",
        target_column=target_column,
        feature_columns=None,
        model_type="LogisticRegression",
        random_seed=42,
        hyperparams={"max_iter": 400},
        experiment_name=f"e2e-data-train-{uuid4().hex[:8]}",
        register_candidate=False,
    )


def test_data_to_training_pipeline_end_to_end(
    tmp_path: Path,
    ensure_data_agent_schema,
    cleanup_dataset,
    integration_settings,
    minio_integration_settings,
    mlflow_integration_settings,
):
    # --- A. Register source dataset ---
    source_path = tmp_path / "e2e-source.csv"
    _write_classification_csv(source_path, n=80)

    try:
        source = register_dataset(
            source_path,
            name=f"e2e-data-train-source-{uuid4().hex[:8]}",
            bucket=TEST_BUCKET,
            postgres_settings=integration_settings,
            minio_settings=minio_integration_settings,
        )
    except Exception as exc:
        _fail_if_unavailable(exc)

    cleanup_dataset(source)
    source_before = get_dataset(source.id, postgres_settings=integration_settings)
    assert source_before.status == "ready"
    source_checksum_before = source_before.checksum_sha256
    source_object_key = source_before.object_key

    pipeline_run_id = str(uuid4())
    data_request_id = str(uuid4())

    # --- B. Prepare dataset (Data Agent) ---
    data_request = DataAgentRequest(
        pipeline_run_id=pipeline_run_id,
        request_id=data_request_id,
        source_dataset_id=str(source.id),
        name=f"e2e-data-train-processed-{uuid4().hex[:8]}",
        cleaning=CleaningConfig(
            drop_duplicates=True,
            null_strategy="drop_rows",
        ),
        quality_gates=QualityGates(
            require_columns=["age", "income", "tenure", "churn"],
            max_null_fraction=0.0,
            max_duplicate_fraction=0.0,
        ),
        bucket=TEST_BUCKET,
        target_format="csv",
    )

    try:
        data_result = prepare_dataset(
            data_request,
            postgres_settings=integration_settings,
            minio_settings=minio_integration_settings,
        )
    except Exception as exc:
        _fail_if_unavailable(exc)

    assert data_result.status == "SUCCEEDED", (
        data_result.error.model_dump() if data_result.error else data_result
    )
    assert data_result.processed_dataset_id is not None
    assert data_result.checksum_sha256 is not None
    assert len(data_result.checksum_sha256) == 64
    assert data_result.dataset_schema is not None
    assert data_result.dataset_schema.row_count >= 4
    assert "churn" in data_result.dataset_schema.column_names
    assert data_result.lineage is not None
    assert data_result.quality_report is not None
    assert data_result.quality_report.passed is True
    assert data_result.transform_hash is not None
    assert data_result.lineage.processed_dataset_id == data_result.processed_dataset_id
    assert data_result.lineage.source_dataset_id == str(source.id)

    processed = get_dataset(
        UUID(data_result.processed_dataset_id),
        postgres_settings=integration_settings,
    )
    cleanup_dataset(processed)
    assert processed.status == "ready"
    assert processed.checksum_sha256 == data_result.checksum_sha256

    # --- C. Build TrainingRequest from real DataAgentResult ---
    training_request = _build_training_request_from_data(data_result)
    assert training_request.processed_dataset_id == data_result.processed_dataset_id
    assert training_request.dataset_checksum_sha256 == data_result.checksum_sha256
    assert training_request.source_dataset_id == data_result.source_dataset_id
    assert training_request.transform_hash == data_result.transform_hash
    assert training_request.pipeline_run_id == data_result.pipeline_run_id
    assert training_request.feature_columns is not None
    assert "churn" not in training_request.feature_columns

    # --- D. Execute training ---
    try:
        train_result = train_model(
            training_request,
            postgres_settings=integration_settings,
            minio_settings=minio_integration_settings,
            mlflow_settings=mlflow_integration_settings,
        )
    except Exception as exc:
        _fail_if_unavailable(exc)

    assert train_result.status == "SUCCEEDED", (
        train_result.error.model_dump() if train_result.error else train_result
    )
    assert train_result.run_id
    assert train_result.experiment_id
    assert train_result.model_uri
    assert train_result.model_uri.startswith(f"runs:/{train_result.run_id}/")
    assert train_result.artifact_path == "model"
    assert train_result.processed_dataset_id == data_result.processed_dataset_id
    assert train_result.dataset_checksum_sha256 == data_result.checksum_sha256
    assert train_result.source_dataset_id == data_result.source_dataset_id
    assert train_result.transform_hash == data_result.transform_hash
    assert train_result.lineage is not None
    assert (
        train_result.lineage.processed_dataset_id
        == data_result.processed_dataset_id
    )
    assert train_result.lineage.source_dataset_id == str(source.id)
    assert (
        train_result.lineage.processed_checksum_sha256
        == data_result.checksum_sha256
    )
    assert train_result.lineage.transform_hash == data_result.transform_hash
    assert train_result.metrics
    for name, value in train_result.metrics.items():
        assert math.isfinite(value), f"metric {name} is not finite: {value}"
    assert train_result.registry_outcome == "SKIPPED"
    assert train_result.candidate_alias is None

    # --- E. Verify MLflow run + reloadable model ---
    run = get_run(train_result.run_id, settings=mlflow_integration_settings)
    assert run.info.run_id == train_result.run_id
    assert run.info.status == "FINISHED"
    params = dict(run.data.params)
    assert params.get("processed_dataset_id") == data_result.processed_dataset_id
    assert params.get("dataset_checksum_sha256") == data_result.checksum_sha256
    assert params.get("source_dataset_id") == str(source.id)
    assert params.get("transform_hash") == data_result.transform_hash
    assert params.get("random_seed") == "42"
    assert params.get("model_type") == "LogisticRegression"
    metrics = {k: float(v) for k, v in run.data.metrics.items()}
    for key, expected in train_result.metrics.items():
        assert key in metrics
        assert metrics[key] == pytest.approx(expected)

    tags = {t: run.data.tags[t] for t in run.data.tags}
    assert tags.get("processed_dataset_id") == data_result.processed_dataset_id
    assert tags.get("pipeline_run_id") == pipeline_run_id

    ensure_safe_sklearn_ensemble()
    mlflow.set_tracking_uri(mlflow_integration_settings.tracking_uri)
    loaded = mlflow.sklearn.load_model(train_result.model_uri)
    sample = pd.DataFrame(
        [
            {"age": 30, "income": 40, "tenure": 2},
            {"age": 55, "income": 70, "tenure": 10},
        ]
    )
    preds = loaded.predict(sample)
    assert len(preds) == 2
    assert all(int(p) in (0, 1) for p in np.asarray(preds).tolist())

    # --- F. Persistence: datasets + Data Agent tables unchanged / present ---
    source_after = get_dataset(source.id, postgres_settings=integration_settings)
    assert source_after.status == "ready"
    assert source_after.checksum_sha256 == source_checksum_before
    assert source_after.object_key == source_object_key

    processed_after = get_dataset(
        UUID(data_result.processed_dataset_id),
        postgres_settings=integration_settings,
    )
    assert processed_after.status == "ready"
    assert processed_after.checksum_sha256 == data_result.checksum_sha256

    with connect(integration_settings) as conn:
        lineage_row = conn.execute(
            """
            SELECT source_dataset_id, processed_dataset_id, transform_hash,
                   processed_checksum_sha256
            FROM data_agent_lineage
            WHERE request_id = %s
            """,
            (data_request_id,),
        ).fetchone()
        quality_row = conn.execute(
            """
            SELECT passed FROM data_agent_quality_reports
            WHERE request_id = %s
            """,
            (data_request_id,),
        ).fetchone()

    assert lineage_row is not None
    assert str(lineage_row[0]) == str(source.id)
    assert str(lineage_row[1]) == data_result.processed_dataset_id
    assert lineage_row[2] == data_result.transform_hash
    assert lineage_row[3] == data_result.checksum_sha256
    assert quality_row is not None
    assert quality_row[0] is True


def test_data_agent_failure_blocks_training_handoff(
    tmp_path: Path,
    ensure_data_agent_schema,
    cleanup_dataset,
    integration_settings,
    minio_integration_settings,
):
    """Failed Data Agent result must not yield a successful TrainingRequest handoff."""
    source_path = tmp_path / "fail-source.csv"
    # Missing required column ``churn`` relative to quality gate / training target.
    pd.DataFrame(
        {
            "age": [20, 30, 40, 50],
            "income": [10, 20, 30, 40],
        }
    ).to_csv(source_path, index=False)

    try:
        source = register_dataset(
            source_path,
            name=f"e2e-fail-source-{uuid4().hex[:8]}",
            bucket=TEST_BUCKET,
            postgres_settings=integration_settings,
            minio_settings=minio_integration_settings,
        )
    except Exception as exc:
        _fail_if_unavailable(exc)
    cleanup_dataset(source)

    data_request = DataAgentRequest(
        pipeline_run_id=str(uuid4()),
        request_id=str(uuid4()),
        source_dataset_id=str(source.id),
        name=f"e2e-fail-processed-{uuid4().hex[:8]}",
        quality_gates=QualityGates(
            require_columns=["age", "income", "churn"],
            max_null_fraction=0.0,
        ),
        bucket=TEST_BUCKET,
        target_format="csv",
    )
    try:
        data_result = prepare_dataset(
            data_request,
            postgres_settings=integration_settings,
            minio_settings=minio_integration_settings,
        )
    except Exception as exc:
        _fail_if_unavailable(exc)

    assert data_result.status in {"FAILED", "ERROR"}
    assert data_result.processed_dataset_id is None
    assert data_result.checksum_sha256 is None

    # Training must not be started with fabricated success fields.
    with pytest.raises((AssertionError, ValueError, TypeError)):
        _build_training_request_from_data(data_result)

    source_after = get_dataset(source.id, postgres_settings=integration_settings)
    assert source_after.status == "ready"
    assert source_after.checksum_sha256 == source.checksum_sha256


def test_training_rejects_invalid_processed_dataset_id(
    tmp_path: Path,
    ensure_data_agent_schema,
    cleanup_dataset,
    integration_settings,
    minio_integration_settings,
    mlflow_integration_settings,
):
    """Valid Data success + unknown processed id → Training FAILED, source intact."""
    source_path = tmp_path / "ok-source.csv"
    _write_classification_csv(source_path, n=40)

    try:
        source = register_dataset(
            source_path,
            name=f"e2e-badid-source-{uuid4().hex[:8]}",
            bucket=TEST_BUCKET,
            postgres_settings=integration_settings,
            minio_settings=minio_integration_settings,
        )
    except Exception as exc:
        _fail_if_unavailable(exc)
    cleanup_dataset(source)

    data_request = DataAgentRequest(
        pipeline_run_id=str(uuid4()),
        request_id=str(uuid4()),
        source_dataset_id=str(source.id),
        name=f"e2e-badid-processed-{uuid4().hex[:8]}",
        quality_gates=QualityGates(
            require_columns=["age", "income", "tenure", "churn"],
        ),
        bucket=TEST_BUCKET,
        target_format="csv",
    )
    data_result = prepare_dataset(
        data_request,
        postgres_settings=integration_settings,
        minio_settings=minio_integration_settings,
    )
    assert data_result.status == "SUCCEEDED"
    processed = get_dataset(
        UUID(data_result.processed_dataset_id),
        postgres_settings=integration_settings,
    )
    cleanup_dataset(processed)

    fake_id = str(uuid4())
    training_request = TrainingRequest(
        pipeline_run_id=data_result.pipeline_run_id,
        request_id=str(uuid4()),
        processed_dataset_id=fake_id,
        dataset_checksum_sha256=data_result.checksum_sha256,
        dataset_schema=data_result.dataset_schema,
        source_dataset_id=data_result.source_dataset_id,
        transform_hash=data_result.transform_hash,
        task_type="classification",
        target_column="churn",
        model_type="LogisticRegression",
        random_seed=1,
        experiment_name=f"e2e-badid-{uuid4().hex[:8]}",
    )
    train_result = train_model(
        training_request,
        postgres_settings=integration_settings,
        minio_settings=minio_integration_settings,
        mlflow_settings=mlflow_integration_settings,
    )
    assert train_result.status == "FAILED"
    assert train_result.error is not None
    assert train_result.model_uri is None

    source_after = get_dataset(source.id, postgres_settings=integration_settings)
    assert source_after.status == "ready"
    assert source_after.checksum_sha256 == source.checksum_sha256


def test_training_rejects_mismatched_checksum(
    tmp_path: Path,
    ensure_data_agent_schema,
    cleanup_dataset,
    integration_settings,
    minio_integration_settings,
    mlflow_integration_settings,
):
    source_path = tmp_path / "checksum-source.csv"
    _write_classification_csv(source_path, n=40)

    try:
        source = register_dataset(
            source_path,
            name=f"e2e-checksum-source-{uuid4().hex[:8]}",
            bucket=TEST_BUCKET,
            postgres_settings=integration_settings,
            minio_settings=minio_integration_settings,
        )
    except Exception as exc:
        _fail_if_unavailable(exc)
    cleanup_dataset(source)

    data_request = DataAgentRequest(
        pipeline_run_id=str(uuid4()),
        request_id=str(uuid4()),
        source_dataset_id=str(source.id),
        name=f"e2e-checksum-processed-{uuid4().hex[:8]}",
        quality_gates=QualityGates(
            require_columns=["age", "income", "tenure", "churn"],
        ),
        bucket=TEST_BUCKET,
        target_format="csv",
    )
    data_result = prepare_dataset(
        data_request,
        postgres_settings=integration_settings,
        minio_settings=minio_integration_settings,
    )
    assert data_result.status == "SUCCEEDED"
    processed = get_dataset(
        UUID(data_result.processed_dataset_id),
        postgres_settings=integration_settings,
    )
    cleanup_dataset(processed)

    wrong_checksum = "f" * 64
    assert wrong_checksum != data_result.checksum_sha256

    training_request = TrainingRequest(
        pipeline_run_id=data_result.pipeline_run_id,
        request_id=str(uuid4()),
        processed_dataset_id=data_result.processed_dataset_id,
        dataset_checksum_sha256=wrong_checksum,
        dataset_schema=data_result.dataset_schema,
        source_dataset_id=data_result.source_dataset_id,
        transform_hash=data_result.transform_hash,
        task_type="classification",
        target_column="churn",
        model_type="LogisticRegression",
        random_seed=2,
        experiment_name=f"e2e-checksum-{uuid4().hex[:8]}",
    )
    train_result = train_model(
        training_request,
        postgres_settings=integration_settings,
        minio_settings=minio_integration_settings,
        mlflow_settings=mlflow_integration_settings,
    )
    assert train_result.status == "FAILED"
    assert train_result.error is not None
    assert train_result.error.code == "DATASET_ERROR"
    assert train_result.model_uri is None

    source_after = get_dataset(source.id, postgres_settings=integration_settings)
    assert source_after.status == "ready"
    assert source_after.checksum_sha256 == source.checksum_sha256
    processed_after = get_dataset(
        UUID(data_result.processed_dataset_id),
        postgres_settings=integration_settings,
    )
    assert processed_after.checksum_sha256 == data_result.checksum_sha256
