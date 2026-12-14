"""Integration tests for the QA Agent (live Postgres / MinIO / MLflow).

Requires Compose services and applied ``sql/001_datasets.sql``.
Run explicitly::

    python -m pytest -o "addopts=" -m integration tests/integration/test_qa_agent.py -v
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from uuid import uuid4

import pandas as pd
import pytest

from contracts.common import ColumnSchema, DatasetSchema
from contracts.qa import MetricBound, QAEvaluationRequest, QAPolicy
from contracts.training import TrainingRequest
from datasets.service import register_dataset
from qa_agent import evaluate_qa
from tests.conftest import TEST_BUCKET
from training_agent import train_model

pytestmark = [pytest.mark.integration]


def _fail_if_unavailable(exc: BaseException) -> None:
    pytest.fail(
        "PostgreSQL, MinIO ou MLflow est indisponible. "
        "docker compose up -d puis vérifier MLFLOW_TRACKING_URI. "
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


def test_evaluate_qa_after_live_training(
    tmp_path: Path,
    ensure_dataset_schema,
    cleanup_dataset,
    integration_settings,
    minio_integration_settings,
    mlflow_integration_settings,
):
    source_path = tmp_path / "source.csv"
    processed_path = tmp_path / "processed.csv"
    _write_clf_csv(source_path)
    _write_clf_csv(processed_path)

    try:
        source = register_dataset(
            source_path,
            name=f"qa-it-source-{uuid4().hex[:8]}",
            bucket=TEST_BUCKET,
            postgres_settings=integration_settings,
            minio_settings=minio_integration_settings,
        )
        processed = register_dataset(
            processed_path,
            name=f"qa-it-processed-{uuid4().hex[:8]}",
            bucket=TEST_BUCKET,
            postgres_settings=integration_settings,
            minio_settings=minio_integration_settings,
        )
    except Exception as exc:  # noqa: BLE001
        _fail_if_unavailable(exc)
        raise

    cleanup_dataset(source)
    cleanup_dataset(processed)

    schema = DatasetSchema(
        columns=[
            ColumnSchema(name="age", dtype="int64", nullable=False),
            ColumnSchema(name="income", dtype="int64", nullable=False),
            ColumnSchema(name="churn", dtype="int64", nullable=False),
        ],
        row_count=60,
    )
    transform_hash = hashlib.sha256(b"qa-it-transform").hexdigest()
    pipeline = str(uuid4())
    train_request = TrainingRequest(
        pipeline_run_id=pipeline,
        request_id=str(uuid4()),
        processed_dataset_id=str(processed.id),
        dataset_checksum_sha256=processed.checksum_sha256,
        dataset_schema=schema,
        source_dataset_id=str(source.id),
        transform_hash=transform_hash,
        task_type="classification",
        target_column="churn",
        model_type="LogisticRegression",
        random_seed=42,
        experiment_name=f"qa-it-{uuid4().hex[:8]}",
        hyperparams={"max_iter": 300},
    )
    try:
        training = train_model(
            train_request,
            postgres_settings=integration_settings,
            minio_settings=minio_integration_settings,
            mlflow_settings=mlflow_integration_settings,
        )
    except Exception as exc:  # noqa: BLE001
        _fail_if_unavailable(exc)
        raise

    assert training.status == "SUCCEEDED", (
        training.error.model_dump() if training.error else training
    )
    assert training.run_id is not None

    qa_request = QAEvaluationRequest(
        pipeline_run_id=pipeline,
        request_id=str(uuid4()),
        training=training,
        policy=QAPolicy(
            metric_bounds=[
                MetricBound(metric_name="accuracy", minimum=0.5),
                MetricBound(metric_name="f1", minimum=0.0),
            ]
        ),
    )
    report = evaluate_qa(
        qa_request,
        mlflow_settings=mlflow_integration_settings,
        postgres_settings=integration_settings,
    )
    assert report.decision == "PASS"
    assert report.run_id == training.run_id
    assert report.model_uri == training.model_uri
    assert {c.name for c in report.checks if c.status == "SKIPPED"} >= {
        "robustness",
        "fairness",
        "champion_comparison",
    }

    failing = evaluate_qa(
        QAEvaluationRequest(
            pipeline_run_id=pipeline,
            request_id=str(uuid4()),
            training=training,
            policy=QAPolicy(
                metric_bounds=[
                    MetricBound(metric_name="accuracy", minimum=1.01),
                ]
            ),
        ),
        mlflow_settings=mlflow_integration_settings,
        postgres_settings=integration_settings,
    )
    assert failing.decision == "FAIL"
    assert failing.reasons
