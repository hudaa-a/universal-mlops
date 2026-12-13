"""Integration tests for the Training Agent (live Postgres / MinIO / MLflow).

Requires Compose services and applied ``sql/001_datasets.sql``.
Run explicitly::

    python -m pytest -o "addopts=" -m integration tests/integration/test_training_agent.py -v
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from uuid import uuid4

import pandas as pd
import pytest

from contracts.common import ColumnSchema, DatasetSchema
from contracts.training import TrainingRequest
from datasets.service import get_dataset, register_dataset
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


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_clf_csv(path: Path, n: int = 60) -> None:
    rows = []
    for i in range(n):
        age = 20 + (i % 40)
        income = 30 + (i % 50)
        churn = 1 if age + income > 70 else 0
        rows.append({"age": age, "income": income, "churn": churn})
    pd.DataFrame(rows).to_csv(path, index=False)


def test_train_model_live_classification(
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
            name=f"train-it-source-{uuid4().hex[:8]}",
            bucket=TEST_BUCKET,
            postgres_settings=integration_settings,
            minio_settings=minio_integration_settings,
        )
        processed = register_dataset(
            processed_path,
            name=f"train-it-processed-{uuid4().hex[:8]}",
            bucket=TEST_BUCKET,
            postgres_settings=integration_settings,
            minio_settings=minio_integration_settings,
        )
    except Exception as exc:
        _fail_if_unavailable(exc)

    cleanup_dataset(source)
    cleanup_dataset(processed)

    checksum = processed.checksum_sha256
    schema = DatasetSchema(
        columns=[
            ColumnSchema(name="age", dtype="int64", nullable=False),
            ColumnSchema(name="income", dtype="int64", nullable=False),
            ColumnSchema(name="churn", dtype="int64", nullable=False),
        ],
        row_count=60,
    )
    transform_hash = hashlib.sha256(b"training-it-transform").hexdigest()

    request = TrainingRequest(
        pipeline_run_id=str(uuid4()),
        request_id=str(uuid4()),
        processed_dataset_id=str(processed.id),
        dataset_checksum_sha256=checksum,
        dataset_schema=schema,
        source_dataset_id=str(source.id),
        transform_hash=transform_hash,
        task_type="classification",
        target_column="churn",
        model_type="LogisticRegression",
        random_seed=42,
        experiment_name=f"training-it-{uuid4().hex[:8]}",
        register_candidate=True,
        registered_model_name=f"train_it_{uuid4().hex[:8]}",
        hyperparams={"max_iter": 300},
    )

    try:
        result = train_model(
            request,
            postgres_settings=integration_settings,
            minio_settings=minio_integration_settings,
            mlflow_settings=mlflow_integration_settings,
        )
    except Exception as exc:
        _fail_if_unavailable(exc)

    assert result.status == "SUCCEEDED", (
        result.error.model_dump() if result.error else result
    )
    assert result.run_id
    assert result.model_uri and result.model_uri.startswith(
        f"runs:/{result.run_id}/"
    )
    assert result.metrics
    assert result.registry_outcome in {"REGISTERED", "FAILED"}
    if result.registry_outcome == "REGISTERED":
        assert result.candidate_alias == "candidate"
        assert result.candidate_alias not in {"champion", "production"}

    reloaded = get_dataset(processed.id, postgres_settings=integration_settings)
    assert reloaded.checksum_sha256 == checksum
