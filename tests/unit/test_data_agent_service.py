"""Unit tests for Data Agent Phase 2 orchestration (mocked I/O)."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch
from uuid import uuid4

import pandas as pd
import pytest

from contracts.common import ColumnSchema, DatasetSchema
from contracts.data import (
    CleaningConfig,
    DataAgentRequest,
    DataAgentResult,
    DatasetLineage,
    QualityGates,
    QualityReport,
)
from data_agent.errors import (
    DataAgentPersistenceError,
    DataAgentRequestConflictError,
    InvalidCleaningConfigError,
)
from data_agent.service import prepare_dataset
from datasets.errors import DatasetIntegrityError, DatasetNotFoundError
from datasets.models import Dataset
from db.config import PostgresSettings
from storage.config import MinioSettings

SOURCE_ID = uuid4()
PROCESSED_ID = uuid4()
PIPELINE_RUN_ID = str(uuid4())
REQUEST_ID = str(uuid4())
CHECKSUM_SRC = "b" * 64
CHECKSUM_OUT = "a" * 64
TRANSFORM = "c" * 64


def _pg() -> PostgresSettings:
    return PostgresSettings(
        host="127.0.0.1",
        port=5432,
        dbname="mlops",
        user="mlops_admin",
        password="secret-password",
    )


def _minio() -> MinioSettings:
    return MinioSettings(
        endpoint="127.0.0.1:9000",
        access_key="minioadmin",
        secret_key="minioadmin",
        secure=False,
        bucket="mlops-tests",
    )


def _source_dataset(**overrides) -> Dataset:
    values = {
        "id": SOURCE_ID,
        "name": "raw-churn",
        "format": "csv",
        "bucket": "mlops-tests",
        "object_key": f"datasets/{uuid4()}/raw.csv",
        "original_filename": "raw.csv",
        "content_type": "text/csv",
        "size_bytes": 128,
        "checksum_sha256": CHECKSUM_SRC,
        "status": "ready",
        "created_at": datetime.now(timezone.utc),
        "updated_at": datetime.now(timezone.utc),
    }
    values.update(overrides)
    return Dataset(**values)


def _processed_dataset(**overrides) -> Dataset:
    values = {
        "id": PROCESSED_ID,
        "name": "raw-churn-processed",
        "format": "csv",
        "bucket": "mlops-tests",
        "object_key": f"datasets/{uuid4()}/raw-processed.csv",
        "original_filename": "raw-processed.csv",
        "content_type": "text/csv",
        "size_bytes": 100,
        "checksum_sha256": CHECKSUM_OUT,
        "status": "ready",
        "created_at": datetime.now(timezone.utc),
        "updated_at": datetime.now(timezone.utc),
    }
    values.update(overrides)
    return Dataset(**values)


def _request(**overrides) -> DataAgentRequest:
    values = {
        "pipeline_run_id": PIPELINE_RUN_ID,
        "request_id": REQUEST_ID,
        "source_dataset_id": str(SOURCE_ID),
        "cleaning": CleaningConfig(
            drop_duplicates=True,
            null_strategy="drop_rows",
        ),
        "quality_gates": QualityGates(
            require_columns=["age", "label"],
            max_null_fraction=0.0,
            max_duplicate_fraction=0.0,
        ),
        "bucket": "mlops-tests",
    }
    values.update(overrides)
    return DataAgentRequest(**values)


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "age": [20, 30, None],
            "label": [0, 1, 0],
        }
    )


@contextmanager
def _fake_connect(_settings=None):
    yield MagicMock(name="conn")


@pytest.fixture
def base_patches(tmp_path: Path):
    """Common happy-path patches; tests override as needed."""
    source = _source_dataset()
    processed = _processed_dataset()

    def fake_download(_dataset_id, destination, **_kwargs):
        path = Path(destination)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("age,label\n20,0\n30,1\n", encoding="utf-8")
        return path

    with (
        patch("data_agent.service.connect", _fake_connect),
        patch(
            "data_agent.service.claim_or_get_completed",
            return_value=None,
        ) as claim,
        patch(
            "data_agent.service.get_dataset",
            return_value=source,
        ) as get_ds,
        patch(
            "data_agent.service.verify_dataset",
            return_value=source,
        ) as verify,
        patch(
            "data_agent.service.download_dataset",
            side_effect=fake_download,
        ) as download,
        patch(
            "data_agent.service.load_dataframe",
            return_value=_frame(),
        ) as load,
        patch(
            "data_agent.service.apply_cleaning",
            return_value=_frame().dropna().reset_index(drop=True),
        ) as clean,
        patch(
            "data_agent.service.register_dataset",
            return_value=processed,
        ) as register,
        patch(
            "data_agent.service.persist_success",
        ) as persist_ok,
        patch(
            "data_agent.service.persist_failure",
        ) as persist_fail,
        patch(
            "data_agent.service.compute_transform_hash",
            return_value=TRANSFORM,
        ),
        patch(
            "data_agent.service.save_dataframe",
            side_effect=lambda frame, path, format=None: Path(path),
        ) as save,
    ):
        yield {
            "claim": claim,
            "get_ds": get_ds,
            "verify": verify,
            "download": download,
            "load": load,
            "clean": clean,
            "register": register,
            "persist_ok": persist_ok,
            "persist_fail": persist_fail,
            "save": save,
            "source": source,
            "processed": processed,
        }


def test_prepare_dataset_success(base_patches):
    result = prepare_dataset(
        _request(),
        postgres_settings=_pg(),
        minio_settings=_minio(),
    )
    assert result.status == "SUCCEEDED"
    assert result.processed_dataset_id == str(PROCESSED_ID)
    assert result.checksum_sha256 == CHECKSUM_OUT
    assert result.transform_hash == TRANSFORM
    assert result.lineage is not None
    assert result.quality_report.passed is True
    assert result.error is None
    # Contract round-trip
    DataAgentResult.model_validate(result.model_dump(mode="json"))
    base_patches["register"].assert_called_once()
    base_patches["persist_ok"].assert_called_once()
    base_patches["persist_fail"].assert_not_called()


def test_source_not_found(base_patches):
    base_patches["get_ds"].side_effect = DatasetNotFoundError("missing")
    result = prepare_dataset(
        _request(),
        postgres_settings=_pg(),
        minio_settings=_minio(),
    )
    assert result.status == "ERROR"
    assert result.error is not None
    assert result.error.code == "SOURCE_NOT_FOUND"
    assert result.processed_dataset_id is None
    DataAgentResult.model_validate(result.model_dump(mode="json"))
    base_patches["register"].assert_not_called()
    base_patches["persist_fail"].assert_called()


def test_source_integrity_failure(base_patches):
    base_patches["verify"].side_effect = DatasetIntegrityError("bad hash")
    result = prepare_dataset(
        _request(),
        postgres_settings=_pg(),
        minio_settings=_minio(),
    )
    assert result.status == "FAILED"
    assert result.error is not None
    assert result.error.code == "SOURCE_INTEGRITY"
    DataAgentResult.model_validate(result.model_dump(mode="json"))
    base_patches["register"].assert_not_called()


def test_cleaning_failure(base_patches):
    base_patches["clean"].side_effect = InvalidCleaningConfigError(
        "impute_mean requires numeric columns"
    )
    result = prepare_dataset(
        _request(),
        postgres_settings=_pg(),
        minio_settings=_minio(),
    )
    assert result.status == "FAILED"
    assert result.error is not None
    assert result.error.code == "CLEANING_FAILED"
    base_patches["register"].assert_not_called()


def test_quality_gate_failure(base_patches):
    # Keep nulls so max_null_fraction=0 fails after cleaning that preserves nulls.
    base_patches["clean"].return_value = _frame()
    result = prepare_dataset(
        _request(
            cleaning=CleaningConfig(
                drop_duplicates=False,
                null_strategy="keep",
            ),
            quality_gates=QualityGates(max_null_fraction=0.0),
        ),
        postgres_settings=_pg(),
        minio_settings=_minio(),
    )
    assert result.status == "FAILED"
    assert result.error is not None
    assert result.error.code == "QUALITY_GATES_FAILED"
    assert result.quality_report.passed is False
    assert result.processed_dataset_id is None
    DataAgentResult.model_validate(result.model_dump(mode="json"))
    base_patches["register"].assert_not_called()
    base_patches["persist_fail"].assert_called()


def test_idempotent_repeated_request(base_patches):
    stored = DataAgentResult(
        status="SUCCEEDED",
        pipeline_run_id=PIPELINE_RUN_ID,
        request_id=REQUEST_ID,
        source_dataset_id=str(SOURCE_ID),
        processed_dataset_id=str(PROCESSED_ID),
        checksum_sha256=CHECKSUM_OUT,
        format="csv",
        size_bytes=100,
        dataset_schema=DatasetSchema(
            columns=[
                ColumnSchema(name="age", dtype="float", nullable=False),
                ColumnSchema(name="label", dtype="int", nullable=False),
            ],
            row_count=2,
        ),
        quality_report=QualityReport(passed=True),
        lineage=DatasetLineage(
            source_dataset_id=str(SOURCE_ID),
            processed_dataset_id=str(PROCESSED_ID),
            source_checksum_sha256=CHECKSUM_SRC,
            processed_checksum_sha256=CHECKSUM_OUT,
            transform_hash=TRANSFORM,
        ),
        transform_hash=TRANSFORM,
    )
    base_patches["claim"].return_value = stored
    result = prepare_dataset(
        _request(),
        postgres_settings=_pg(),
        minio_settings=_minio(),
    )
    assert result.status == "SUCCEEDED"
    assert result.processed_dataset_id == str(PROCESSED_ID)
    base_patches["get_ds"].assert_not_called()
    base_patches["register"].assert_not_called()


def test_same_request_id_different_payload(base_patches):
    base_patches["claim"].side_effect = DataAgentRequestConflictError(
        "payload mismatch"
    )
    result = prepare_dataset(
        _request(),
        postgres_settings=_pg(),
        minio_settings=_minio(),
    )
    assert result.status == "ERROR"
    assert result.error is not None
    assert result.error.code == "REQUEST_CONFLICT"
    base_patches["get_ds"].assert_not_called()


def test_persistence_failure_compensates(base_patches):
    base_patches["persist_ok"].side_effect = DataAgentPersistenceError("db down")
    with patch(
        "data_agent.service._compensate_processed_dataset"
    ) as compensate:
        result = prepare_dataset(
            _request(),
            postgres_settings=_pg(),
            minio_settings=_minio(),
        )
    assert result.status == "ERROR"
    assert result.error is not None
    assert result.error.code == "PERSISTENCE_FAILED"
    compensate.assert_called_once()
    DataAgentResult.model_validate(result.model_dump(mode="json"))


def test_temp_files_cleaned_on_success(base_patches, tmp_path: Path):
    created: list[Path] = []

    real_mkdtemp = __import__("tempfile").mkdtemp

    def tracking_mkdtemp(*args, **kwargs):
        path = Path(real_mkdtemp(*args, **kwargs))
        created.append(path)
        return str(path)

    with patch("data_agent.service.tempfile.mkdtemp", side_effect=tracking_mkdtemp):
        result = prepare_dataset(
            _request(),
            postgres_settings=_pg(),
            minio_settings=_minio(),
        )
    assert result.status == "SUCCEEDED"
    assert created
    for path in created:
        assert not path.exists()


def test_lineage_and_quality_persisted_on_success(base_patches):
    prepare_dataset(
        _request(),
        postgres_settings=_pg(),
        minio_settings=_minio(),
    )
    kwargs = base_patches["persist_ok"].call_args.kwargs
    assert kwargs["lineage"].processed_dataset_id == str(PROCESSED_ID)
    assert kwargs["quality_report"].passed is True
    assert kwargs["result"].status == "SUCCEEDED"
