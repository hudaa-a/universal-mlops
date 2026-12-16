"""Unit tests for Training Agent dataset retrieval and validation."""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import patch
from uuid import uuid4

import pandas as pd
import pytest

from contracts.common import ColumnSchema, DatasetSchema
from contracts.training import TrainingRequest
from datasets.errors import DatasetIntegrityError, DatasetNotFoundError
from datasets.models import Dataset
from training_agent.dataset import (
    fetch_and_verify_processed_dataset,
    validate_frame_against_request,
)
from training_agent.errors import TrainingDatasetError, TrainingValidationError

SOURCE_ID = str(uuid4())
PROCESSED_ID = str(uuid4())
CHECKSUM = "a" * 64
TRANSFORM = "c" * 64
PIPELINE = str(uuid4())
REQUEST = str(uuid4())


def _schema() -> DatasetSchema:
    return DatasetSchema(
        columns=[
            ColumnSchema(name="age", dtype="float", nullable=False),
            ColumnSchema(name="income", dtype="float", nullable=True),
            ColumnSchema(name="churn", dtype="int", nullable=False),
        ],
        row_count=10,
    )


def _request(**overrides) -> TrainingRequest:
    values = {
        "pipeline_run_id": PIPELINE,
        "request_id": REQUEST,
        "processed_dataset_id": PROCESSED_ID,
        "dataset_checksum_sha256": CHECKSUM,
        "dataset_schema": _schema(),
        "source_dataset_id": SOURCE_ID,
        "transform_hash": TRANSFORM,
        "task_type": "classification",
        "target_column": "churn",
    }
    values.update(overrides)
    return TrainingRequest(**values)


def _dataset(**overrides) -> Dataset:
    from uuid import UUID

    values = {
        "id": UUID(PROCESSED_ID),
        "name": "processed",
        "format": "csv",
        "bucket": "mlops",
        "object_key": "datasets/x/processed.csv",
        "original_filename": "processed.csv",
        "content_type": "text/csv",
        "size_bytes": 100,
        "checksum_sha256": CHECKSUM,
        "status": "ready",
        "created_at": datetime.now(timezone.utc),
        "updated_at": datetime.now(timezone.utc),
    }
    values.update(overrides)
    raw_id = values["id"]
    values["id"] = raw_id if isinstance(raw_id, UUID) else UUID(str(raw_id))
    return Dataset(**values)


def test_fetch_and_verify_ok():
    request = _request()
    processed = _dataset(id=PROCESSED_ID)

    with (
        patch(
            "training_agent.dataset.get_dataset",
            return_value=processed,
        ) as get_mock,
        patch(
            "training_agent.dataset.verify_dataset",
            return_value=processed,
        ) as verify_mock,
    ):
        result = fetch_and_verify_processed_dataset(request)

    assert result.id == processed.id
    get_mock.assert_called_once()
    verify_mock.assert_called_once()


def test_fetch_checksum_mismatch_against_request():
    request = _request()
    processed = _dataset(id=PROCESSED_ID, checksum_sha256="b" * 64)
    with patch("training_agent.dataset.get_dataset", return_value=processed):
        with pytest.raises(TrainingDatasetError, match="Checksum mismatch"):
            fetch_and_verify_processed_dataset(request)


def test_fetch_not_found():
    request = _request()
    with patch(
        "training_agent.dataset.get_dataset",
        side_effect=DatasetNotFoundError("missing"),
    ):
        with pytest.raises(TrainingDatasetError, match="missing"):
            fetch_and_verify_processed_dataset(request)


def test_fetch_verify_integrity_error():
    request = _request()
    processed = _dataset(id=PROCESSED_ID)
    with (
        patch("training_agent.dataset.get_dataset", return_value=processed),
        patch(
            "training_agent.dataset.verify_dataset",
            side_effect=DatasetIntegrityError("bad hash"),
        ),
    ):
        with pytest.raises(TrainingDatasetError, match="bad hash"):
            fetch_and_verify_processed_dataset(request)


def test_validate_frame_ok():
    request = _request()
    frame = pd.DataFrame(
        {
            "age": [20, 30, 40, 50, 60],
            "income": [1.0, 2.0, 3.0, 4.0, 5.0],
            "churn": [0, 1, 0, 1, 0],
        }
    )
    features, target = validate_frame_against_request(frame, request)
    assert features == ["age", "income"]
    assert target == "churn"


def test_validate_frame_missing_target():
    request = _request()
    frame = pd.DataFrame({"age": [1, 2, 3, 4], "income": [1, 2, 3, 4]})
    with pytest.raises(TrainingValidationError, match="missing schema columns"):
        validate_frame_against_request(frame, request)


def test_validate_frame_missing_target_present_in_schema_columns():
    request = _request()
    # Schema columns exist but target values column dropped after schema check
    # is simulated by renaming target away while keeping a dummy schema col.
    frame = pd.DataFrame(
        {
            "age": [1, 2, 3, 4, 5],
            "income": [1, 2, 3, 4, 5],
            "churn": [0, 1, 0, 1, 0],
        }
    )
    frame = frame.drop(columns=["churn"])
    frame["churn_missing"] = [0, 1, 0, 1, 0]
    with pytest.raises(TrainingValidationError, match="missing schema columns"):
        validate_frame_against_request(frame, request)


def test_validate_frame_too_small():
    request = _request()
    frame = pd.DataFrame(
        {"age": [1, 2], "income": [1, 2], "churn": [0, 1]}
    )
    with pytest.raises(TrainingValidationError, match="at least 4 rows"):
        validate_frame_against_request(frame, request)


def test_validate_string_target_and_single_class():
    schema = DatasetSchema(
        columns=[
            ColumnSchema(name="age", dtype="float", nullable=False),
            ColumnSchema(name="label", dtype="string", nullable=False),
        ],
        row_count=4,
    )
    request = _request(dataset_schema=schema, target_column="label")
    frame = pd.DataFrame({"age": [1, 2, 3, 4], "label": ["yes", "yes", "yes", "yes"]})
    with pytest.raises(TrainingValidationError, match="at least two classes"):
        validate_frame_against_request(frame, request)


def test_validate_regression_rejects_non_numeric_target():
    schema = DatasetSchema(
        columns=[
            ColumnSchema(name="age", dtype="float", nullable=False),
            ColumnSchema(name="label", dtype="string", nullable=False),
        ],
        row_count=4,
    )
    request = _request(
        dataset_schema=schema,
        target_column="label",
        task_type="regression",
        model_type="LinearRegression",
    )
    frame = pd.DataFrame({"age": [1, 2, 3, 4], "label": ["a", "b", "a", "b"]})
    with pytest.raises(TrainingValidationError, match="must be numeric"):
        validate_frame_against_request(frame, request)
