"""Retrieve, verify and prepare processed datasets for training."""

from __future__ import annotations

import tempfile
from pathlib import Path
from uuid import UUID

import numpy as np
import pandas as pd

from contracts.common import DatasetSchema
from contracts.training import TrainingRequest
from data_agent.io import load_dataframe
from datasets.errors import (
    DatasetIntegrityError,
    DatasetNotFoundError,
    DatasetServiceError,
)
from datasets.models import Dataset
from datasets.service import download_dataset, get_dataset, verify_dataset
from db.config import PostgresSettings
from storage.config import MinioSettings
from training_agent.errors import TrainingDatasetError, TrainingValidationError


def fetch_and_verify_processed_dataset(
    request: TrainingRequest,
    *,
    postgres_settings: PostgresSettings | None = None,
    minio_settings: MinioSettings | None = None,
) -> Dataset:
    """Load dataset metadata, verify integrity and checksum against the request."""
    dataset_id = UUID(request.processed_dataset_id)
    try:
        dataset = get_dataset(dataset_id, postgres_settings=postgres_settings)
    except DatasetNotFoundError as exc:
        raise TrainingDatasetError(str(exc)) from exc
    except DatasetServiceError as exc:
        raise TrainingDatasetError(str(exc)) from exc

    if dataset.status != "ready":
        raise TrainingDatasetError(
            f"Processed dataset {dataset.id} is not ready "
            f"(status={dataset.status!r})."
        )

    if dataset.checksum_sha256 != request.dataset_checksum_sha256:
        raise TrainingDatasetError(
            f"Checksum mismatch for dataset {dataset.id}: "
            "request does not match registry metadata."
        )

    try:
        verified = verify_dataset(
            dataset_id,
            postgres_settings=postgres_settings,
            minio_settings=minio_settings,
        )
    except DatasetIntegrityError as exc:
        raise TrainingDatasetError(str(exc)) from exc
    except DatasetServiceError as exc:
        raise TrainingDatasetError(str(exc)) from exc

    if verified.checksum_sha256 != request.dataset_checksum_sha256:
        raise TrainingDatasetError(
            f"Checksum mismatch after verify for dataset {dataset.id}."
        )
    return verified


def download_processed_frame(
    dataset: Dataset,
    *,
    postgres_settings: PostgresSettings | None = None,
    minio_settings: MinioSettings | None = None,
) -> pd.DataFrame:
    """Download the processed object and load it as a DataFrame."""
    suffix = f".{dataset.format}" if dataset.format in {"csv", "parquet"} else ""
    tmp_dir = Path(tempfile.mkdtemp(prefix="mlops-train-ds-"))
    destination = tmp_dir / f"processed{suffix}"
    try:
        path = download_dataset(
            dataset.id,
            destination,
            postgres_settings=postgres_settings,
            minio_settings=minio_settings,
        )
        return load_dataframe(path, format=dataset.format)  # type: ignore[arg-type]
    except (DatasetIntegrityError, DatasetServiceError, DatasetNotFoundError) as exc:
        raise TrainingDatasetError(str(exc)) from exc
    except Exception as exc:
        raise TrainingDatasetError(
            f"Failed to load processed dataset {dataset.id}: {exc}"
        ) from exc


def validate_frame_against_request(
    frame: pd.DataFrame,
    request: TrainingRequest,
) -> tuple[list[str], str]:
    """Validate schema / target / features against the loaded frame.

    Returns ``(feature_columns, target_column)``.
    """
    assert request.feature_columns is not None
    schema: DatasetSchema = request.dataset_schema
    schema_names = list(schema.column_names)
    frame_columns = [str(col) for col in frame.columns]

    missing_schema = [name for name in schema_names if name not in frame_columns]
    if missing_schema:
        raise TrainingValidationError(
            f"Loaded dataset missing schema columns: {missing_schema}."
        )

    target = request.target_column
    features = list(request.feature_columns)

    if target not in frame_columns:
        raise TrainingValidationError(
            f"target_column {target!r} is not present in the loaded dataset."
        )
    missing_features = [name for name in features if name not in frame_columns]
    if missing_features:
        raise TrainingValidationError(
            f"feature_columns missing from loaded dataset: {missing_features}."
        )
    if target in features:
        raise TrainingValidationError(
            "target_column must not appear in feature_columns."
        )
    if frame[target].isna().any():
        raise TrainingValidationError(
            f"target_column {target!r} contains null values."
        )
    _validate_target(frame[target], target, request.task_type)
    if len(frame) < 4:
        raise TrainingValidationError(
            "Processed dataset must contain at least 4 rows for train/test split."
        )
    return features, target


def _validate_target(series: pd.Series, target: str, task_type: str) -> None:
    """Check the target without treating it as an input feature."""
    if task_type == "regression":
        numeric_dtype = pd.api.types.is_numeric_dtype(series.dtype)
        if not numeric_dtype or pd.api.types.is_bool_dtype(series.dtype):
            raise TrainingValidationError(
                f"Regression target {target!r} must be numeric."
            )
        values = pd.to_numeric(series, errors="coerce").to_numpy(
            dtype=float, na_value=np.nan
        )
        if bool(np.isinf(values).any()):
            raise TrainingValidationError(
                f"Regression target {target!r} contains non-finite values."
            )
        return
    try:
        class_count = int(series.nunique(dropna=True))
    except TypeError as exc:
        raise TrainingValidationError(
            f"Classification target {target!r} contains values that cannot "
            "be used as class labels."
        ) from exc
    if class_count < 2:
        raise TrainingValidationError(
            f"Classification target {target!r} must contain at least two classes."
        )


def resolve_source_checksum(
    source_dataset_id: str,
    *,
    postgres_settings: PostgresSettings | None = None,
) -> str:
    """Read the source dataset checksum from the registry."""
    try:
        source = get_dataset(
            UUID(source_dataset_id),
            postgres_settings=postgres_settings,
        )
    except DatasetNotFoundError as exc:
        raise TrainingDatasetError(str(exc)) from exc
    except DatasetServiceError as exc:
        raise TrainingDatasetError(str(exc)) from exc
    return source.checksum_sha256
