"""Dataset profiling into shared QualityReport and DatasetSchema contracts."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from contracts.common import ColumnSchema, DatasetSchema
from contracts.data import (
    ColumnMissingStats,
    DuplicateStats,
    InvalidValueIssue,
    QualityReport,
    SchemaIssue,
)
from data_agent.errors import DatasetProcessingError


@dataclass(frozen=True)
class ProfileResult:
    """Tabular profile used by cleaning gates and DataAgentResult."""

    dataset_schema: DatasetSchema
    quality_report: QualityReport
    column_count: int


def _dtype_name(series: pd.Series) -> str:
    """Stable, human-readable dtype label for ColumnSchema.dtype."""
    dtype = series.dtype
    if isinstance(dtype, pd.CategoricalDtype):
        return "category"
    if pd.api.types.is_bool_dtype(dtype):
        return "bool"
    if pd.api.types.is_integer_dtype(dtype):
        return "int"
    if pd.api.types.is_float_dtype(dtype):
        return "float"
    if pd.api.types.is_datetime64_any_dtype(dtype):
        return "datetime"
    if pd.api.types.is_string_dtype(dtype) or dtype == object:
        return "string"
    return str(dtype)


def _is_nullable(series: pd.Series) -> bool:
    return bool(series.isna().any())


def _missing_stats(frame: pd.DataFrame) -> dict[str, ColumnMissingStats]:
    row_count = len(frame)
    stats: dict[str, ColumnMissingStats] = {}
    for name in frame.columns:
        column = str(name)
        count = int(frame[name].isna().sum())
        fraction = float(count / row_count) if row_count > 0 else 0.0
        stats[column] = ColumnMissingStats(count=count, fraction=fraction)
    return stats


def _duplicate_stats(frame: pd.DataFrame) -> DuplicateStats:
    row_count = len(frame)
    if row_count == 0:
        return DuplicateStats(count=0, fraction=0.0)
    # Count of rows that are duplicates of an earlier row (excluding first).
    dup_mask = frame.duplicated(keep="first")
    count = int(dup_mask.sum())
    return DuplicateStats(count=count, fraction=float(count / row_count))


def _invalid_value_issues(frame: pd.DataFrame) -> list[InvalidValueIssue]:
    """Detect non-finite numeric values (NaN already counted as missing)."""
    issues: list[InvalidValueIssue] = []
    for name in frame.columns:
        series = frame[name]
        if not pd.api.types.is_numeric_dtype(series.dtype):
            continue
        values = pd.to_numeric(series, errors="coerce")
        # ±inf among successfully parsed numbers; NaN remains "missing".
        infinite_mask = values.notna() & np.isinf(values.to_numpy(dtype=float))
        count = int(np.asarray(infinite_mask).sum())
        if count > 0:
            issues.append(
                InvalidValueIssue(
                    column=str(name),
                    reason="non_finite_numeric",
                    count=count,
                )
            )
    return issues


def _schema_issues(frame: pd.DataFrame) -> list[SchemaIssue]:
    issues: list[SchemaIssue] = []
    names = [str(col) for col in frame.columns]

    if any(name.strip() == "" for name in names):
        issues.append(
            SchemaIssue(
                code="EMPTY_COLUMN_NAME",
                message="One or more columns have an empty name.",
            )
        )

    seen: set[str] = set()
    duplicates: set[str] = set()
    for name in names:
        if name in seen:
            duplicates.add(name)
        seen.add(name)
    if duplicates:
        issues.append(
            SchemaIssue(
                code="DUPLICATE_COLUMN_NAME",
                message=(
                    "Duplicate column names: "
                    + ", ".join(sorted(duplicates))
                ),
            )
        )

    if frame.shape[1] == 0:
        issues.append(
            SchemaIssue(
                code="NO_COLUMNS",
                message="DataFrame has no columns.",
            )
        )
    return issues


def build_dataset_schema(frame: pd.DataFrame) -> DatasetSchema:
    """Build a DatasetSchema from a DataFrame."""
    if not isinstance(frame, pd.DataFrame):
        raise DatasetProcessingError("profiling expects a pandas DataFrame.")
    if frame.shape[1] == 0:
        raise DatasetProcessingError(
            "Cannot build DatasetSchema for a DataFrame with no columns."
        )

    columns = [
        ColumnSchema(
            name=str(name),
            dtype=_dtype_name(frame[name]),
            nullable=_is_nullable(frame[name]),
        )
        for name in frame.columns
    ]
    return DatasetSchema(columns=columns, row_count=int(len(frame)))


def profile_dataframe(frame: pd.DataFrame) -> ProfileResult:
    """Profile a DataFrame into DatasetSchema + QualityReport.

    ``QualityReport.passed`` is ``True`` when no schema issues and no
    invalid-value issues are detected. Missing values and duplicates are
    reported as statistics and do not alone mark the report as failed;
    quality gates decide pass/fail for those thresholds.
    """
    if not isinstance(frame, pd.DataFrame):
        raise DatasetProcessingError("profiling expects a pandas DataFrame.")

    schema_issues = _schema_issues(frame)
    if frame.shape[1] == 0:
        report = QualityReport(
            passed=False,
            missing={},
            duplicates=DuplicateStats(count=0, fraction=0.0),
            invalids=[],
            schema_issues=schema_issues,
        )
        raise DatasetProcessingError(
            "Cannot profile a DataFrame with no columns."
        )

    dataset_schema = build_dataset_schema(frame)
    invalids = _invalid_value_issues(frame)
    report = QualityReport(
        passed=not schema_issues and not invalids,
        missing=_missing_stats(frame),
        duplicates=_duplicate_stats(frame),
        invalids=invalids,
        schema_issues=schema_issues,
    )
    return ProfileResult(
        dataset_schema=dataset_schema,
        quality_report=report,
        column_count=int(frame.shape[1]),
    )
