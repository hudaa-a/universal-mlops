"""Evaluate QualityGates against a post-cleaning profile."""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd

from contracts.common import DatasetSchema
from contracts.data import (
    QualityGates,
    QualityReport,
    SchemaIssue,
)
from data_agent.errors import QualityGateFailure
from data_agent.profiling import ProfileResult, profile_dataframe


def evaluate_quality_gates(
    profile: ProfileResult,
    gates: QualityGates | None = None,
    *,
    raise_on_failure: bool = False,
) -> QualityReport:
    """Evaluate gates against a post-cleaning ``ProfileResult``.

    Returns a ``QualityReport`` whose ``passed`` flag reflects gate
    outcomes. Gate failures are recorded as ``schema_issues`` with stable
    codes; base profiling statistics (missing/duplicates/invalids) are
    preserved from ``profile``.
    """
    cfg = gates if gates is not None else QualityGates()
    base = profile.quality_report
    issues: list[SchemaIssue] = list(base.schema_issues)
    failed = False

    available = set(profile.dataset_schema.column_names)
    missing_required = [
        name for name in cfg.require_columns if name not in available
    ]
    if missing_required:
        failed = True
        issues.append(
            SchemaIssue(
                code="MISSING_REQUIRED_COLUMN",
                message=(
                    "Required columns missing after cleaning: "
                    + ", ".join(missing_required)
                ),
            )
        )

    if cfg.max_null_fraction is not None:
        offenders: list[str] = []
        for column, stats in base.missing.items():
            if stats.fraction > cfg.max_null_fraction:
                offenders.append(
                    f"{column}={stats.fraction:.6f}"
                )
        if offenders:
            failed = True
            issues.append(
                SchemaIssue(
                    code="NULL_FRACTION_EXCEEDED",
                    message=(
                        f"max_null_fraction={cfg.max_null_fraction} exceeded: "
                        + ", ".join(offenders)
                    ),
                )
            )

    if cfg.max_duplicate_fraction is not None:
        dup_fraction = base.duplicates.fraction
        if dup_fraction > cfg.max_duplicate_fraction:
            failed = True
            issues.append(
                SchemaIssue(
                    code="DUPLICATE_FRACTION_EXCEEDED",
                    message=(
                        f"max_duplicate_fraction={cfg.max_duplicate_fraction} "
                        f"exceeded: observed={dup_fraction:.6f}"
                    ),
                )
            )

    if cfg.fail_on_schema_mismatch and base.schema_issues:
        failed = True
        # Preserve original schema issues; add a gate-level marker once.
        if not any(issue.code == "SCHEMA_MISMATCH" for issue in issues):
            issues.append(
                SchemaIssue(
                    code="SCHEMA_MISMATCH",
                    message=(
                        "fail_on_schema_mismatch=true and profiling reported "
                        "schema issues."
                    ),
                )
            )

    # Invalid values from profiling also fail the gate evaluation.
    if base.invalids:
        failed = True
        if not any(issue.code == "INVALID_VALUES_PRESENT" for issue in issues):
            issues.append(
                SchemaIssue(
                    code="INVALID_VALUES_PRESENT",
                    message="Profiling reported invalid values in one or more columns.",
                )
            )

    passed = not failed
    report = QualityReport(
        passed=passed,
        missing=dict(base.missing),
        duplicates=base.duplicates,
        invalids=list(base.invalids),
        schema_issues=issues,
    )
    if raise_on_failure and not passed:
        raise QualityGateFailure(
            "Quality gates failed: "
            + "; ".join(issue.message for issue in issues)
        )
    return report


def validate_cleaned_output(
    cleaned: pd.DataFrame,
    *,
    source_rows: int,
    required_columns: Iterable[str] = (),
) -> list[SchemaIssue]:
    """Check that cleaning left a usable dataset (no minimum size imposed).

    Returns an empty list when required columns are still present, the output
    has at least one row, and at least one column holds a value. Otherwise
    one ``SchemaIssue`` explains why the result must not be reported as a
    success.
    """
    present = {str(name) for name in cleaned.columns}
    missing_required = [
        str(name) for name in required_columns if str(name) not in present
    ]
    if missing_required:
        return [
            SchemaIssue(
                code="MISSING_REQUIRED_COLUMN",
                message=(
                    "Required columns missing after cleaning: "
                    + ", ".join(missing_required)
                ),
            )
        ]
    if len(cleaned) == 0:
        reason = (
            f"Cleaning removed all {source_rows} source row(s)."
            if source_rows > 0
            else "The source dataset contains no data rows."
        )
        return [
            SchemaIssue(
                code="EMPTY_PROCESSED_DATASET",
                message=f"{reason} The processed dataset would be empty.",
            )
        ]
    if cleaned.shape[1] == 0 or not bool(cleaned.notna().any().any()):
        return [
            SchemaIssue(
                code="NO_USABLE_COLUMNS",
                message=(
                    "The processed dataset has no column containing any value."
                ),
            )
        ]
    return []


def profile_and_evaluate(
    frame,
    gates: QualityGates | None = None,
    *,
    raise_on_failure: bool = False,
) -> tuple[DatasetSchema, QualityReport]:
    """Profile a (post-cleaning) DataFrame and evaluate quality gates."""
    profile = profile_dataframe(frame)
    report = evaluate_quality_gates(
        profile,
        gates,
        raise_on_failure=raise_on_failure,
    )
    return profile.dataset_schema, report
