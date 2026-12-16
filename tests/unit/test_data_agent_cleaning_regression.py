"""Regression tests: generic cleaning/validation hardening in the Data Agent.

Regression case: a CSV with a trailing comma yields an entirely empty column
(e.g. ``Unnamed: 32`` in the Breast Cancer file); the default ``drop_rows``
strategy used to delete every row and the agent still reported SUCCEEDED.
"""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch
from uuid import uuid4

import numpy as np
import pandas as pd
import pytest

from contracts.data import CleaningConfig, DataAgentRequest, QualityGates
from data_agent.cleaning import CleaningOperation, apply_cleaning
from data_agent.errors import InvalidCleaningConfigError, InvalidValueError
from data_agent.gates import (
    evaluate_quality_gates,
    profile_and_evaluate,
    validate_cleaned_output,
)
from data_agent.profiling import profile_dataframe
from data_agent.service import prepare_dataset
from datasets.models import Dataset

SOURCE_ID = uuid4()
PROCESSED_ID = uuid4()


def _breast_cancer_like(rows: int = 6) -> pd.DataFrame:
    """Features + target + an entirely empty trailing column."""
    return pd.DataFrame(
        {
            "id": range(100, 100 + rows),
            "diagnosis": ["M", "B"] * (rows // 2),
            "radius_mean": [10.0 + i for i in range(rows)],
            "Unnamed: 32": [np.nan] * rows,
        }
    )


# --- 1. entirely empty column ----------------------------------------------


def test_empty_column_is_dropped_and_rows_survive_drop_rows():
    frame = _breast_cancer_like()
    ops: list[CleaningOperation] = []
    cleaned = apply_cleaning(frame, CleaningConfig(), operations=ops)
    assert len(cleaned) == len(frame)
    assert "Unnamed: 32" not in cleaned.columns
    assert list(cleaned.columns) == ["id", "diagnosis", "radius_mean"]
    assert [op.name for op in ops] == ["drop_empty_columns"]
    assert "Unnamed: 32" in ops[0].detail
    assert "Unnamed: 32" in frame.columns  # input never modified


def test_empty_column_dropped_for_every_null_strategy():
    for strategy in ("keep", "impute_mode"):
        cleaned = apply_cleaning(
            _breast_cancer_like(),
            CleaningConfig(null_strategy=strategy),  # type: ignore[arg-type]
        )
        assert "Unnamed: 32" not in cleaned.columns
        assert len(cleaned) == 6


def test_empty_column_kept_when_required_by_gate_or_dtype_override():
    frame = _breast_cancer_like()
    kept = apply_cleaning(
        frame,
        CleaningConfig(null_strategy="keep"),
        protected_columns=["Unnamed: 32"],
    )
    assert "Unnamed: 32" in kept.columns
    overridden = apply_cleaning(
        frame,
        CleaningConfig(
            null_strategy="keep", dtype_overrides={"Unnamed: 32": "float"}
        ),
    )
    assert "Unnamed: 32" in overridden.columns


def test_empty_column_profiling():
    profile = profile_dataframe(_breast_cancer_like())
    assert profile.empty_columns == ("Unnamed: 32",)
    assert profile.quality_report.missing["Unnamed: 32"].fraction == 1.0
    assert "Unnamed: 32" not in profile.constant_columns


def test_all_columns_empty_is_not_silently_emptied():
    frame = pd.DataFrame({"a": [None, None], "b": [None, None]})
    cleaned = apply_cleaning(frame, CleaningConfig(null_strategy="keep"))
    assert list(cleaned.columns) == ["a", "b"]  # nothing dropped
    issues = validate_cleaned_output(cleaned, source_rows=len(frame))
    assert [issue.code for issue in issues] == ["NO_USABLE_COLUMNS"]


# --- 2 / 3. missing numerical / categorical values -------------------------


def test_missing_numeric_values_configurable():
    frame = pd.DataFrame({"x": [1.0, None, 3.0], "y": [10.0, 20.0, 30.0]})
    ops: list[CleaningOperation] = []
    imputed = apply_cleaning(
        frame,
        CleaningConfig(null_strategy="impute_mean"),
        operations=ops,
    )
    assert imputed["x"].tolist() == [1.0, 2.0, 3.0]
    assert [op.name for op in ops] == ["impute_mean"]
    assert "1 cell(s)" in ops[0].detail

    dropped = apply_cleaning(frame, CleaningConfig(null_strategy="drop_rows"))
    assert len(dropped) == 2
    kept = apply_cleaning(frame, CleaningConfig(null_strategy="keep"))
    assert len(kept) == 3 and kept["x"].isna().sum() == 1


def test_missing_categorical_values_configurable():
    frame = pd.DataFrame({"c": ["a", "a", None, "b"], "n": [1, 2, 3, 4]})
    imputed = apply_cleaning(frame, CleaningConfig(null_strategy="impute_mode"))
    assert imputed["c"].tolist() == ["a", "a", "a", "b"]
    dropped = apply_cleaning(frame, CleaningConfig(null_strategy="drop_rows"))
    assert dropped["c"].tolist() == ["a", "a", "b"]
    kept = apply_cleaning(frame, CleaningConfig(null_strategy="keep"))
    assert kept["c"].isna().sum() == 1


# --- 4. duplicate rows ------------------------------------------------------


def test_duplicate_rows_detected_and_removed():
    frame = pd.DataFrame({"a": [1, 1, 2], "b": ["x", "x", "y"]})
    assert profile_dataframe(frame).quality_report.duplicates.count == 1
    ops: list[CleaningOperation] = []
    cleaned = apply_cleaning(frame, CleaningConfig(), operations=ops)
    assert len(cleaned) == 2
    assert [op.name for op in ops] == ["drop_duplicates"]
    kept = apply_cleaning(frame, CleaningConfig(drop_duplicates=False))
    assert len(kept) == 3


# --- 5. infinite values -----------------------------------------------------


def test_infinite_values_detected_before_cleaning_and_replaced():
    frame = pd.DataFrame(
        {"a": [1.0, np.inf, 3.0], "b": [-np.inf, 2.0, 3.0], "c": [1.0, 2.0, 3.0]}
    )
    profile = profile_dataframe(frame)
    invalid = {issue.column: issue for issue in profile.quality_report.invalids}
    assert set(invalid) == {"a", "b"}
    assert all(issue.reason == "non_finite_numeric" for issue in invalid.values())
    assert profile.quality_report.passed is False

    kept_ops: list[CleaningOperation] = []
    kept = apply_cleaning(
        frame,
        CleaningConfig(null_strategy="keep", drop_duplicates=False),
        operations=kept_ops,
    )
    assert len(kept) == 3
    assert [op.name for op in kept_ops] == ["replace_non_finite"]
    assert int(kept["a"].isna().sum()) == 1
    assert int(kept["b"].isna().sum()) == 1
    finite = kept[["a", "b", "c"]].to_numpy(dtype=float)
    assert not np.isinf(finite).any()

    with pytest.raises(InvalidValueError, match="Non-finite"):
        apply_cleaning(
            frame,
            CleaningConfig(
                invalid_value_strategy="reject",
                null_strategy="keep",
                drop_duplicates=False,
            ),
        )

    dropped_ops: list[CleaningOperation] = []
    dropped = apply_cleaning(frame, CleaningConfig(), operations=dropped_ops)
    assert len(dropped) == 1
    assert [op.name for op in dropped_ops] == [
        "replace_non_finite",
        "drop_rows_with_nulls",
    ]
    _, report = profile_and_evaluate(dropped, QualityGates())
    assert report.passed is True


# --- 6. cleaning that would otherwise produce zero rows --------------------


def test_zero_rows_after_cleaning_is_flagged():
    frame = pd.DataFrame({"a": [1.0, None], "b": [None, 2.0]})
    cleaned = apply_cleaning(frame, CleaningConfig(null_strategy="drop_rows"))
    assert len(cleaned) == 0
    issues = validate_cleaned_output(cleaned, source_rows=len(frame))
    assert [issue.code for issue in issues] == ["EMPTY_PROCESSED_DATASET"]
    assert "removed all 2 source row" in issues[0].message


def test_source_without_rows_is_flagged():
    frame = pd.DataFrame({"a": pd.Series([], dtype=float)})
    cleaned = apply_cleaning(frame, CleaningConfig())
    issues = validate_cleaned_output(cleaned, source_rows=0)
    assert [issue.code for issue in issues] == ["EMPTY_PROCESSED_DATASET"]
    assert "no data rows" in issues[0].message


def test_all_null_single_column_still_raises_on_impute_mode():
    with pytest.raises(InvalidCleaningConfigError, match="no valid mode"):
        apply_cleaning(
            pd.DataFrame({"color": [None, None]}),
            CleaningConfig(null_strategy="impute_mode", drop_duplicates=False),
        )


# --- 7. normal clean dataset ------------------------------------------------


def test_clean_dataset_is_unchanged():
    frame = pd.DataFrame(
        {"age": [20, 30, 40], "city": ["Paris", "Lyon", "Nice"], "s": [1.5, 2.5, 2.0]}
    )
    ops: list[CleaningOperation] = []
    cleaned = apply_cleaning(frame, CleaningConfig(), operations=ops)
    pd.testing.assert_frame_equal(cleaned, frame)
    assert ops == []
    assert validate_cleaned_output(cleaned, source_rows=len(frame)) == []


def test_outliers_and_high_cardinality_columns_are_preserved():
    frame = pd.DataFrame(
        {
            "row_id": range(50),  # unique per row
            "name": [f"user-{i}" for i in range(50)],
            "value": [1.0] * 49 + [1_000_000.0],  # statistical outlier
        }
    )
    profile = profile_dataframe(frame)
    # Nearly-constant numeric columns have IQR 0 and are not flagged.
    assert "value" not in dict(profile.outlier_counts)
    assert "name" not in dict(profile.outlier_counts)
    assert profile.quality_report.passed is True
    cleaned = apply_cleaning(frame, CleaningConfig())
    pd.testing.assert_frame_equal(cleaned, frame)


def test_iqr_outliers_are_counted_on_numeric_columns_only():
    frame = pd.DataFrame(
        {
            "value": [1, 2, 3, 4, 5, 6, 7, 100],
            "city": ["a", "b", "c", "d", "e", "f", "g", "h"],
            "flag": [True, False, True, False, True, False, True, False],
        }
    )
    profile = profile_dataframe(frame)
    assert profile.numerical_columns == ("value",)
    assert set(profile.categorical_columns) == {"city", "flag"}
    assert dict(profile.outlier_counts) == {"value": 1}
    cleaned = apply_cleaning(
        frame, CleaningConfig(null_strategy="keep", drop_duplicates=False)
    )
    assert cleaned["value"].iloc[-1] == 100


def test_impute_median_uses_median_for_numbers_and_mode_for_categories():
    frame = pd.DataFrame({"x": [1.0, None, 100.0], "c": ["a", "a", None]})
    ops: list[CleaningOperation] = []
    cleaned = apply_cleaning(
        frame,
        CleaningConfig(null_strategy="impute_median", drop_duplicates=False),
        operations=ops,
    )
    assert cleaned["x"].iloc[0] == pytest.approx(1.0)
    assert cleaned["x"].iloc[1] == pytest.approx(50.5)
    assert cleaned["x"].iloc[2] == pytest.approx(100.0)
    assert cleaned["c"].tolist() == ["a", "a", "a"]
    assert [op.name for op in ops] == ["impute_median"]


def test_impute_median_uses_explicit_missing_token_for_protected_empty_column():
    frame = pd.DataFrame(
        {"c": pd.Series([None, None], dtype="object"), "x": [1.0, 2.0]}
    )
    cleaned = apply_cleaning(
        frame,
        CleaningConfig(null_strategy="impute_median", drop_duplicates=False),
        protected_columns=["c"],
    )
    assert cleaned["c"].tolist() == ["missing", "missing"]
    assert "c" in cleaned.columns


def test_suspicious_numeric_text_is_reported_and_not_cast():
    frame = pd.DataFrame({"code": ["1", "2", "3"], "city": ["a", "b", "c"]})
    profile = profile_dataframe(frame)
    assert profile.suspicious_columns == ("code",)
    assert "code" in profile.categorical_columns
    cleaned = apply_cleaning(
        frame, CleaningConfig(null_strategy="keep", drop_duplicates=False)
    )
    assert cleaned["code"].tolist() == ["1", "2", "3"]
    assert not pd.api.types.is_numeric_dtype(cleaned["code"].dtype)


def test_required_column_missing_after_cleaning_is_rejected():
    issues = validate_cleaned_output(
        pd.DataFrame({"a": [1.0]}),
        source_rows=1,
        required_columns=["diagnosis"],
    )
    assert [issue.code for issue in issues] == ["MISSING_REQUIRED_COLUMN"]
    assert "diagnosis" in issues[0].message


# --- 8. constant columns ----------------------------------------------------


def test_constant_columns_detected_but_kept():
    frame = pd.DataFrame(
        {
            "flag": [1, 1, 1],
            "label": ["x", "x", "x"],
            "partial": [2.0, None, 2.0],  # one distinct non-null value
            "varied": [1, 2, 3],
            "empty": [None, None, None],
        }
    )
    profile = profile_dataframe(frame)
    assert set(profile.constant_columns) == {"flag", "label", "partial"}
    assert profile.empty_columns == ("empty",)

    cleaned = apply_cleaning(
        frame, CleaningConfig(null_strategy="keep", drop_duplicates=False)
    )
    assert {"flag", "label", "partial", "varied"} <= set(cleaned.columns)
    assert "empty" not in cleaned.columns


# --- existing gates keep working -------------------------------------------


def test_gates_unchanged_for_valid_profile():
    profile = profile_dataframe(pd.DataFrame({"a": [1, 2], "b": [3, 4]}))
    assert evaluate_quality_gates(profile, QualityGates()).passed is True


# --- service level (mocked I/O, real cleaning) -----------------------------


def _dataset(dataset_id, name, checksum) -> Dataset:
    now = datetime.now(timezone.utc)
    return Dataset(
        id=dataset_id,
        name=name,
        format="csv",
        bucket="b",
        object_key=f"datasets/{dataset_id}/{name}.csv",
        original_filename=f"{name}.csv",
        content_type="text/csv",
        size_bytes=10,
        checksum_sha256=checksum,
        status="ready",
        created_at=now,
        updated_at=now,
    )


@contextmanager
def _fake_connect(_settings=None):
    yield MagicMock(name="conn")


def _run_service(frame: pd.DataFrame, **request_overrides):
    """Run ``prepare_dataset`` with real cleaning and mocked I/O."""
    source = _dataset(SOURCE_ID, "raw", "b" * 64)
    processed = _dataset(PROCESSED_ID, "raw-processed", "a" * 64)
    saved: dict[str, pd.DataFrame] = {}

    def fake_save(df, path, format=None):
        saved["frame"] = df
        return Path(path)

    def fake_download(_id, destination, **_kwargs):
        path = Path(destination)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x\n", encoding="utf-8")
        return path

    request = DataAgentRequest(
        pipeline_run_id=str(uuid4()),
        request_id=str(uuid4()),
        source_dataset_id=str(SOURCE_ID),
        **request_overrides,
    )
    mocks: dict[str, MagicMock] = {}
    with ExitStack() as stack:
        stack.enter_context(patch("data_agent.service.connect", _fake_connect))
        patched = {
            "claim_or_get_completed": {"return_value": None},
            "get_dataset": {"return_value": source},
            "verify_dataset": {"return_value": source},
            "download_dataset": {"side_effect": fake_download},
            "load_dataframe": {"return_value": frame},
            "register_dataset": {"return_value": processed},
            "persist_success": {},
            "persist_failure": {},
            "save_dataframe": {"side_effect": fake_save},
        }
        for name, kwargs in patched.items():
            mocks[name] = stack.enter_context(
                patch(f"data_agent.service.{name}", **kwargs)
            )
        result = prepare_dataset(request)
    return result, mocks, saved


def test_service_breast_cancer_regression_succeeds_without_empty_column():
    result, mocks, saved = _run_service(_breast_cancer_like(rows=8))
    assert result.status == "SUCCEEDED"
    assert result.dataset_schema is not None
    assert result.dataset_schema.row_count == 8
    assert "Unnamed: 32" not in result.dataset_schema.column_names
    assert len(saved["frame"]) == 8
    assert result.lineage is not None
    assert result.lineage.source_dataset_id == str(SOURCE_ID)
    mocks["register_dataset"].assert_called_once()
    mocks["persist_success"].assert_called_once()
    mocks["persist_failure"].assert_not_called()


def test_service_required_column_is_not_auto_dropped():
    result, _, saved = _run_service(
        _breast_cancer_like(rows=4),
        cleaning=CleaningConfig(null_strategy="keep"),
        quality_gates=QualityGates(require_columns=["Unnamed: 32"]),
    )
    assert result.status == "SUCCEEDED"
    assert "Unnamed: 32" in saved["frame"].columns


def test_service_zero_rows_returns_structured_failure():
    frame = pd.DataFrame({"a": [1.0, None], "b": [None, 2.0]})
    result, mocks, _ = _run_service(frame)
    assert result.status == "FAILED"
    assert result.error is not None
    assert result.error.code == "EMPTY_PROCESSED_DATASET"
    assert result.error.retryable is False
    assert result.processed_dataset_id is None
    assert result.lineage is None
    assert result.error.details["source_rows"] == "2"
    assert result.error.details["processed_rows"] == "0"
    assert "drop_rows_with_nulls" in result.error.details["operations"]
    assert "a=1" in result.error.details["columns_with_most_nulls"]
    mocks["register_dataset"].assert_not_called()
    mocks["save_dataframe"].assert_not_called()
    mocks["persist_failure"].assert_called_once()
    mocks["persist_success"].assert_not_called()


def test_service_no_usable_columns_returns_structured_failure():
    frame = pd.DataFrame({"a": [None, None], "b": [None, None]})
    result, mocks, _ = _run_service(
        frame, cleaning=CleaningConfig(null_strategy="keep")
    )
    assert result.status == "FAILED"
    assert result.error is not None
    assert result.error.code == "NO_USABLE_COLUMNS"
    mocks["register_dataset"].assert_not_called()


def test_service_clean_dataset_unchanged():
    frame = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    result, _, saved = _run_service(frame)
    assert result.status == "SUCCEEDED"
    pd.testing.assert_frame_equal(saved["frame"], frame)


def test_service_dropped_required_column_fails():
    frame = pd.DataFrame({"a": [1, 2, 3, 4], "b": [5, 6, 7, 8]})
    result, mocks, _ = _run_service(
        frame,
        cleaning=CleaningConfig(drop_columns=["b"]),
        quality_gates=QualityGates(require_columns=["b"]),
    )
    assert result.status == "FAILED"
    assert result.error is not None
    assert result.error.code == "MISSING_REQUIRED_COLUMN"
    assert result.processed_dataset_id is None
    mocks["register_dataset"].assert_not_called()
