"""Unit tests for Data Agent Phase 1 processing modules."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from contracts.data import CleaningConfig, QualityGates
from data_agent.cleaning import apply_cleaning
from data_agent.errors import (
    DataLoadError,
    InvalidCleaningConfigError,
    InvalidValueError,
    QualityGateFailure,
    UnsupportedFormatError,
)
from data_agent.fingerprint import DATA_AGENT_VERSION, compute_transform_hash
from data_agent.gates import evaluate_quality_gates, profile_and_evaluate
from data_agent.io import detect_format, load_dataframe, save_dataframe
from data_agent.profiling import build_dataset_schema, profile_dataframe


@pytest.fixture
def sample_frame() -> pd.DataFrame:
    """Four distinct rows; one null in ``age`` (no duplicate rows)."""
    return pd.DataFrame(
        {
            "age": [20, 30, 40, None],
            "city": ["Paris", "Lyon", "Nice", "Paris"],
            "score": [1.5, 2.5, 2.0, 3.0],
        }
    )


def test_detect_format_csv_and_parquet(tmp_path: Path):
    assert detect_format(tmp_path / "a.csv") == "csv"
    assert detect_format(tmp_path / "b.PARQUET") == "parquet"
    with pytest.raises(UnsupportedFormatError):
        detect_format(tmp_path / "x.json")


def test_csv_roundtrip(tmp_path: Path, sample_frame: pd.DataFrame):
    path = tmp_path / "sample.csv"
    save_dataframe(sample_frame, path)
    loaded = load_dataframe(path)
    assert list(loaded.columns) == ["age", "city", "score"]
    assert len(loaded) == 4


def test_parquet_roundtrip_real(tmp_path: Path, sample_frame: pd.DataFrame):
    path = tmp_path / "sample.parquet"
    save_dataframe(sample_frame, path, format="parquet")
    assert path.is_file() and path.stat().st_size > 0
    loaded = load_dataframe(path)
    assert loaded.shape == sample_frame.shape
    pd.testing.assert_frame_equal(
        loaded.reset_index(drop=True),
        sample_frame.reset_index(drop=True),
        check_dtype=False,
    )


def test_load_empty_file(tmp_path: Path):
    path = tmp_path / "empty.csv"
    path.write_text("", encoding="utf-8")
    with pytest.raises(DataLoadError, match="empty"):
        load_dataframe(path)


def test_load_malformed_csv(tmp_path: Path):
    path = tmp_path / "bad.csv"
    # Unclosed quote → pandas parser error
    path.write_text('a,b\n1,"unclosed\n', encoding="utf-8")
    with pytest.raises(DataLoadError):
        load_dataframe(path)


def test_load_malformed_parquet_bytes(tmp_path: Path):
    path = tmp_path / "fake.parquet"
    path.write_bytes(b"not-a-real-parquet-payload")
    with pytest.raises(DataLoadError):
        load_dataframe(path)


def test_load_missing_file(tmp_path: Path):
    with pytest.raises(DataLoadError, match="not found"):
        load_dataframe(tmp_path / "missing.csv")


def test_profile_nulls_and_duplicates(sample_frame: pd.DataFrame):
    profile = profile_dataframe(sample_frame)
    assert profile.dataset_schema.row_count == 4
    assert profile.column_count == 3
    assert profile.quality_report.missing["age"].count == 1
    assert profile.quality_report.missing["age"].fraction == pytest.approx(0.25)
    assert profile.quality_report.duplicates.count == 0


def test_profile_duplicate_rows():
    frame = pd.DataFrame({"a": [1, 1, 2], "b": ["x", "x", "y"]})
    profile = profile_dataframe(frame)
    assert profile.quality_report.duplicates.count == 1
    assert profile.quality_report.duplicates.fraction == pytest.approx(1 / 3)


def test_schema_generation(sample_frame: pd.DataFrame):
    schema = build_dataset_schema(sample_frame)
    names = schema.column_names
    assert names == ["age", "city", "score"]
    by_name = {col.name: col for col in schema.columns}
    assert by_name["age"].nullable is True
    assert by_name["city"].nullable is False
    assert by_name["score"].dtype == "float"


def test_clean_drop_duplicates(sample_frame: pd.DataFrame):
    frame = pd.concat([sample_frame, sample_frame.iloc[[1]]], ignore_index=True)
    assert len(frame) == 5
    cleaned = apply_cleaning(
        frame,
        CleaningConfig(drop_duplicates=True, null_strategy="keep"),
    )
    assert len(cleaned) == 4
    # Original untouched.
    assert len(frame) == 5


def test_clean_drop_columns(sample_frame: pd.DataFrame):
    cleaned = apply_cleaning(
        sample_frame,
        CleaningConfig(
            drop_columns=["city"],
            drop_duplicates=False,
            null_strategy="keep",
        ),
    )
    assert list(cleaned.columns) == ["age", "score"]
    assert "city" in sample_frame.columns


def test_clean_drop_columns_missing_raises(sample_frame: pd.DataFrame):
    with pytest.raises(InvalidCleaningConfigError, match="drop_columns"):
        apply_cleaning(
            sample_frame,
            CleaningConfig(drop_columns=["missing"]),
        )


def test_null_strategy_drop_rows(sample_frame: pd.DataFrame):
    cleaned = apply_cleaning(
        sample_frame,
        CleaningConfig(null_strategy="drop_rows", drop_duplicates=False),
    )
    assert len(cleaned) == 3
    assert cleaned["age"].isna().sum() == 0


def test_null_strategy_keep(sample_frame: pd.DataFrame):
    cleaned = apply_cleaning(
        sample_frame,
        CleaningConfig(null_strategy="keep", drop_duplicates=False),
    )
    assert cleaned["age"].isna().sum() == 1


def test_null_strategy_impute_mean():
    frame = pd.DataFrame({"a": [1.0, None, 3.0], "b": [10.0, 20.0, None]})
    cleaned = apply_cleaning(
        frame,
        CleaningConfig(null_strategy="impute_mean", drop_duplicates=False),
    )
    assert cleaned["a"].isna().sum() == 0
    assert cleaned["a"].iloc[1] == pytest.approx(2.0)


def test_null_strategy_impute_mean_rejects_non_numeric(sample_frame: pd.DataFrame):
    with pytest.raises(InvalidCleaningConfigError, match="impute_mean"):
        apply_cleaning(
            sample_frame,
            CleaningConfig(null_strategy="impute_mean", drop_duplicates=False),
        )


def test_null_strategy_impute_mode():
    frame = pd.DataFrame({"color": ["red", "blue", "red", None]})
    cleaned = apply_cleaning(
        frame,
        CleaningConfig(null_strategy="impute_mode", drop_duplicates=False),
    )
    assert cleaned["color"].isna().sum() == 0
    assert cleaned["color"].iloc[3] == "red"


def test_null_strategy_impute_mode_no_valid_mode():
    frame = pd.DataFrame({"color": [None, None]})
    with pytest.raises(InvalidCleaningConfigError, match="no valid mode"):
        apply_cleaning(
            frame,
            CleaningConfig(null_strategy="impute_mode", drop_duplicates=False),
        )


def test_dtype_override_float():
    frame = pd.DataFrame({"a": ["1", "2", "3"]})
    cleaned = apply_cleaning(
        frame,
        CleaningConfig(
            dtype_overrides={"a": "float"},
            null_strategy="keep",
            drop_duplicates=False,
        ),
    )
    assert pd.api.types.is_float_dtype(cleaned["a"])


def test_invalid_strategy_coerce():
    frame = pd.DataFrame({"a": ["1", "x", "3"]})
    cleaned = apply_cleaning(
        frame,
        CleaningConfig(
            dtype_overrides={"a": "float"},
            invalid_value_strategy="coerce",
            null_strategy="keep",
            drop_duplicates=False,
        ),
    )
    assert pd.isna(cleaned["a"].iloc[1])


def test_invalid_strategy_reject():
    frame = pd.DataFrame({"a": ["1", "x", "3"]})
    with pytest.raises(InvalidValueError):
        apply_cleaning(
            frame,
            CleaningConfig(
                dtype_overrides={"a": "float"},
                invalid_value_strategy="reject",
                null_strategy="keep",
                drop_duplicates=False,
            ),
        )


def test_quality_gate_pass(sample_frame: pd.DataFrame):
    cleaned = apply_cleaning(
        sample_frame,
        CleaningConfig(null_strategy="drop_rows", drop_duplicates=True),
    )
    schema, report = profile_and_evaluate(
        cleaned,
        QualityGates(
            require_columns=["age", "city"],
            max_null_fraction=0.0,
            max_duplicate_fraction=0.0,
            fail_on_schema_mismatch=True,
        ),
    )
    assert schema.row_count == 3  # null row dropped; no duplicates remain
    assert report.passed is True


def test_quality_gate_fail_null_fraction(sample_frame: pd.DataFrame):
    profile = profile_dataframe(sample_frame)
    report = evaluate_quality_gates(
        profile,
        QualityGates(max_null_fraction=0.1),
    )
    assert report.passed is False
    assert any(issue.code == "NULL_FRACTION_EXCEEDED" for issue in report.schema_issues)


def test_quality_gate_fail_require_columns(sample_frame: pd.DataFrame):
    profile = profile_dataframe(sample_frame)
    report = evaluate_quality_gates(
        profile,
        QualityGates(require_columns=["age", "missing_col"]),
    )
    assert report.passed is False
    assert any(issue.code == "MISSING_REQUIRED_COLUMN" for issue in report.schema_issues)


def test_quality_gate_fail_duplicates():
    frame = pd.DataFrame({"a": [1, 1, 1], "b": [2, 2, 2]})
    profile = profile_dataframe(frame)
    report = evaluate_quality_gates(
        profile,
        QualityGates(max_duplicate_fraction=0.1),
    )
    assert report.passed is False
    assert any(
        issue.code == "DUPLICATE_FRACTION_EXCEEDED" for issue in report.schema_issues
    )


def test_quality_gate_raise_on_failure(sample_frame: pd.DataFrame):
    profile = profile_dataframe(sample_frame)
    with pytest.raises(QualityGateFailure):
        evaluate_quality_gates(
            profile,
            QualityGates(max_null_fraction=0.0),
            raise_on_failure=True,
        )


def test_transform_hash_deterministic():
    cleaning_a = CleaningConfig(
        drop_duplicates=True,
        dtype_overrides={"b": "float", "a": "int"},
    )
    cleaning_b = CleaningConfig(
        drop_duplicates=True,
        dtype_overrides={"a": "int", "b": "float"},
    )
    gates = QualityGates(require_columns=["a"], max_null_fraction=0.2)
    hash_a = compute_transform_hash(
        cleaning=cleaning_a,
        quality_gates=gates,
        input_format="csv",
        output_format="parquet",
    )
    hash_b = compute_transform_hash(
        cleaning=cleaning_b,
        quality_gates=gates,
        input_format="csv",
        output_format="parquet",
    )
    assert hash_a == hash_b
    assert len(hash_a) == 64
    assert hash_a == hash_a.lower()


def test_transform_hash_changes_with_config():
    base = compute_transform_hash(
        cleaning=CleaningConfig(),
        quality_gates=QualityGates(),
        input_format="csv",
        output_format="csv",
    )
    other = compute_transform_hash(
        cleaning=CleaningConfig(drop_duplicates=False),
        quality_gates=QualityGates(),
        input_format="csv",
        output_format="csv",
    )
    assert base != other
    assert DATA_AGENT_VERSION == "1.1.0"


def test_transform_hash_changes_with_format():
    cleaning = CleaningConfig()
    gates = QualityGates()
    csv_hash = compute_transform_hash(
        cleaning=cleaning,
        quality_gates=gates,
        input_format="csv",
        output_format="csv",
    )
    parquet_hash = compute_transform_hash(
        cleaning=cleaning,
        quality_gates=gates,
        input_format="csv",
        output_format="parquet",
    )
    assert csv_hash != parquet_hash
