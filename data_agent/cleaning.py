"""Apply CleaningConfig to a pandas DataFrame (copy-on-write)."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from contracts.data import CleaningConfig
from data_agent.errors import InvalidCleaningConfigError, InvalidValueError
from data_agent.profiling import is_continuous_numeric


@dataclass(frozen=True)
class CleaningOperation:
    """One cleaning step that changed the data (for traceability/logging)."""

    name: str
    detail: str

    def __str__(self) -> str:
        return f"{self.name}: {self.detail}"

_DTYPE_ALIASES: dict[str, Any] = {
    "int": "Int64",
    "int64": "Int64",
    "integer": "Int64",
    "float": "Float64",
    "float64": "Float64",
    "bool": "boolean",
    "boolean": "boolean",
    "string": "string",
    "str": "string",
    "object": "object",
    "category": "category",
    "datetime": "datetime64[ns]",
    "datetime64": "datetime64[ns]",
    "datetime64[ns]": "datetime64[ns]",
}


def _resolve_dtype(name: str) -> Any:
    key = name.strip().lower()
    if key in _DTYPE_ALIASES:
        return _DTYPE_ALIASES[key]
    return name.strip()


def _validate_columns_exist(
    frame: pd.DataFrame,
    columns: list[str],
    *,
    context: str,
) -> None:
    missing = [col for col in columns if col not in frame.columns]
    if missing:
        raise InvalidCleaningConfigError(
            f"{context}: columns not found: {missing}."
        )


def _apply_dtype_overrides(
    frame: pd.DataFrame,
    overrides: dict[str, str],
    *,
    invalid_value_strategy: str,
) -> pd.DataFrame:
    if not overrides:
        return frame

    _validate_columns_exist(
        frame,
        list(overrides.keys()),
        context="dtype_overrides",
    )
    result = frame.copy()
    for column, dtype_name in overrides.items():
        target = _resolve_dtype(dtype_name)
        series = result[column]
        try:
            converted = _convert_series(
                series,
                target,
                invalid_value_strategy=invalid_value_strategy,
                column=column,
            )
        except InvalidValueError:
            raise
        except Exception as exc:
            if invalid_value_strategy == "reject":
                raise InvalidValueError(
                    f"Failed to convert column {column!r} to {dtype_name!r}: {exc}"
                ) from exc
            raise InvalidCleaningConfigError(
                f"dtype_overrides: cannot convert column {column!r} "
                f"to {dtype_name!r}: {exc}"
            ) from exc
        result[column] = converted
    return result


def _convert_series(
    series: pd.Series,
    target: Any,
    *,
    invalid_value_strategy: str,
    column: str,
) -> pd.Series:
    target_name = str(target).lower()

    if target_name in {"int64", "int"} or target == "Int64":
        numeric = pd.to_numeric(series, errors="coerce")
        failed = series.notna() & numeric.isna()
        if invalid_value_strategy == "reject" and bool(failed.any()):
            raise InvalidValueError(
                f"Column {column!r}: {int(failed.sum())} value(s) cannot "
                "convert to integer."
            )
        if invalid_value_strategy == "null" or invalid_value_strategy == "coerce":
            return numeric.astype("Int64")
        return numeric.astype("Int64")

    if target_name in {"float64", "float"} or target == "Float64":
        numeric = pd.to_numeric(series, errors="coerce")
        failed = series.notna() & numeric.isna()
        if invalid_value_strategy == "reject" and bool(failed.any()):
            raise InvalidValueError(
                f"Column {column!r}: {int(failed.sum())} value(s) cannot "
                "convert to float."
            )
        return numeric.astype("Float64")

    if target_name in {"boolean", "bool"} or target == "boolean":
        if invalid_value_strategy == "reject":
            try:
                return series.astype("boolean")
            except Exception as exc:
                raise InvalidValueError(
                    f"Column {column!r}: boolean conversion failed: {exc}"
                ) from exc
        # coerce/null: map common tokens, others → NA
        lowered = series.map(
            lambda value: _coerce_bool(value),
            na_action="ignore",
        )
        return lowered.astype("boolean")

    if target_name in {"string", "str"} or target == "string":
        return series.astype("string")

    if "datetime" in target_name:
        converted = pd.to_datetime(series, errors="coerce")
        failed = series.notna() & converted.isna()
        if invalid_value_strategy == "reject" and bool(failed.any()):
            raise InvalidValueError(
                f"Column {column!r}: {int(failed.sum())} value(s) cannot "
                "convert to datetime."
            )
        return converted

    # Generic pandas dtype
    if invalid_value_strategy == "reject":
        try:
            return series.astype(target)
        except Exception as exc:
            raise InvalidValueError(
                f"Column {column!r}: conversion to {target!r} failed: {exc}"
            ) from exc
    try:
        return series.astype(target)
    except Exception:
        # Fall back to object stringification only when coerce/null.
        return series


def _coerce_bool(value: Any) -> bool | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "t", "yes", "y"}:
        return True
    if text in {"0", "false", "f", "no", "n"}:
        return False
    return None


def _apply_null_strategy(frame: pd.DataFrame, strategy: str) -> pd.DataFrame:
    if strategy == "keep":
        return frame
    if strategy == "drop_rows":
        return frame.dropna(axis=0, how="any").reset_index(drop=True)

    result = frame.copy()
    if strategy == "impute_mean":
        non_numeric = [
            str(column)
            for column in result.columns
            if not pd.api.types.is_numeric_dtype(result[column].dtype)
        ]
        if non_numeric:
            raise InvalidCleaningConfigError(
                "impute_mean requires all columns to be numeric; "
                f"non-numeric columns: {non_numeric}."
            )
        for column in result.columns:
            series = result[column]
            if bool(series.isna().any()):
                mean_value = series.mean(skipna=True)
                if pd.isna(mean_value):
                    raise InvalidCleaningConfigError(
                        f"impute_mean: column {column!r} has no valid mean."
                    )
                result[column] = series.fillna(mean_value)
        return result

    if strategy == "impute_mode":
        for column in result.columns:
            series = result[column]
            if not bool(series.isna().any()):
                continue
            modes = series.mode(dropna=True)
            if modes.empty:
                raise InvalidCleaningConfigError(
                    f"impute_mode: column {column!r} has no valid mode."
                )
            result[column] = series.fillna(modes.iloc[0])
        return result

    if strategy == "impute_median":
        # Numeric columns: median. Other columns: mode, or an explicit
        # missing token when the column has no observed value.
        for column in result.columns:
            series = result[column]
            if not bool(series.isna().any()):
                continue
            if is_continuous_numeric(series):
                median_value = series.median(skipna=True)
                if pd.isna(median_value):
                    raise InvalidCleaningConfigError(
                        f"impute_median: column {column!r} has no valid median."
                    )
                result[column] = series.fillna(median_value)
                continue
            modes = series.mode(dropna=True)
            fill = modes.iloc[0] if not modes.empty else "missing"
            result[column] = series.fillna(fill)
        return result

    raise InvalidCleaningConfigError(
        f"Unsupported null_strategy: {strategy!r}."
    )


def _non_finite_mask(series: pd.Series) -> np.ndarray:
    numeric = pd.to_numeric(series, errors="coerce")
    values = numeric.to_numpy(dtype=float, na_value=np.nan)
    return np.isinf(values)


def _replace_non_finite(
    frame: pd.DataFrame,
    *,
    strategy: str,
    operations: list[CleaningOperation],
) -> pd.DataFrame:
    """Turn ±inf into missing, or reject them, before the null strategy.

    ``coerce`` and ``null`` both replace non-finite numbers with missing
    values so later imputation or row-dropping can handle them. ``reject``
    raises. Finite extreme values are left untouched.
    """
    offenders: list[tuple[Any, int, np.ndarray]] = []
    for column in frame.columns:
        series = frame[column]
        if not is_continuous_numeric(series):
            continue
        mask = _non_finite_mask(series)
        count = int(mask.sum())
        if count:
            offenders.append((column, count, mask))
    if not offenders:
        return frame
    if strategy == "reject":
        detail = ", ".join(f"{column}={count}" for column, count, _ in offenders)
        raise InvalidValueError(
            f"Non-finite numeric values are not allowed ({detail})."
        )
    result = frame.copy()
    for column, _count, mask in offenders:
        numeric = pd.to_numeric(result[column], errors="coerce")
        result[column] = numeric.mask(mask, np.nan)
    operations.append(
        CleaningOperation(
            "replace_non_finite",
            ", ".join(f"{column}={count}" for column, count, _ in offenders),
        )
    )
    return result


def _drop_empty_columns(
    frame: pd.DataFrame,
    *,
    protected: set[str],
    operations: list[CleaningOperation],
) -> pd.DataFrame:
    """Drop columns whose every value is missing (e.g. a trailing CSV comma).

    Such a column carries no information, and under ``drop_rows`` it would
    delete every row. Columns in ``protected`` (required by quality gates or
    explicitly targeted by ``dtype_overrides``) are kept. Nothing is dropped
    when the frame has no rows or when every column is empty, so the caller's
    post-cleaning validation reports the problem instead.
    """
    if len(frame) == 0:
        return frame
    empty = [
        column
        for column in frame.columns
        if str(column) not in protected and bool(frame[column].isna().all())
    ]
    if not empty or len(empty) == frame.shape[1]:
        return frame
    operations.append(
        CleaningOperation(
            "drop_empty_columns", ", ".join(str(column) for column in empty)
        )
    )
    return frame.drop(columns=empty)


def apply_cleaning(
    frame: pd.DataFrame,
    config: CleaningConfig | None = None,
    *,
    protected_columns: Iterable[str] = (),
    operations: list[CleaningOperation] | None = None,
) -> pd.DataFrame:
    """Return a cleaned copy of ``frame`` according to ``CleaningConfig``.

    The input DataFrame is never modified in place.

    Processing order
    ----------------
    1. Validate ``drop_columns`` / ``dtype_overrides`` column names.
    2. Drop requested columns.
    3. Drop entirely empty columns (except ``protected_columns`` and columns
       named in ``dtype_overrides``).
    4. Apply dtype overrides (honouring ``invalid_value_strategy``).
    5. Replace ±inf according to ``invalid_value_strategy`` (constant columns
       and statistical outliers are kept).
    6. Apply ``null_strategy``.
    7. Drop duplicate rows when configured.

    ``operations`` is an optional list that receives one
    ``CleaningOperation`` per step that changed the data.
    """
    if not isinstance(frame, pd.DataFrame):
        raise InvalidCleaningConfigError("cleaning expects a pandas DataFrame.")

    cfg = config if config is not None else CleaningConfig()
    ops: list[CleaningOperation] = operations if operations is not None else []
    working = frame.copy()

    if cfg.drop_columns:
        _validate_columns_exist(
            working,
            cfg.drop_columns,
            context="drop_columns",
        )
        working = working.drop(columns=list(cfg.drop_columns))
        ops.append(CleaningOperation("drop_columns", ", ".join(cfg.drop_columns)))

    if working.shape[1] == 0:
        raise InvalidCleaningConfigError(
            "Cleaning removed all columns; at least one column must remain."
        )

    working = _drop_empty_columns(
        working,
        protected={str(name) for name in protected_columns}
        | set(cfg.dtype_overrides),
        operations=ops,
    )

    working = _apply_dtype_overrides(
        working,
        cfg.dtype_overrides,
        invalid_value_strategy=cfg.invalid_value_strategy,
    )
    working = _replace_non_finite(
        working,
        strategy=cfg.invalid_value_strategy,
        operations=ops,
    )
    if cfg.dtype_overrides:
        ops.append(
            CleaningOperation(
                "dtype_overrides",
                ", ".join(f"{k}->{v}" for k, v in cfg.dtype_overrides.items()),
            )
        )

    rows_before = len(working)
    nulls_before = int(working.isna().sum().sum())
    working = _apply_null_strategy(working, cfg.null_strategy)
    if cfg.null_strategy == "drop_rows":
        if len(working) < rows_before:
            ops.append(
                CleaningOperation(
                    "drop_rows_with_nulls",
                    f"{rows_before - len(working)} row(s) removed",
                )
            )
    elif cfg.null_strategy != "keep":
        filled = nulls_before - int(working.isna().sum().sum())
        if filled > 0:
            ops.append(
                CleaningOperation(cfg.null_strategy, f"{filled} cell(s) filled")
            )

    if cfg.drop_duplicates:
        rows_before = len(working)
        working = working.drop_duplicates(keep="first").reset_index(drop=True)
        if len(working) < rows_before:
            ops.append(
                CleaningOperation(
                    "drop_duplicates",
                    f"{rows_before - len(working)} row(s) removed",
                )
            )

    return working
