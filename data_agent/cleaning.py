"""Apply CleaningConfig to a pandas DataFrame (copy-on-write)."""

from __future__ import annotations

from typing import Any

import pandas as pd

from contracts.data import CleaningConfig
from data_agent.errors import InvalidCleaningConfigError, InvalidValueError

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

    raise InvalidCleaningConfigError(
        f"Unsupported null_strategy: {strategy!r}."
    )


def apply_cleaning(
    frame: pd.DataFrame,
    config: CleaningConfig | None = None,
) -> pd.DataFrame:
    """Return a cleaned copy of ``frame`` according to ``CleaningConfig``.

    The input DataFrame is never modified in place.

    Processing order
    ----------------
    1. Validate ``drop_columns`` / ``dtype_overrides`` column names.
    2. Drop requested columns.
    3. Apply dtype overrides (honouring ``invalid_value_strategy``).
    4. Apply ``null_strategy``.
    5. Drop duplicate rows when configured.
    """
    if not isinstance(frame, pd.DataFrame):
        raise InvalidCleaningConfigError("cleaning expects a pandas DataFrame.")

    cfg = config if config is not None else CleaningConfig()
    working = frame.copy()

    if cfg.drop_columns:
        _validate_columns_exist(
            working,
            cfg.drop_columns,
            context="drop_columns",
        )
        working = working.drop(columns=list(cfg.drop_columns))

    if working.shape[1] == 0:
        raise InvalidCleaningConfigError(
            "Cleaning removed all columns; at least one column must remain."
        )

    working = _apply_dtype_overrides(
        working,
        cfg.dtype_overrides,
        invalid_value_strategy=cfg.invalid_value_strategy,
    )
    working = _apply_null_strategy(working, cfg.null_strategy)

    if cfg.drop_duplicates:
        working = working.drop_duplicates(keep="first").reset_index(drop=True)

    return working
