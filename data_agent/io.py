"""Load and save tabular datasets (CSV / Parquet) via pandas."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import pandas as pd

from data_agent.errors import DataLoadError, DataSaveError, UnsupportedFormatError

SupportedFormat = Literal["csv", "parquet"]
_SUPPORTED_SUFFIXES = {
    ".csv": "csv",
    ".parquet": "parquet",
}


def detect_format(path: str | Path) -> SupportedFormat:
    """Detect tabular format from the file suffix."""
    suffix = Path(path).suffix.lower()
    fmt = _SUPPORTED_SUFFIXES.get(suffix)
    if fmt is None:
        raise UnsupportedFormatError(
            f"Unsupported format for {Path(path).name!r}: "
            "only .csv and .parquet are accepted."
        )
    return fmt  # type: ignore[return-value]


def load_dataframe(
    path: str | Path,
    *,
    format: SupportedFormat | None = None,
) -> pd.DataFrame:
    """Load a CSV or Parquet file into a pandas DataFrame.

    Raises
    ------
    UnsupportedFormatError
        When the format is not csv/parquet.
    DataLoadError
        When the file is missing, empty, or malformed.
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise DataLoadError(f"File not found: {file_path}.")

    fmt = format if format is not None else detect_format(file_path)
    if fmt not in {"csv", "parquet"}:
        raise UnsupportedFormatError(
            f"Unsupported format {fmt!r}: only csv and parquet are accepted."
        )

    if file_path.stat().st_size == 0:
        raise DataLoadError(f"File is empty: {file_path}.")

    try:
        if fmt == "csv":
            frame = pd.read_csv(file_path)
        else:
            frame = pd.read_parquet(file_path)
    except UnsupportedFormatError:
        raise
    except Exception as exc:
        raise DataLoadError(
            f"Failed to load {fmt} file {file_path.name!r}: {exc}"
        ) from exc

    if not isinstance(frame, pd.DataFrame):
        raise DataLoadError(
            f"Loader did not return a DataFrame for {file_path.name!r}."
        )
    if frame.shape[1] == 0:
        raise DataLoadError(
            f"Loaded file has no columns: {file_path.name!r}."
        )
    return frame


def save_dataframe(
    frame: pd.DataFrame,
    path: str | Path,
    *,
    format: SupportedFormat | None = None,
) -> Path:
    """Persist a DataFrame as CSV or Parquet.

    Parent directories are created when missing. Returns the destination path.
    """
    if not isinstance(frame, pd.DataFrame):
        raise DataSaveError("save_dataframe expects a pandas DataFrame.")
    if frame.shape[1] == 0:
        raise DataSaveError("Refusing to save a DataFrame with no columns.")

    destination = Path(path)
    fmt = format if format is not None else detect_format(destination)
    if fmt not in {"csv", "parquet"}:
        raise UnsupportedFormatError(
            f"Unsupported format {fmt!r}: only csv and parquet are accepted."
        )

    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        if fmt == "csv":
            frame.to_csv(destination, index=False)
        else:
            frame.to_parquet(destination, index=False)
    except Exception as exc:
        raise DataSaveError(
            f"Failed to save {fmt} file {destination.name!r}: {exc}"
        ) from exc
    return destination
