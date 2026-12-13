"""Shared field validators for agent pipeline contracts."""

from __future__ import annotations

import math
import re
from urllib.parse import urlparse
from uuid import UUID

_CHECKSUM_RE = re.compile(r"^[0-9a-f]{64}$")
_REJECTED_URI_SCHEMES = frozenset(
    {
        "s3",
        "s3a",
        "s3n",
        "minio",
        "file",
        "http",
        "https",
        "ftp",
        "gs",
        "wasb",
        "abfs",
    }
)


def parse_dataset_uuid(value: str) -> str:
    """Validate and normalize a dataset UUID string."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("dataset id must be a non-empty UUID string.")
    try:
        return str(UUID(value.strip()))
    except ValueError as exc:
        raise ValueError("dataset id must be a valid UUID.") from exc


def parse_checksum_sha256(value: str) -> str:
    """Validate a lowercase 64-hex SHA-256 digest."""
    if not isinstance(value, str):
        raise ValueError("checksum_sha256 must be a string.")
    cleaned = value.strip().lower()
    if not _CHECKSUM_RE.fullmatch(cleaned):
        raise ValueError(
            "checksum must be 64 lowercase hexadecimal characters."
        )
    return cleaned


def parse_runs_model_uri(value: str) -> str:
    """Validate ``runs:/<run_id>/<artifact_path>`` (Tracking Server proxy).

    Mirrors the repository rule used by Model Registry sources: direct
    storage schemes (``s3://``, ``minio://``, …) are rejected.
    """
    if not isinstance(value, str):
        raise ValueError("model_uri must be a string.")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError("model_uri is required.")

    parsed = urlparse(cleaned)
    scheme = (parsed.scheme or "").lower()
    if scheme in _REJECTED_URI_SCHEMES:
        raise ValueError(
            "model_uri rejected: direct storage schemes are not allowed; "
            "use runs:/<run_id>/<artifact_path>."
        )
    if scheme != "runs":
        raise ValueError(
            "model_uri must use the runs:/ scheme "
            "(runs:/<run_id>/<artifact_path>)."
        )

    if parsed.netloc:
        remainder = f"{parsed.netloc}{parsed.path or ''}"
    else:
        remainder = (parsed.path or "").lstrip("/")

    if not remainder or "/" not in remainder:
        raise ValueError(
            "model_uri invalid: expected runs:/<run_id>/<artifact_path>."
        )
    run_id, artifact_path = remainder.split("/", 1)
    if not run_id.strip() or not artifact_path.strip():
        raise ValueError(
            "model_uri invalid: expected runs:/<run_id>/<artifact_path>."
        )
    return f"runs:/{run_id.strip()}/{artifact_path.strip()}"


def require_finite_number(value: float, *, field_name: str = "value") -> float:
    """Reject NaN and ±infinity for metric / observed numeric fields."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a finite number.")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{field_name} must be finite (NaN/inf rejected).")
    return number


def require_finite_metrics(metrics: dict[str, float]) -> dict[str, float]:
    """Validate every metric value is a finite float."""
    cleaned: dict[str, float] = {}
    for key, raw in metrics.items():
        name = str(key).strip()
        if not name:
            raise ValueError("metric names must be non-empty.")
        cleaned[name] = require_finite_number(raw, field_name=f"metrics[{name}]")
    return cleaned
