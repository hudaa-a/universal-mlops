"""Dataset management via FastAPI ``/api/v1/datasets`` only."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from services.api_client import ApiClient, ApiError
from services.mock_data import PREVIEW_LABEL, preview_datasets

DatasetStatus = Literal["pending", "ready", "failed"]
ALLOWED_UPLOAD_SUFFIXES = frozenset({".csv", ".parquet"})

_DATASETS_PATH = "/api/v1/datasets"


@dataclass(frozen=True)
class Dataset:
    """Dataset metadata as returned by the API."""

    id: str
    name: str
    format: str
    bucket: str
    object_key: str
    original_filename: str
    content_type: str
    size_bytes: int
    checksum_sha256: str
    status: str
    created_at: str | None = None
    updated_at: str | None = None


@dataclass
class DatasetListResult:
    items: list[Dataset]
    limit: int
    offset: int
    source: Literal["api", "preview"] = "api"
    preview_label: str | None = None


def validate_upload_filename(filename: str | None) -> str:
    """Validate upload basename against API-supported suffixes."""
    if filename is None or not str(filename).strip():
        raise ApiError("Upload file name is missing.")
    # Normalize Windows separators so basename works on Linux CI too.
    safe = Path(str(filename).replace("\\", "/")).name.strip()
    if not safe or safe in {".", ".."}:
        raise ApiError("Upload file name is invalid.")
    suffix = Path(safe).suffix.lower()
    if suffix not in ALLOWED_UPLOAD_SUFFIXES:
        raise ApiError(
            "Unsupported format: only .csv and .parquet files are accepted."
        )
    return safe


def dataset_from_payload(payload: Any) -> Dataset:
    """Parse a single DatasetResponse dict."""
    if not isinstance(payload, dict):
        raise ApiError("Unexpected dataset payload from API.")
    required = (
        "id",
        "name",
        "format",
        "bucket",
        "object_key",
        "original_filename",
        "content_type",
        "size_bytes",
        "checksum_sha256",
        "status",
    )
    missing = [key for key in required if key not in payload]
    if missing:
        raise ApiError("Incomplete dataset payload from API.")
    try:
        size_bytes = int(payload["size_bytes"])
    except (TypeError, ValueError) as exc:
        raise ApiError("Invalid dataset size from API.") from exc
    return Dataset(
        id=str(payload["id"]),
        name=str(payload["name"]),
        format=str(payload["format"]),
        bucket=str(payload["bucket"]),
        object_key=str(payload["object_key"]),
        original_filename=str(payload["original_filename"]),
        content_type=str(payload["content_type"]),
        size_bytes=size_bytes,
        checksum_sha256=str(payload["checksum_sha256"]),
        status=str(payload["status"]),
        created_at=_optional_str(payload.get("created_at")),
        updated_at=_optional_str(payload.get("updated_at")),
    )


def list_datasets(
    client: ApiClient,
    *,
    status: DatasetStatus | None = None,
    limit: int = 100,
    offset: int = 0,
) -> DatasetListResult:
    """GET /api/v1/datasets."""
    params: dict[str, Any] = {"limit": limit, "offset": offset}
    if status is not None:
        params["status"] = status
    payload = client.get(_DATASETS_PATH, params=params)
    if not isinstance(payload, dict):
        raise ApiError("Unexpected dataset list payload from API.")
    raw_items = payload.get("items")
    if not isinstance(raw_items, list):
        raise ApiError("Unexpected dataset list payload from API.")
    items = [dataset_from_payload(item) for item in raw_items]
    try:
        parsed_limit = int(payload.get("limit", limit))
        parsed_offset = int(payload.get("offset", offset))
    except (TypeError, ValueError):
        parsed_limit, parsed_offset = limit, offset
    return DatasetListResult(
        items=items,
        limit=parsed_limit,
        offset=parsed_offset,
        source="api",
    )


def list_datasets_preview() -> DatasetListResult:
    """Labelled preview fixtures for Datasets page demos."""
    raw = preview_datasets()
    items = [dataset_from_payload(item) for item in raw["items"]]
    return DatasetListResult(
        items=items,
        limit=int(raw.get("limit", 100)),
        offset=int(raw.get("offset", 0)),
        source="preview",
        preview_label=PREVIEW_LABEL,
    )


def get_dataset(client: ApiClient, dataset_id: str) -> Dataset:
    """GET /api/v1/datasets/{dataset_id}."""
    payload = client.get(f"{_DATASETS_PATH}/{dataset_id}")
    return dataset_from_payload(payload)


def upload_dataset(
    client: ApiClient,
    *,
    name: str,
    filename: str,
    content: bytes,
    content_type: str | None = None,
    bucket: str | None = None,
) -> Dataset:
    """POST /api/v1/datasets (multipart)."""
    cleaned_name = name.strip()
    if not cleaned_name:
        raise ApiError("Dataset name is required.")
    safe_name = validate_upload_filename(filename)
    if not content:
        raise ApiError("Upload file is empty.")

    form: dict[str, Any] = {"name": cleaned_name}
    if bucket is not None and str(bucket).strip():
        form["bucket"] = str(bucket).strip()

    mime = content_type or _guess_content_type(safe_name)
    files = {
        "file": (safe_name, content, mime),
    }
    payload = client.post_multipart(_DATASETS_PATH, data=form, files=files)
    return dataset_from_payload(payload)


def verify_dataset(client: ApiClient, dataset_id: str) -> Dataset:
    """POST /api/v1/datasets/{dataset_id}/verify."""
    payload = client.post(f"{_DATASETS_PATH}/{dataset_id}/verify")
    return dataset_from_payload(payload)


def download_dataset(
    client: ApiClient,
    dataset_id: str,
) -> tuple[bytes, str, str | None]:
    """GET /api/v1/datasets/{dataset_id}/download.

    Returns ``(content, filename, content_type)``.
    """
    content, filename, content_type = client.get_bytes(
        f"{_DATASETS_PATH}/{dataset_id}/download"
    )
    if not content:
        raise ApiError("Download returned an empty file.")
    safe_name = filename or f"dataset-{dataset_id}"
    return content, safe_name, content_type


def datasets_as_table_rows(items: list[Dataset]) -> list[dict[str, Any]]:
    """Flatten datasets for the shared data_table component."""
    rows: list[dict[str, Any]] = []
    for item in items:
        rows.append(
            {
                "id": item.id,
                "name": item.name,
                "status": item.status,
                "format": item.format,
                "size_bytes": item.size_bytes,
                "original_filename": item.original_filename,
                "bucket": item.bucket,
                "object_key": item.object_key,
                "checksum_sha256": item.checksum_sha256,
                "created_at": item.created_at or "—",
                "updated_at": item.updated_at or "—",
            }
        )
    return rows


def _optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _guess_content_type(filename: str) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix == ".csv":
        return "text/csv"
    if suffix == ".parquet":
        return "application/vnd.apache.parquet"
    return "application/octet-stream"
