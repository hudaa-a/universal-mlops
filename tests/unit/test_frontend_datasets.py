"""Unit tests for frontend.services.datasets (mocked ApiClient)."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

FRONTEND_ROOT = Path(__file__).resolve().parents[2] / "frontend"
if str(FRONTEND_ROOT) not in sys.path:
    sys.path.insert(0, str(FRONTEND_ROOT))

from services.api_client import ApiError  # noqa: E402
from services.datasets import (  # noqa: E402
    dataset_from_payload,
    datasets_as_table_rows,
    download_dataset,
    list_datasets,
    upload_dataset,
    validate_upload_filename,
    verify_dataset,
)


def _dataset_payload(**overrides):
    values = {
        "id": "11111111-1111-1111-1111-111111111111",
        "name": "demo",
        "format": "csv",
        "bucket": "datasets",
        "object_key": "datasets/abc/sample.csv",
        "original_filename": "sample.csv",
        "content_type": "text/csv",
        "size_bytes": 12,
        "checksum_sha256": "c" * 64,
        "status": "ready",
        "created_at": "2026-03-10T12:00:00+00:00",
        "updated_at": "2026-03-10T12:00:00+00:00",
    }
    values.update(overrides)
    return values


def test_validate_upload_filename_accepts_csv_and_parquet():
    assert validate_upload_filename("data.csv") == "data.csv"
    assert validate_upload_filename(r"C:\\tmp\\feat.parquet") == "feat.parquet"


def test_validate_upload_filename_rejects_invalid():
    with pytest.raises(ApiError, match="Unsupported format"):
        validate_upload_filename("model.pkl")
    with pytest.raises(ApiError, match="missing"):
        validate_upload_filename("")


def test_list_datasets_empty():
    client = MagicMock()
    client.get.return_value = {"items": [], "limit": 100, "offset": 0}
    result = list_datasets(client)
    assert result.items == []
    assert result.limit == 100
    client.get.assert_called_once_with(
        "/api/v1/datasets",
        params={"limit": 100, "offset": 0},
    )


def test_list_datasets_parses_items_and_status_filter():
    client = MagicMock()
    client.get.return_value = {
        "items": [_dataset_payload()],
        "limit": 50,
        "offset": 0,
    }
    result = list_datasets(client, status="ready", limit=50)
    assert len(result.items) == 1
    assert result.items[0].name == "demo"
    assert result.items[0].status == "ready"
    client.get.assert_called_once_with(
        "/api/v1/datasets",
        params={"limit": 50, "offset": 0, "status": "ready"},
    )


def test_list_datasets_api_unavailable():
    client = MagicMock()
    client.get.side_effect = ApiError(
        "Cannot reach API at http://127.0.0.1:8000."
    )
    with pytest.raises(ApiError, match="Cannot reach API"):
        list_datasets(client)


def test_upload_dataset_success():
    client = MagicMock()
    client.post_multipart.return_value = _dataset_payload(status="ready")
    created = upload_dataset(
        client,
        name=" demo ",
        filename="sample.csv",
        content=b"id,value\n1,a\n",
        content_type="text/csv",
    )
    assert created.id.endswith("1111")
    assert created.status == "ready"
    kwargs = client.post_multipart.call_args.kwargs
    assert kwargs["data"]["name"] == "demo"
    assert kwargs["files"]["file"][0] == "sample.csv"


def test_upload_dataset_invalid_file():
    client = MagicMock()
    with pytest.raises(ApiError, match="Unsupported format"):
        upload_dataset(
            client,
            name="bad",
            filename="notes.txt",
            content=b"hello",
        )
    client.post_multipart.assert_not_called()


def test_upload_dataset_empty_file():
    client = MagicMock()
    with pytest.raises(ApiError, match="empty"):
        upload_dataset(
            client,
            name="bad",
            filename="empty.csv",
            content=b"",
        )


def test_verify_dataset_success():
    client = MagicMock()
    client.post.return_value = _dataset_payload(status="ready")
    verified = verify_dataset(client, "11111111-1111-1111-1111-111111111111")
    assert verified.status == "ready"
    client.post.assert_called_once_with(
        "/api/v1/datasets/11111111-1111-1111-1111-111111111111/verify"
    )


def test_download_dataset_success():
    client = MagicMock()
    client.get_bytes.return_value = (
        b"id,value\n1,a\n",
        "sample.csv",
        "text/csv",
    )
    content, filename, content_type = download_dataset(
        client, "11111111-1111-1111-1111-111111111111"
    )
    assert content.startswith(b"id,value")
    assert filename == "sample.csv"
    assert content_type == "text/csv"


def test_download_dataset_failure():
    client = MagicMock()
    client.get_bytes.side_effect = ApiError(
        "Téléchargement impossible.",
        status_code=500,
        error_code="internal_error",
    )
    with pytest.raises(ApiError, match="Téléchargement"):
        download_dataset(client, "11111111-1111-1111-1111-111111111111")


def test_download_dataset_empty_payload():
    client = MagicMock()
    client.get_bytes.return_value = (b"", "sample.csv", "text/csv")
    with pytest.raises(ApiError, match="empty"):
        download_dataset(client, "11111111-1111-1111-1111-111111111111")


def test_datasets_as_table_rows():
    dataset = dataset_from_payload(_dataset_payload())
    rows = datasets_as_table_rows([dataset])
    assert rows[0]["name"] == "demo"
    assert rows[0]["status"] == "ready"
    assert "checksum_sha256" in rows[0]
