"""Unit tests for frontend.services.api_client (mocked HTTP)."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
import pytest

FRONTEND_ROOT = Path(__file__).resolve().parents[2] / "frontend"
if str(FRONTEND_ROOT) not in sys.path:
    sys.path.insert(0, str(FRONTEND_ROOT))

from config import FrontendSettings  # noqa: E402
from services.api_client import ApiClient, ApiError  # noqa: E402


def _settings(**overrides) -> FrontendSettings:
    values = {
        "api_base_url": "http://127.0.0.1:8000",
        "preview_mode": False,
        "api_timeout_seconds": 5.0,
        "api_connect_timeout_seconds": 2.0,
        "api_upload_timeout_seconds": 30.0,
    }
    values.update(overrides)
    return FrontendSettings(**values)


def _response(
    *,
    status_code: int = 200,
    json_body: object | None = None,
    text: str = "",
    content: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> httpx.Response:
    request = httpx.Request("GET", "http://127.0.0.1:8000/api/v1/health")
    if json_body is not None:
        return httpx.Response(
            status_code,
            json=json_body,
            request=request,
            headers=headers,
        )
    body = content if content is not None else text.encode("utf-8")
    return httpx.Response(
        status_code,
        content=body,
        request=request,
        headers=headers,
    )


def test_get_json_success():
    client = ApiClient(_settings())
    fake = MagicMock()
    fake.request.return_value = _response(json_body={"status": "ok"})
    with patch("services.api_client.httpx.Client") as ctor:
        ctor.return_value.__enter__.return_value = fake
        payload = client.get("/api/v1/health")
    assert payload == {"status": "ok"}
    fake.request.assert_called_once()


def test_connect_error_is_user_facing():
    client = ApiClient(_settings())
    fake = MagicMock()
    fake.request.side_effect = httpx.ConnectError("refused")
    with patch("services.api_client.httpx.Client") as ctor:
        ctor.return_value.__enter__.return_value = fake
        with pytest.raises(ApiError) as caught:
            client.get("/api/v1/datasets")
    assert "Cannot reach API" in caught.value.message
    assert "127.0.0.1:8000" in caught.value.message
    assert caught.value.status_code is None


def test_timeout_is_user_facing():
    client = ApiClient(_settings())
    fake = MagicMock()
    fake.request.side_effect = httpx.ReadTimeout("slow")
    with patch("services.api_client.httpx.Client") as ctor:
        ctor.return_value.__enter__.return_value = fake
        with pytest.raises(ApiError) as caught:
            client.get("/api/v1/datasets")
    assert "timeout" in caught.value.message.lower()


def test_api_error_body_message_preferred():
    client = ApiClient(_settings())
    fake = MagicMock()
    fake.request.return_value = _response(
        status_code=404,
        json_body={
            "error": "not_found",
            "message": "Aucun dataset pour l'identifiant x.",
        },
    )
    with patch("services.api_client.httpx.Client") as ctor:
        ctor.return_value.__enter__.return_value = fake
        with pytest.raises(ApiError) as caught:
            client.get("/api/v1/datasets/x")
    assert caught.value.status_code == 404
    assert caught.value.error_code == "not_found"
    assert caught.value.message == "Aucun dataset pour l'identifiant x."


def test_api_error_nested_http_exception_detail():
    """Decide endpoint returns FastAPI detail={error, message}."""
    client = ApiClient(_settings())
    fake = MagicMock()
    fake.request.return_value = _response(
        status_code=401,
        json_body={
            "detail": {
                "error": "unauthorized",
                "message": "Invalid or missing approval API key.",
            }
        },
    )
    with patch("services.api_client.httpx.Client") as ctor:
        ctor.return_value.__enter__.return_value = fake
        with pytest.raises(ApiError) as caught:
            client.post(
                "/api/v1/approvals/x/decide",
                json={"approved": True, "approver": "a"},
            )
    assert caught.value.status_code == 401
    assert caught.value.error_code == "unauthorized"
    assert "approval API key" in caught.value.message


def test_post_multipart_sends_files():
    client = ApiClient(_settings())
    fake = MagicMock()
    fake.request.return_value = _response(
        status_code=201,
        json_body={
            "id": "1",
            "name": "demo",
            "format": "csv",
            "bucket": "datasets",
            "object_key": "datasets/1/a.csv",
            "original_filename": "a.csv",
            "content_type": "text/csv",
            "size_bytes": 3,
            "checksum_sha256": "a" * 64,
            "status": "ready",
        },
    )
    with patch("services.api_client.httpx.Client") as ctor:
        ctor.return_value.__enter__.return_value = fake
        payload = client.post_multipart(
            "/api/v1/datasets",
            data={"name": "demo"},
            files={"file": ("a.csv", b"a,b\n", "text/csv")},
        )
    assert payload["id"] == "1"
    kwargs = fake.request.call_args.kwargs
    assert kwargs["data"]["name"] == "demo"
    assert "file" in kwargs["files"]


def test_get_bytes_reads_filename_header():
    client = ApiClient(_settings())
    fake = MagicMock()
    fake.get.return_value = _response(
        status_code=200,
        content=b"id,value\n1,a\n",
        headers={
            "content-type": "text/csv",
            "content-disposition": 'attachment; filename="sample.csv"',
        },
    )
    with patch("services.api_client.httpx.Client") as ctor:
        ctor.return_value.__enter__.return_value = fake
        content, filename, content_type = client.get_bytes(
            "/api/v1/datasets/1/download"
        )
    assert content.startswith(b"id,value")
    assert filename == "sample.csv"
    assert content_type == "text/csv"


def test_get_bytes_http_error():
    client = ApiClient(_settings())
    fake = MagicMock()
    fake.get.return_value = _response(
        status_code=500,
        json_body={
            "error": "internal_error",
            "message": "Téléchargement impossible.",
        },
    )
    with patch("services.api_client.httpx.Client") as ctor:
        ctor.return_value.__enter__.return_value = fake
        with pytest.raises(ApiError) as caught:
            client.get_bytes("/api/v1/datasets/1/download")
    assert caught.value.status_code == 500
    assert "Téléchargement" in caught.value.message
