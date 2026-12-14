"""Thin HTTP client for the Universal MLOps FastAPI backend."""

from __future__ import annotations

import json
from typing import Any
from urllib.parse import unquote

import httpx

from config import FrontendSettings, get_settings


class ApiError(Exception):
    """Raised when an API call fails after transport succeeds or fails."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        error_code: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_code = error_code


class ApiClient:
    """HTTP adapter — talks only to FastAPI, never to PG/MinIO/MLflow."""

    def __init__(self, settings: FrontendSettings | None = None) -> None:
        self.settings = settings or get_settings()

    @property
    def base_url(self) -> str:
        return self.settings.api_base_url

    def _url(self, path: str) -> str:
        if not path.startswith("/"):
            path = f"/{path}"
        return f"{self.base_url}{path}"

    def _timeout(self, *, upload: bool = False) -> httpx.Timeout:
        read_write = (
            self.settings.api_upload_timeout_seconds
            if upload
            else self.settings.api_timeout_seconds
        )
        return httpx.Timeout(
            connect=self.settings.api_connect_timeout_seconds,
            read=read_write,
            write=read_write,
            pool=self.settings.api_connect_timeout_seconds,
        )

    def request(
        self,
        method: str,
        path: str,
        *,
        json: dict[str, Any] | list[Any] | None = None,
        params: dict[str, Any] | None = None,
        data: dict[str, Any] | None = None,
        files: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        accept_statuses: set[int] | None = None,
        upload: bool = False,
    ) -> Any:
        accepted = accept_statuses or set()
        try:
            with httpx.Client(timeout=self._timeout(upload=upload)) as client:
                response = client.request(
                    method,
                    self._url(path),
                    json=json,
                    params=params,
                    data=data,
                    files=files,
                    headers=headers,
                )
        except httpx.TimeoutException as exc:
            limit = (
                self.settings.api_upload_timeout_seconds
                if upload
                else self.settings.api_timeout_seconds
            )
            raise ApiError(
                f"API timeout after {limit:.0f}s ({self.base_url})."
            ) from exc
        except httpx.ConnectError as exc:
            raise ApiError(
                f"Cannot reach API at {self.base_url}. "
                "Start the FastAPI server or update UNIVERSAL_MLOPS_API_BASE_URL."
            ) from exc
        except httpx.HTTPError as exc:
            raise ApiError("HTTP error talking to the API.") from exc

        if response.status_code >= 400 and response.status_code not in accepted:
            raise self._error_from_response(response)

        if response.status_code == 204 or not response.content:
            return None
        content_type = response.headers.get("content-type", "")
        if "application/json" in content_type or response.content[:1] in (b"{", b"["):
            try:
                return response.json()
            except json.JSONDecodeError as exc:
                raise ApiError(
                    "API returned invalid JSON.",
                    status_code=response.status_code,
                ) from exc
        return response.content

    def get(
        self,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        accept_statuses: set[int] | None = None,
    ) -> Any:
        return self.request(
            "GET",
            path,
            params=params,
            accept_statuses=accept_statuses,
        )

    def post(
        self,
        path: str,
        *,
        json: dict[str, Any] | list[Any] | None = None,
        headers: dict[str, str] | None = None,
        accept_statuses: set[int] | None = None,
    ) -> Any:
        return self.request(
            "POST",
            path,
            json=json,
            headers=headers,
            accept_statuses=accept_statuses,
        )

    def post_multipart(
        self,
        path: str,
        *,
        data: dict[str, Any],
        files: dict[str, Any],
        accept_statuses: set[int] | None = None,
    ) -> Any:
        """POST multipart/form-data (dataset uploads, etc.)."""
        return self.request(
            "POST",
            path,
            data=data,
            files=files,
            accept_statuses=accept_statuses,
            upload=True,
        )

    def get_bytes(
        self,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        accept_statuses: set[int] | None = None,
    ) -> tuple[bytes, str | None, str | None]:
        """GET binary content.

        Returns ``(content, filename, content_type)``. Filename comes from
        ``Content-Disposition`` when present.
        """
        accepted = accept_statuses or set()
        try:
            with httpx.Client(timeout=self._timeout(upload=True)) as client:
                response = client.get(
                    self._url(path),
                    params=params,
                )
        except httpx.TimeoutException as exc:
            raise ApiError(
                f"API timeout after "
                f"{self.settings.api_upload_timeout_seconds:.0f}s "
                f"({self.base_url})."
            ) from exc
        except httpx.ConnectError as exc:
            raise ApiError(
                f"Cannot reach API at {self.base_url}. "
                "Start the FastAPI server or update UNIVERSAL_MLOPS_API_BASE_URL."
            ) from exc
        except httpx.HTTPError as exc:
            raise ApiError("HTTP error talking to the API.") from exc

        if response.status_code >= 400 and response.status_code not in accepted:
            raise self._error_from_response(response)

        filename = _filename_from_content_disposition(
            response.headers.get("content-disposition")
        )
        content_type = response.headers.get("content-type")
        return response.content, filename, content_type

    def _error_from_response(self, response: httpx.Response) -> ApiError:
        """Build a safe ApiError from an HTTP error response."""
        error_code: str | None = None
        message: str | None = None
        try:
            payload = response.json()
        except (json.JSONDecodeError, ValueError):
            payload = None
        if isinstance(payload, dict):
            raw_message = payload.get("message")
            raw_error = payload.get("error")
            if isinstance(raw_message, str) and raw_message.strip():
                message = raw_message.strip()
            if isinstance(raw_error, str) and raw_error.strip():
                error_code = raw_error.strip()
            # FastAPI validation / HTTPException envelope without flat ErrorBody.
            if "detail" in payload:
                detail = payload.get("detail")
                if message is None:
                    message = _safe_detail_message(detail)
                if error_code is None and isinstance(detail, dict):
                    nested = detail.get("error")
                    if isinstance(nested, str) and nested.strip():
                        error_code = nested.strip()

        if not message:
            message = f"API request failed with status {response.status_code}."
        return ApiError(
            message,
            status_code=response.status_code,
            error_code=error_code,
        )


def _safe_detail_message(detail: Any) -> str | None:
    if isinstance(detail, str) and detail.strip():
        return detail.strip()[:240]
    # FastAPI HTTPException(detail={error, message}) — e.g. approval decide 401/503.
    if isinstance(detail, dict):
        raw_message = detail.get("message")
        if isinstance(raw_message, str) and raw_message.strip():
            return raw_message.strip()[:240]
        raw_error = detail.get("error")
        if isinstance(raw_error, str) and raw_error.strip():
            return raw_error.strip()[:240]
    if isinstance(detail, list) and detail:
        first = detail[0]
        if isinstance(first, dict):
            msg = first.get("msg")
            if isinstance(msg, str) and msg.strip():
                return msg.strip()[:240]
    return None


def _filename_from_content_disposition(header: str | None) -> str | None:
    if not header:
        return None
    # filename*=UTF-8''... or filename="..."
    parts = [part.strip() for part in header.split(";")]
    for part in parts:
        lower = part.lower()
        if lower.startswith("filename*="):
            value = part.split("=", 1)[1].strip()
            if "''" in value:
                value = value.split("''", 1)[1]
            return unquote(value.strip().strip('"'))
        if lower.startswith("filename="):
            value = part.split("=", 1)[1].strip().strip('"')
            return unquote(value) if value else None
    return None
