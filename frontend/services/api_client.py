"""Thin HTTP client for the Universal MLOps FastAPI backend."""

from __future__ import annotations

from typing import Any

import httpx

from config import FrontendSettings, get_settings


class ApiError(Exception):
    """Raised when an API call fails after transport succeeds or fails."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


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

    def request(
        self,
        method: str,
        path: str,
        *,
        json: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
        accept_statuses: set[int] | None = None,
    ) -> Any:
        accepted = accept_statuses or set()
        try:
            with httpx.Client(timeout=self.settings.api_timeout_seconds) as client:
                response = client.request(
                    method,
                    self._url(path),
                    json=json,
                    params=params,
                )
        except httpx.TimeoutException as exc:
            raise ApiError(
                f"API timeout after {self.settings.api_timeout_seconds:.0f}s "
                f"({self.base_url})."
            ) from exc
        except httpx.ConnectError as exc:
            raise ApiError(
                f"Cannot reach API at {self.base_url}. "
                "Start the FastAPI server or update UNIVERSAL_MLOPS_API_BASE_URL."
            ) from exc
        except httpx.HTTPError as exc:
            raise ApiError(f"HTTP error talking to API: {exc}") from exc

        if response.status_code >= 400 and response.status_code not in accepted:
            detail = response.text[:240] if response.text else "no body"
            raise ApiError(
                f"API returned {response.status_code}: {detail}",
                status_code=response.status_code,
            )

        if response.status_code == 204 or not response.content:
            return None
        return response.json()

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

    def post(self, path: str, *, json: dict[str, Any] | None = None) -> Any:
        return self.request("POST", path, json=json)
