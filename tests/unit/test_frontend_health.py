"""Unit tests for frontend health service and System Status UI."""

from __future__ import annotations

import importlib.util
import sys
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

FRONTEND_ROOT = Path(__file__).resolve().parents[2] / "frontend"
if str(FRONTEND_ROOT) not in sys.path:
    sys.path.insert(0, str(FRONTEND_ROOT))

from config import FrontendSettings  # noqa: E402
from services.api_client import ApiError  # noqa: E402
from services.health import (  # noqa: E402
    InfraStatus,
    fetch_infra_status,
    overall_readiness,
)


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


def _client_with_gets(side_effect) -> MagicMock:
    client = MagicMock()
    client.get.side_effect = side_effect
    return client


def _load_system_status_view():
    """Load views/system_status.py without importing sibling view packages."""
    pytest.importorskip("streamlit")
    module_name = "views.system_status"
    if module_name in sys.modules:
        return sys.modules[module_name]
    path = FRONTEND_ROOT / "views" / "system_status.py"
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    if "views" not in sys.modules:
        pkg = importlib.util.module_from_spec(
            importlib.util.spec_from_loader("views", loader=None)  # type: ignore[arg-type]
        )
        pkg.__path__ = [str(FRONTEND_ROOT / "views")]  # type: ignore[attr-defined]
        sys.modules["views"] = pkg
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# Service: fetch_infra_status / overall_readiness
# ---------------------------------------------------------------------------


def test_health_endpoint_returns_200_all_ready():
    client = _client_with_gets(
        [
            {"status": "ok"},
            {"postgres": "ok", "minio": "ok", "mlflow": "ok"},
        ]
    )
    status = fetch_infra_status(client)
    assert status.api == "ok"
    assert status.postgres == "ok"
    assert status.minio == "ok"
    assert status.mlflow == "ok"
    assert status.source == "api"
    assert overall_readiness(status) == "healthy"
    assert status.overall_ok is True
    client.get.assert_any_call("/api/v1/health")
    client.get.assert_any_call("/api/v1/ready", accept_statuses={503})


def test_api_health_failure_leaves_dependencies_unknown():
    client = _client_with_gets(
        [ApiError("Cannot reach API at http://127.0.0.1:8000.")]
    )
    status = fetch_infra_status(client)
    assert status.api == "unavailable"
    assert status.postgres == "unknown"
    assert status.minio == "unknown"
    assert status.mlflow == "unknown"
    assert status.source == "unavailable"
    assert "Cannot reach API" in (status.error or "")
    assert overall_readiness(status) == "unknown"
    assert status.overall_ok is False
    assert client.get.call_count == 1


def test_health_non_ok_body_is_unavailable():
    client = _client_with_gets([{"status": "down"}])
    status = fetch_infra_status(client)
    assert status.api == "unavailable"
    assert overall_readiness(status) == "unknown"
    assert client.get.call_count == 1


def test_readiness_200_all_healthy():
    client = _client_with_gets(
        [
            {"status": "ok"},
            {"postgres": "ok", "minio": "ok", "mlflow": "ok"},
        ]
    )
    status = fetch_infra_status(client)
    assert overall_readiness(status) == "healthy"


def test_readiness_503_mixed_dependency_statuses():
    client = _client_with_gets(
        [
            {"status": "ok"},
            {
                "postgres": "ok",
                "minio": "unavailable",
                "mlflow": "ok",
            },
        ]
    )
    status = fetch_infra_status(client)
    assert status.api == "ok"
    assert status.postgres == "ok"
    assert status.minio == "unavailable"
    assert status.mlflow == "ok"
    assert status.raw["minio"] == "unavailable"
    assert overall_readiness(status) == "unhealthy"
    # 503 body must be accepted, not discarded.
    client.get.assert_any_call("/api/v1/ready", accept_statuses={503})


def test_readiness_503_all_dependencies_unavailable():
    client = _client_with_gets(
        [
            {"status": "ok"},
            {
                "postgres": "unavailable",
                "minio": "unavailable",
                "mlflow": "unavailable",
            },
        ]
    )
    status = fetch_infra_status(client)
    assert status.postgres == "unavailable"
    assert status.minio == "unavailable"
    assert status.mlflow == "unavailable"
    assert overall_readiness(status) == "unhealthy"


def test_invalid_readiness_body_is_unknown():
    client = _client_with_gets([{"status": "ok"}, "not-a-dict"])
    status = fetch_infra_status(client)
    assert status.api == "ok"
    assert status.postgres == "unknown"
    assert status.minio == "unknown"
    assert status.mlflow == "unknown"
    assert overall_readiness(status) == "unknown"
    assert status.error is not None


def test_incomplete_readiness_payload_marks_missing_unknown():
    client = _client_with_gets(
        [
            {"status": "ok"},
            {"postgres": "ok", "minio": "ok"},  # mlflow missing
        ]
    )
    status = fetch_infra_status(client)
    assert status.postgres == "ok"
    assert status.minio == "ok"
    assert status.mlflow == "unknown"
    assert overall_readiness(status) == "unknown"


def test_connection_failure_on_ready_is_unknown():
    client = _client_with_gets(
        [
            {"status": "ok"},
            ApiError("Cannot reach API at http://127.0.0.1:8000."),
        ]
    )
    status = fetch_infra_status(client)
    assert status.api == "ok"
    assert status.postgres == "unknown"
    assert status.minio == "unknown"
    assert status.mlflow == "unknown"
    assert overall_readiness(status) == "unknown"
    assert "Cannot reach API" in (status.error or "")


def test_timeout_on_ready_is_unknown():
    client = _client_with_gets(
        [
            {"status": "ok"},
            ApiError("API timeout after 5s (http://127.0.0.1:8000)."),
        ]
    )
    status = fetch_infra_status(client)
    assert status.api == "ok"
    assert overall_readiness(status) == "unknown"
    assert "timeout" in (status.error or "").lower()


def test_overall_readiness_matrix():
    assert (
        overall_readiness(
            InfraStatus(postgres="ok", minio="ok", mlflow="ok")
        )
        == "healthy"
    )
    assert (
        overall_readiness(
            InfraStatus(postgres="ok", minio="unavailable", mlflow="ok")
        )
        == "unhealthy"
    )
    assert (
        overall_readiness(
            InfraStatus(postgres="unknown", minio="ok", mlflow="ok")
        )
        == "unknown"
    )
    assert (
        overall_readiness(
            InfraStatus(
                postgres="unavailable",
                minio="unknown",
                mlflow="ok",
            )
        )
        == "unhealthy"
    )


# ---------------------------------------------------------------------------
# UI helpers and render behaviour
# ---------------------------------------------------------------------------


def test_system_status_module_imports():
    module = _load_system_status_view()
    assert callable(module.render)


def test_service_card_html_contains_status_badge():
    module = _load_system_status_view()
    html = module.service_card_html(
        "PostgreSQL",
        "ok",
        endpoint="postgres",
        description="Relational metadata store",
    )
    assert "PostgreSQL" in html
    assert "umo-badge" in html
    assert "ok" in html

    unhealthy = module.service_card_html(
        "Unhealthy",
        "unhealthy",
        description="At least one dependency reported unavailable.",
    )
    assert "Unhealthy" in unhealthy
    assert "umo-badge-danger" in unhealthy or "unavailable" in unhealthy


def test_preview_mode_does_not_display_fake_green_statuses():
    module = _load_system_status_view()
    settings = _settings(preview_mode=True)
    markdown_chunks: list[str] = []

    def capture_markdown(body, **_kwargs):
        markdown_chunks.append(str(body))

    session: dict = {}

    def session_get(key, default=None):
        return session.get(key, default)

    mock_session = MagicMock()
    mock_session.__contains__ = lambda _self, key: key in session
    mock_session.__getitem__ = lambda _self, key: session[key]
    mock_session.__setitem__ = lambda _self, key, value: session.__setitem__(
        key, value
    )
    mock_session.get = session_get

    with ExitStack() as stack:
        stack.enter_context(
            patch("views.system_status.get_settings", return_value=settings)
        )
        stack.enter_context(
            patch("views.system_status.st.session_state", mock_session)
        )
        stack.enter_context(
            patch("views.system_status.st.markdown", side_effect=capture_markdown)
        )
        stack.enter_context(patch("views.system_status.page_header"))
        stack.enter_context(patch("views.system_status.preview_banner"))
        stack.enter_context(patch("views.system_status.empty_state"))
        stack.enter_context(patch("views.system_status.st.columns"))
        stack.enter_context(patch("views.system_status.st.button", return_value=False))
        stack.enter_context(patch("views.system_status.st.caption"))
        stack.enter_context(patch("views.system_status.st.spinner"))
        fetch_mock = stack.enter_context(
            patch("views.system_status.fetch_infra_status")
        )
        module.render()

    # Preview short-circuits before live probes.
    fetch_mock.assert_not_called()
    assert module.preview_shows_fabricated_statuses(markdown_chunks) is False
    # No all-green dependency matrix fixtures.
    joined = "\n".join(markdown_chunks).lower()
    assert "these statuses are fixtures" not in joined
    assert "dependency matrix" not in joined


def test_ui_renders_correct_status_indicators_when_healthy():
    module = _load_system_status_view()
    settings = _settings(preview_mode=False)
    infra = InfraStatus(
        api="ok",
        postgres="ok",
        minio="ok",
        mlflow="ok",
        source="api",
        raw={"postgres": "ok", "minio": "ok", "mlflow": "ok"},
    )
    markdown_chunks: list[str] = []
    session: dict = {
        "system_status_refresh_counter": 0,
        "system_status_last_check": None,
    }

    def capture_markdown(body, **_kwargs):
        markdown_chunks.append(str(body))

    mock_session = MagicMock()
    mock_session.__contains__ = lambda _self, key: key in session
    mock_session.__getitem__ = lambda _self, key: session[key]
    mock_session.__setitem__ = lambda _self, key, value: session.__setitem__(
        key, value
    )
    mock_session.get = lambda key, default=None: session.get(key, default)

    col = MagicMock()
    col.__enter__ = MagicMock(return_value=col)
    col.__exit__ = MagicMock(return_value=False)

    spinner = MagicMock()
    spinner.__enter__ = MagicMock(return_value=None)
    spinner.__exit__ = MagicMock(return_value=False)

    with ExitStack() as stack:
        stack.enter_context(
            patch("views.system_status.get_settings", return_value=settings)
        )
        stack.enter_context(
            patch("views.system_status.ApiClient", return_value=MagicMock())
        )
        stack.enter_context(
            patch(
                "views.system_status.fetch_infra_status",
                return_value=infra,
            )
        )
        stack.enter_context(
            patch("views.system_status.st.session_state", mock_session)
        )
        stack.enter_context(
            patch("views.system_status.st.markdown", side_effect=capture_markdown)
        )
        stack.enter_context(patch("views.system_status.page_header"))
        stack.enter_context(patch("views.system_status.section_header"))
        stack.enter_context(
            patch("views.system_status.st.columns", return_value=[col, col, col])
        )
        stack.enter_context(patch("views.system_status.st.button", return_value=False))
        stack.enter_context(patch("views.system_status.st.caption"))
        stack.enter_context(
            patch("views.system_status.st.spinner", return_value=spinner)
        )
        stack.enter_context(patch("views.system_status.st.expander"))
        stack.enter_context(patch("views.system_status.st.json"))
        module.render()

    joined = "\n".join(markdown_chunks)
    assert "API process" in joined
    assert "PostgreSQL" in joined
    assert "MinIO" in joined
    assert "MLflow" in joined
    assert "Healthy" in joined
    assert "umo-badge" in joined
    assert session.get("system_status_last_check") is not None


def test_ui_renders_unhealthy_when_dependency_down():
    module = _load_system_status_view()
    settings = _settings(preview_mode=False)
    infra = InfraStatus(
        api="ok",
        postgres="ok",
        minio="unavailable",
        mlflow="ok",
        source="api",
        raw={
            "postgres": "ok",
            "minio": "unavailable",
            "mlflow": "ok",
        },
    )
    markdown_chunks: list[str] = []
    session: dict = {
        "system_status_refresh_counter": 0,
        "system_status_last_check": None,
    }

    mock_session = MagicMock()
    mock_session.__contains__ = lambda _self, key: key in session
    mock_session.__getitem__ = lambda _self, key: session[key]
    mock_session.__setitem__ = lambda _self, key, value: session.__setitem__(
        key, value
    )
    mock_session.get = lambda key, default=None: session.get(key, default)

    col = MagicMock()
    col.__enter__ = MagicMock(return_value=col)
    col.__exit__ = MagicMock(return_value=False)
    spinner = MagicMock()
    spinner.__enter__ = MagicMock(return_value=None)
    spinner.__exit__ = MagicMock(return_value=False)

    with ExitStack() as stack:
        stack.enter_context(
            patch("views.system_status.get_settings", return_value=settings)
        )
        stack.enter_context(
            patch("views.system_status.ApiClient", return_value=MagicMock())
        )
        stack.enter_context(
            patch(
                "views.system_status.fetch_infra_status",
                return_value=infra,
            )
        )
        stack.enter_context(
            patch("views.system_status.st.session_state", mock_session)
        )
        stack.enter_context(
            patch(
                "views.system_status.st.markdown",
                side_effect=lambda body, **_k: markdown_chunks.append(str(body)),
            )
        )
        stack.enter_context(patch("views.system_status.page_header"))
        stack.enter_context(patch("views.system_status.section_header"))
        stack.enter_context(
            patch("views.system_status.st.columns", return_value=[col, col, col])
        )
        stack.enter_context(patch("views.system_status.st.button", return_value=False))
        stack.enter_context(patch("views.system_status.st.caption"))
        stack.enter_context(
            patch("views.system_status.st.spinner", return_value=spinner)
        )
        stack.enter_context(patch("views.system_status.st.expander"))
        stack.enter_context(patch("views.system_status.st.json"))
        module.render()

    joined = "\n".join(markdown_chunks)
    assert "Unhealthy" in joined
    assert "unavailable" in joined


def test_ui_api_down_shows_unknown_overall_and_skips_deps():
    module = _load_system_status_view()
    settings = _settings(preview_mode=False)
    infra = InfraStatus(
        api="unavailable",
        error="Cannot reach API at http://127.0.0.1:8000.",
        source="unavailable",
    )
    markdown_chunks: list[str] = []
    empty_calls: list[tuple] = []
    error_calls: list[tuple] = []
    session: dict = {
        "system_status_refresh_counter": 0,
        "system_status_last_check": None,
    }

    mock_session = MagicMock()
    mock_session.__contains__ = lambda _self, key: key in session
    mock_session.__getitem__ = lambda _self, key: session[key]
    mock_session.__setitem__ = lambda _self, key, value: session.__setitem__(
        key, value
    )
    mock_session.get = lambda key, default=None: session.get(key, default)

    col = MagicMock()
    col.__enter__ = MagicMock(return_value=col)
    col.__exit__ = MagicMock(return_value=False)
    spinner = MagicMock()
    spinner.__enter__ = MagicMock(return_value=None)
    spinner.__exit__ = MagicMock(return_value=False)

    with ExitStack() as stack:
        stack.enter_context(
            patch("views.system_status.get_settings", return_value=settings)
        )
        stack.enter_context(
            patch("views.system_status.ApiClient", return_value=MagicMock())
        )
        stack.enter_context(
            patch(
                "views.system_status.fetch_infra_status",
                return_value=infra,
            )
        )
        stack.enter_context(
            patch("views.system_status.st.session_state", mock_session)
        )
        stack.enter_context(
            patch(
                "views.system_status.st.markdown",
                side_effect=lambda body, **_k: markdown_chunks.append(str(body)),
            )
        )
        stack.enter_context(patch("views.system_status.page_header"))
        stack.enter_context(patch("views.system_status.section_header"))
        stack.enter_context(
            patch(
                "views.system_status.empty_state",
                side_effect=lambda *a, **k: empty_calls.append((a, k)),
            )
        )
        stack.enter_context(
            patch(
                "views.system_status.error_state",
                side_effect=lambda *a, **k: error_calls.append((a, k)),
            )
        )
        stack.enter_context(
            patch("views.system_status.st.columns", return_value=[col, col, col])
        )
        stack.enter_context(patch("views.system_status.st.button", return_value=False))
        stack.enter_context(patch("views.system_status.st.caption"))
        stack.enter_context(
            patch("views.system_status.st.spinner", return_value=spinner)
        )
        module.render()

    joined = "\n".join(markdown_chunks)
    assert "Unknown" in joined
    assert error_calls, "API unavailable should surface an error_state"
    assert empty_calls, "Dependency section should show empty/skipped state"
    # Dependency service cards are skipped (title appears only in liveness copy).
    assert 'font-weight:650;color:#E8EEF9">PostgreSQL<' not in joined
    assert 'font-weight:650;color:#E8EEF9">MinIO<' not in joined
    assert 'font-weight:650;color:#E8EEF9">MLflow<' not in joined


def test_refresh_bumps_session_counter():
    module = _load_system_status_view()
    settings = _settings(preview_mode=False)
    infra = InfraStatus(
        api="ok",
        postgres="ok",
        minio="ok",
        mlflow="ok",
        source="api",
        raw={"postgres": "ok", "minio": "ok", "mlflow": "ok"},
    )
    session: dict = {
        "system_status_refresh_counter": 0,
        "system_status_last_check": None,
    }
    mock_session = MagicMock()
    mock_session.__contains__ = lambda _self, key: key in session
    mock_session.__getitem__ = lambda _self, key: session[key]
    mock_session.__setitem__ = lambda _self, key, value: session.__setitem__(
        key, value
    )
    mock_session.get = lambda key, default=None: session.get(key, default)

    col = MagicMock()
    col.__enter__ = MagicMock(return_value=col)
    col.__exit__ = MagicMock(return_value=False)
    spinner = MagicMock()
    spinner.__enter__ = MagicMock(return_value=None)
    spinner.__exit__ = MagicMock(return_value=False)

    with ExitStack() as stack:
        stack.enter_context(
            patch("views.system_status.get_settings", return_value=settings)
        )
        stack.enter_context(
            patch("views.system_status.ApiClient", return_value=MagicMock())
        )
        stack.enter_context(
            patch(
                "views.system_status.fetch_infra_status",
                return_value=infra,
            )
        )
        stack.enter_context(
            patch("views.system_status.st.session_state", mock_session)
        )
        stack.enter_context(patch("views.system_status.st.markdown"))
        stack.enter_context(patch("views.system_status.page_header"))
        stack.enter_context(patch("views.system_status.section_header"))
        stack.enter_context(
            patch("views.system_status.st.columns", return_value=[col, col, col])
        )
        # First button click triggers refresh + rerun; simulate click.
        stack.enter_context(patch("views.system_status.st.button", return_value=True))
        stack.enter_context(patch("views.system_status.st.caption"))
        stack.enter_context(
            patch("views.system_status.st.spinner", return_value=spinner)
        )
        stack.enter_context(patch("views.system_status.st.expander"))
        stack.enter_context(patch("views.system_status.st.json"))
        rerun = stack.enter_context(patch("views.system_status.st.rerun"))
        module.render()

    assert session["system_status_refresh_counter"] == 1
    rerun.assert_called_once()
