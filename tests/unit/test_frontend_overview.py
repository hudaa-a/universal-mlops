"""Overview dashboard helpers — preview vs live behaviour."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

FRONTEND_ROOT = Path(__file__).resolve().parents[2] / "frontend"
if str(FRONTEND_ROOT) not in sys.path:
    sys.path.insert(0, str(FRONTEND_ROOT))

from config import FrontendSettings  # noqa: E402
from services.overview import load_overview  # noqa: E402


def _settings(**overrides) -> FrontendSettings:
    values = {
        "api_base_url": "http://127.0.0.1:8000",
        "preview_mode": True,
        "api_timeout_seconds": 5.0,
        "api_connect_timeout_seconds": 2.0,
        "api_upload_timeout_seconds": 30.0,
    }
    values.update(overrides)
    return FrontendSettings(**values)


def test_preview_overview_does_not_fabricate_infra_health():
    data = load_overview(_settings(preview_mode=True))
    assert data.source == "preview"
    assert data.infra.api == "unknown"
    assert data.infra.postgres == "unknown"
    assert data.infra.minio == "unknown"
    assert data.infra.mlflow == "unknown"
    assert data.infra.source == "preview"
    assert data.metrics.get("datasets") == 12


def _load_overview_view():
    pytest.importorskip("streamlit")
    module_name = "views.overview"
    if module_name in sys.modules:
        return sys.modules[module_name]
    path = FRONTEND_ROOT / "views" / "overview.py"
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


def test_overview_preview_infra_section_skips_fake_green_badges():
    overview_view = _load_overview_view()
    from services.overview import OverviewData
    from services.health import InfraStatus

    data = OverviewData(
        source="preview",
        metrics={},
        infra=InfraStatus(source="preview"),
        preview_label="PREVIEW",
    )
    empty_calls: list = []

    panel_cm = MagicMock()
    panel_cm.__enter__ = MagicMock(return_value=panel_cm)
    panel_cm.__exit__ = MagicMock(return_value=False)
    with (
        patch("views.overview.bordered_panel", return_value=panel_cm),
        patch("views.overview.panel_header"),
        patch(
            "views.overview.empty_state",
            side_effect=lambda *a, **k: empty_calls.append(a),
        ),
        patch("views.overview.st.markdown") as markdown,
    ):
        overview_view._render_infra(data)

    assert empty_calls, "preview infra should use empty_state, not live badges"
    joined = " ".join(str(call) for call in markdown.call_args_list).lower()
    assert "umo-infra-grid" not in joined