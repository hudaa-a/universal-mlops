"""UI-contract and helper tests for the Model Registry page."""

from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

FRONTEND_ROOT = Path(__file__).resolve().parents[2] / "frontend"
if str(FRONTEND_ROOT) not in sys.path:
    sys.path.insert(0, str(FRONTEND_ROOT))


def _load_registry_view():
    """Load views/registry.py without importing sibling view packages."""
    pytest.importorskip("streamlit")
    # Prefer direct module load so Overview's plotly import is not required.
    module_name = "views.registry"
    if module_name in sys.modules:
        return sys.modules[module_name]
    path = FRONTEND_ROOT / "views" / "registry.py"
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Register package stubs so relative-style imports still resolve.
    if "views" not in sys.modules:
        pkg = importlib.util.module_from_spec(
            importlib.util.spec_from_loader("views", loader=None)  # type: ignore[arg-type]
        )
        pkg.__path__ = [str(FRONTEND_ROOT / "views")]  # type: ignore[attr-defined]
        sys.modules["views"] = pkg
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _model_cls():
    from services.registry import RegisteredModel

    return RegisteredModel


def _version_cls():
    from services.registry import ModelVersion

    return ModelVersion


def _model(
    name: str = "churn-classifier",
    *,
    aliases: dict[str, str] | None = None,
    description: str | None = "demo",
):
    return _model_cls()(
        name=name,
        creation_timestamp=1_700_000_000_000,
        last_updated_timestamp=1_700_000_000_100,
        description=description,
        tags={"team": "mlops"},
        aliases=aliases or {"champion": "2"},
    )


def _version(
    version: str = "2",
    *,
    name: str = "churn-classifier",
):
    return _version_cls()(
        name=name,
        version=version,
        creation_timestamp=1_700_000_000_050,
        status="READY",
        source="runs:/abc123/model",
        run_id="abc123",
        description="tuned",
        aliases=["champion"] if version == "2" else [],
        tags={},
    )


def test_registry_view_module_imports():
    module = _load_registry_view()
    assert callable(module.render)


def test_compute_registry_stats_empty():
    registry_view = _load_registry_view()
    stats = registry_view.compute_registry_stats([], selected_versions=None)
    assert stats["total_models"] == 0
    assert stats["champion_models"] == 0
    assert stats["alias_mappings"] == 0
    assert stats["selected_versions"] is None


def test_compute_registry_stats_with_models_and_versions():
    registry_view = _load_registry_view()
    models = [
        _model("a", aliases={"champion": "1"}),
        _model("b", aliases={"challenger": "3"}),
        _model("c", aliases={"Champion": "2", "edge": "1"}),
    ]
    stats = registry_view.compute_registry_stats(
        models,
        selected_versions=[_version("1"), _version("2")],
    )
    assert stats["total_models"] == 3
    assert stats["champion_models"] == 2
    assert stats["alias_mappings"] == 4
    assert stats["selected_versions"] == 2


def test_format_aliases_map():
    registry_view = _load_registry_view()
    assert registry_view.format_aliases_map({}) == "—"
    assert (
        registry_view.format_aliases_map({"champion": "2", "a": "1"})
        == "a→1, champion→2"
    )


def test_models_displayed_include_aliases():
    registry_view = _load_registry_view()
    rows = registry_view.models_display_rows(
        [_model(aliases={"champion": "2", "edge": "1"})]
    )
    assert len(rows) == 1
    assert rows[0]["Name"] == "churn-classifier"
    assert "champion→2" in rows[0]["Aliases"]


def test_versions_display_rows():
    registry_view = _load_registry_view()
    rows = registry_view.versions_display_rows(
        [_version("2"), _version("1")]
    )
    assert rows[0]["Version"] == "2"
    assert rows[0]["Status"] == "READY"
    assert rows[0]["Description"] == "tuned"


def test_validate_register_from_run_form():
    registry_view = _load_registry_view()
    assert (
        registry_view.validate_register_from_run_form(
            run_id="",
            registered_model_name="m",
        )
        == "Run ID is required."
    )
    assert (
        registry_view.validate_register_from_run_form(
            run_id="abc",
            registered_model_name=" ",
        )
        == "Registered model name is required."
    )
    cleaned = registry_view.validate_register_from_run_form(
        run_id="  abc123  ",
        registered_model_name=" churn ",
    )
    assert cleaned == ("abc123", "churn")


def test_parse_tags_helpers():
    registry_view = _load_registry_view()
    assert registry_view.parse_tags("") == {}
    assert registry_view.parse_tags("a=1, b=2") == {"a": "1", "b": "2"}
    with pytest.raises(ValueError, match="key=value"):
        registry_view.parse_tags("notag")


def test_render_preview_mode_short_circuits():
    import streamlit as st

    registry_view = _load_registry_view()
    settings = MagicMock()
    settings.preview_mode = True
    st.session_state["registry_refresh_counter"] = 0
    st.session_state["registry_selected_model"] = None
    st.session_state["registry_selected_version"] = None
    with (
        patch.object(registry_view, "get_settings", return_value=settings),
        patch.object(registry_view, "page_header"),
        patch.object(registry_view, "preview_banner") as preview,
        patch.object(registry_view, "empty_state") as empty,
        patch.object(registry_view, "ApiClient") as client_ctor,
    ):
        registry_view.render()
        preview.assert_called_once()
        empty.assert_called_once()
        client_ctor.assert_not_called()


def test_render_empty_registry():
    import streamlit as st

    registry_view = _load_registry_view()
    settings = MagicMock()
    settings.preview_mode = False
    settings.api_base_url = "http://127.0.0.1:8000"
    st.session_state["registry_refresh_counter"] = 0
    st.session_state["registry_selected_model"] = None
    st.session_state["registry_selected_version"] = None

    spinner = MagicMock()
    spinner.__enter__ = MagicMock(return_value=None)
    spinner.__exit__ = MagicMock(return_value=False)

    with (
        patch.object(registry_view, "get_settings", return_value=settings),
        patch.object(registry_view, "page_header"),
        patch.object(registry_view, "ApiClient", return_value=MagicMock()),
        patch.object(registry_view, "list_registered_models", return_value=[]),
        patch.object(registry_view, "metric_cards") as metrics,
        patch.object(registry_view, "empty_state") as empty,
        patch.object(registry_view, "_render_register_from_run"),
        patch.object(registry_view, "section_header"),
        patch.object(registry_view.st, "caption"),
        patch.object(registry_view.st, "columns", return_value=[MagicMock()] * 3),
        patch.object(registry_view.st, "text_input", return_value=""),
        patch.object(registry_view.st, "button", return_value=False),
        patch.object(registry_view.st, "spinner", return_value=spinner),
    ):
        registry_view.render()
        empty.assert_any_call(
            "Registry is empty",
            "Register a model from a run above, or create models via the API.",
        )
        metrics.assert_called()


def test_render_models_selection_and_versions():
    import streamlit as st
    from contextlib import ExitStack

    registry_view = _load_registry_view()
    settings = MagicMock()
    settings.preview_mode = False
    settings.api_base_url = "http://127.0.0.1:8000"
    models = [_model("alpha"), _model("beta", aliases={})]
    versions = [_version("1", name="alpha"), _version("2", name="alpha")]
    st.session_state["registry_refresh_counter"] = 3
    st.session_state["registry_selected_model"] = "alpha"
    st.session_state["registry_selected_version"] = "2"

    spinner = MagicMock()
    spinner.__enter__ = MagicMock(return_value=None)
    spinner.__exit__ = MagicMock(return_value=False)
    form_cm = MagicMock()
    form_cm.__enter__ = MagicMock(return_value=None)
    form_cm.__exit__ = MagicMock(return_value=False)

    with ExitStack() as stack:
        stack.enter_context(
            patch.object(registry_view, "get_settings", return_value=settings)
        )
        stack.enter_context(patch.object(registry_view, "page_header"))
        stack.enter_context(
            patch.object(registry_view, "ApiClient", return_value=MagicMock())
        )
        stack.enter_context(
            patch.object(
                registry_view, "list_registered_models", return_value=models
            )
        )
        list_versions = stack.enter_context(
            patch.object(
                registry_view, "list_model_versions", return_value=versions
            )
        )
        stack.enter_context(
            patch.object(
                registry_view, "get_registered_model", return_value=models[0]
            )
        )
        stack.enter_context(
            patch.object(
                registry_view, "get_model_version", return_value=versions[1]
            )
        )
        stack.enter_context(
            patch.object(registry_view, "_render_register_from_run")
        )
        stack.enter_context(patch.object(registry_view, "metric_cards"))
        table = stack.enter_context(patch.object(registry_view, "data_table"))
        stack.enter_context(patch.object(registry_view, "section_header"))
        stack.enter_context(patch.object(registry_view, "empty_state"))
        stack.enter_context(patch.object(registry_view.st, "caption"))
        stack.enter_context(patch.object(registry_view.st, "markdown"))
        def _columns(n, **_kwargs):
            count = n if isinstance(n, int) else len(n)
            cols = []
            for _ in range(count):
                col = MagicMock()
                col.__enter__ = MagicMock(return_value=col)
                col.__exit__ = MagicMock(return_value=False)
                cols.append(col)
            return cols

        stack.enter_context(
            patch.object(registry_view.st, "columns", side_effect=_columns)
        )
        stack.enter_context(
            patch.object(registry_view.st, "text_input", return_value="")
        )
        stack.enter_context(
            patch.object(registry_view.st, "button", return_value=False)
        )
        def _selectbox(*_args, **kwargs):
            options = kwargs.get("options") or (
                _args[1] if len(_args) > 1 else ["alpha"]
            )
            options = list(options)
            return options[0] if options else None

        stack.enter_context(
            patch.object(registry_view.st, "selectbox", side_effect=_selectbox)
        )
        stack.enter_context(
            patch.object(registry_view.st, "form", return_value=form_cm)
        )
        stack.enter_context(
            patch.object(
                registry_view.st, "form_submit_button", return_value=False
            )
        )
        stack.enter_context(
            patch.object(registry_view.st, "checkbox", return_value=False)
        )
        stack.enter_context(
            patch.object(registry_view.st, "spinner", return_value=spinner)
        )
        registry_view.render()
        table.assert_called()
        list_versions.assert_called()
        assert st.session_state["registry_selected_model"] == "alpha"
        assert st.session_state["registry_selected_version"] == "1"


def test_render_api_error_on_list():
    import streamlit as st
    from services.api_client import ApiError

    registry_view = _load_registry_view()
    settings = MagicMock()
    settings.preview_mode = False
    settings.api_base_url = "http://127.0.0.1:8000"
    st.session_state["registry_refresh_counter"] = 0
    st.session_state["registry_selected_model"] = None
    st.session_state["registry_selected_version"] = None

    spinner = MagicMock()
    spinner.__enter__ = MagicMock(return_value=None)
    spinner.__exit__ = MagicMock(return_value=False)

    with (
        patch.object(registry_view, "get_settings", return_value=settings),
        patch.object(registry_view, "page_header"),
        patch.object(registry_view, "ApiClient", return_value=MagicMock()),
        patch.object(
            registry_view,
            "list_registered_models",
            side_effect=ApiError("Cannot reach API"),
        ),
        patch.object(registry_view, "_render_register_from_run"),
        patch.object(registry_view, "error_state") as err,
        patch.object(registry_view, "empty_state") as empty,
        patch.object(registry_view, "section_header"),
        patch.object(registry_view.st, "caption"),
        patch.object(registry_view.st, "columns", return_value=[MagicMock()] * 3),
        patch.object(registry_view.st, "text_input", return_value=""),
        patch.object(registry_view.st, "button", return_value=False),
        patch.object(registry_view.st, "spinner", return_value=spinner),
    ):
        registry_view.render()
        err.assert_called_once()
        empty.assert_called()


def test_alias_assignment_and_deletion_service_hooks():
    registry_view = _load_registry_view()
    client = MagicMock()
    with patch.object(registry_view, "set_model_alias") as set_alias:
        set_alias(client, "m", "champion", version="2")
        set_alias.assert_called_once_with(
            client, "m", "champion", version="2"
        )
    with patch.object(registry_view, "delete_model_alias") as delete_alias:
        delete_alias(client, "m", "champion")
        delete_alias.assert_called_once_with(client, "m", "champion")
    with patch.object(
        registry_view, "get_model_alias", return_value=_version("2")
    ) as get_alias:
        resolved = get_alias(client, "m", "champion")
        assert resolved.version == "2"


def test_refresh_counter_bump():
    import streamlit as st

    registry_view = _load_registry_view()
    st.session_state["registry_refresh_counter"] = 4
    registry_view._bump_refresh()
    assert st.session_state["registry_refresh_counter"] == 5


def test_register_from_run_validation_blocks_service():
    registry_view = _load_registry_view()
    client = MagicMock()
    with patch.object(registry_view, "register_logged_model") as register:
        result = registry_view.validate_register_from_run_form(
            run_id=None,
            registered_model_name="model",
        )
        assert result == "Run ID is required."
        register.assert_not_called()
        cleaned = registry_view.validate_register_from_run_form(
            run_id="run-1",
            registered_model_name="model",
        )
        assert cleaned == ("run-1", "model")
        register(client, cleaned[0], registered_model_name=cleaned[1])
        register.assert_called_once()
