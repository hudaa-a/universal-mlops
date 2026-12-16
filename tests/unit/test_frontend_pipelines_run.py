"""Unit tests for the Pipelines page "Run pipeline" action (mocked ApiClient/st)."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import get_args
from unittest.mock import MagicMock, patch
from uuid import UUID, uuid4

import pytest

FRONTEND_ROOT = Path(__file__).resolve().parents[2] / "frontend"
if str(FRONTEND_ROOT) not in sys.path:
    sys.path.insert(0, str(FRONTEND_ROOT))

from services.api_client import ApiError  # noqa: E402
from services.pipelines import (  # noqa: E402
    TASK_TYPES,
    build_pipeline_run_payload,
    start_pipeline_run,
)

DATASET_ID = str(uuid4())


def _response(**overrides):
    values = {
        "pipeline_run_id": "run-1",
        "status": "SUCCEEDED",
        "stopped_at": None,
        "started_at": "2026-03-10T12:00:00+00:00",
        "finished_at": "2026-03-10T12:05:00+00:00",
        "node_meta": [],
    }
    values.update(overrides)
    return values


# --- payload builder -------------------------------------------------------


def test_task_types_match_backend_literal():
    from contracts.enums import TaskType

    assert set(TASK_TYPES) == set(get_args(TaskType))


def test_payload_is_valid_pipeline_run_config():
    from orchestration.state import PipelineRunConfig

    payload = build_pipeline_run_payload(
        source_dataset_id=DATASET_ID,
        task_type="classification",
        target_column="  label ",
    )
    config = PipelineRunConfig.model_validate(payload)
    UUID(config.pipeline_run_id)
    UUID(config.data.request_id)
    assert config.data.pipeline_run_id == config.pipeline_run_id
    assert config.data.source_dataset_id == DATASET_ID
    assert config.training.target_column == "label"
    # Backend defaults are untouched.
    assert config.quality_gate.release_eligible is False
    assert "quality_gate" not in payload


def test_payload_release_eligible_and_unique_ids():
    from orchestration.state import PipelineRunConfig

    kwargs = dict(
        source_dataset_id=DATASET_ID,
        task_type="regression",
        target_column="price",
        release_eligible=True,
    )
    first = build_pipeline_run_payload(**kwargs)
    second = build_pipeline_run_payload(**kwargs)
    assert first["pipeline_run_id"] != second["pipeline_run_id"]
    assert PipelineRunConfig.model_validate(first).quality_gate.release_eligible


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"source_dataset_id": " "}, "dataset"),
        ({"task_type": "clustering"}, "task_type"),
        ({"target_column": "  "}, "Target column"),
    ],
)
def test_payload_rejects_invalid_input(kwargs, match):
    base = dict(
        source_dataset_id=DATASET_ID,
        task_type="classification",
        target_column="label",
    )
    base.update(kwargs)
    with pytest.raises(ApiError, match=match):
        build_pipeline_run_payload(**base)


# --- service ---------------------------------------------------------------


def test_start_pipeline_run_posts_to_existing_endpoint():
    client = MagicMock()
    client.request.return_value = _response()
    payload = build_pipeline_run_payload(
        source_dataset_id=DATASET_ID,
        task_type="classification",
        target_column="label",
    )
    run = start_pipeline_run(client, payload)
    client.request.assert_called_once_with(
        "POST", "/api/v1/pipelines/runs", json=payload, upload=True
    )
    assert run.pipeline_run_id == "run-1"
    assert run.status == "SUCCEEDED"


def test_start_pipeline_run_propagates_api_error():
    client = MagicMock()
    client.request.side_effect = ApiError("bad", status_code=422)
    with pytest.raises(ApiError):
        start_pipeline_run(client, {})


# --- view ------------------------------------------------------------------


class _Session(dict):
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def __setattr__(self, name, value):
        self[name] = value


class _Rerun(Exception):
    pass


def _dataset():
    return SimpleNamespace(id=DATASET_ID, name="customers")


def _run_section(*, pending, target="label", start=None, datasets=None):
    pytest.importorskip("streamlit")
    module = importlib.import_module("views.pipelines")
    session = _Session(pipelines_run_pending=pending)
    fake_st = MagicMock()
    fake_st.session_state = session
    fake_st.columns.return_value = [MagicMock(), MagicMock(), MagicMock()]
    fake_st.selectbox.side_effect = [DATASET_ID, "classification"]
    fake_st.text_input.return_value = target
    fake_st.checkbox.return_value = True
    fake_st.rerun.side_effect = _Rerun
    listing = SimpleNamespace(
        items=[_dataset()] if datasets is None else datasets
    )
    start = start or MagicMock(
        return_value=SimpleNamespace(
            pipeline_run_id="run-1", status="SUCCEEDED", stopped_at=None
        )
    )
    with (
        patch.object(module, "st", fake_st),
        patch.object(module, "section_header"),
        patch.object(module, "list_datasets", return_value=listing),
        patch.object(module, "start_pipeline_run", start),
    ):
        try:
            module._render_run_section(MagicMock())
        except _Rerun:
            pass
    return session, fake_st, start


def test_view_module_imports():
    pytest.importorskip("streamlit")
    module = importlib.import_module("views.pipelines")
    assert callable(module.render)


def test_view_idle_does_not_call_api_and_button_enabled():
    session, fake_st, start = _run_section(pending=False)
    start.assert_not_called()
    button = fake_st.button.call_args
    assert button.args[0] == "Run Pipeline"
    assert button.kwargs["disabled"] is False
    assert button.kwargs["on_click"] is not None


def test_view_pending_submits_once_and_refreshes():
    session, fake_st, start = _run_section(pending=True)
    start.assert_called_once()
    payload = start.call_args.args[1]
    assert payload["data"]["source_dataset_id"] == DATASET_ID
    assert payload["training"] == {
        "task_type": "classification",
        "target_column": "label",
    }
    assert payload["quality_gate"] == {"release_eligible": True}
    # Button was rendered disabled for the run that performs the request.
    assert fake_st.button.call_args.kwargs["disabled"] is True
    assert session["pipelines_run_pending"] is False
    assert session["pipelines_auto_list"] is True
    assert session["pipelines_detail_id"] == "run-1"
    kind, message = session["pipelines_run_flash"]
    assert kind == "success"
    assert "run-1" in message


def test_view_non_success_status_is_a_warning():
    start = MagicMock(
        return_value=SimpleNamespace(
            pipeline_run_id="run-2", status="FAILED", stopped_at="training"
        )
    )
    session, _, _ = _run_section(pending=True, start=start)
    kind, message = session["pipelines_run_flash"]
    assert kind == "warning"
    assert "FAILED" in message and "training" in message


def test_view_api_error_is_reported_and_unlocks_form():
    start = MagicMock(side_effect=ApiError("invalid", status_code=422))
    session, _, _ = _run_section(pending=True, start=start)
    kind, message = session["pipelines_run_flash"]
    assert kind == "error"
    assert "invalid" in message
    assert session["pipelines_run_pending"] is False
    assert "pipelines_auto_list" not in session


def test_view_timeout_mentions_run_may_still_execute():
    start = MagicMock(side_effect=ApiError("API timeout after 120s (x)."))
    session, _, _ = _run_section(pending=True, start=start)
    kind, message = session["pipelines_run_flash"]
    assert kind == "error"
    assert "may still be executing" in message


def test_view_missing_target_never_calls_api():
    session, _, start = _run_section(pending=True, target="  ")
    start.assert_not_called()
    kind, message = session["pipelines_run_flash"]
    assert kind == "error"
    assert "Target column" in message
    assert session["pipelines_run_pending"] is False


def test_view_without_datasets_shows_empty_state():
    pytest.importorskip("streamlit")
    module = importlib.import_module("views.pipelines")
    session = _Session(pipelines_run_pending=True)
    fake_st = MagicMock()
    fake_st.session_state = session
    start = MagicMock()
    with (
        patch.object(module, "st", fake_st),
        patch.object(module, "section_header"),
        patch.object(module, "list_datasets", return_value=SimpleNamespace(items=[])),
        patch.object(module, "empty_state") as empty,
        patch.object(module, "start_pipeline_run", start),
    ):
        module._render_run_section(MagicMock())
    empty.assert_called_once()
    start.assert_not_called()
    assert session["pipelines_run_pending"] is False


def test_view_eligible_success_mentions_pending_approval():
    start = MagicMock(
        return_value=SimpleNamespace(
            pipeline_run_id="run-1",
            status="SUCCEEDED",
            stopped_at=None,
            gate_release_eligible=True,
        )
    )
    approval = SimpleNamespace(status="PENDING")
    pytest.importorskip("streamlit")
    module = importlib.import_module("views.pipelines")
    session = _Session(pipelines_run_pending=True)
    fake_st = MagicMock()
    fake_st.session_state = session
    fake_st.columns.return_value = [MagicMock(), MagicMock(), MagicMock()]
    fake_st.selectbox.side_effect = [DATASET_ID, "classification"]
    fake_st.text_input.return_value = "label"
    fake_st.checkbox.return_value = True
    fake_st.rerun.side_effect = _Rerun
    with (
        patch.object(module, "st", fake_st),
        patch.object(module, "section_header"),
        patch.object(module, "list_datasets", return_value=SimpleNamespace(items=[_dataset()])),
        patch.object(module, "start_pipeline_run", start),
        patch.object(module, "get_approval", return_value=approval),
    ):
        try:
            module._render_run_section(MagicMock())
        except _Rerun:
            pass
    kind, message = session["pipelines_run_flash"]
    assert kind == "success"
    assert "PENDING approval request" in message
