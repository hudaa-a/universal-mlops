"""Unit tests for frontend.services.pipelines (mocked ApiClient)."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

FRONTEND_ROOT = Path(__file__).resolve().parents[2] / "frontend"
if str(FRONTEND_ROOT) not in sys.path:
    sys.path.insert(0, str(FRONTEND_ROOT))

from services.api_client import ApiError  # noqa: E402
from services.pipelines import (  # noqa: E402
    get_pipeline_run,
    list_pipeline_runs,
    pipeline_from_payload,
)


def _pipeline_payload(**overrides):
    values = {
        "pipeline_run_id": "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa",
        "status": "SUCCEEDED",
        "stopped_at": None,
        "started_at": "2026-03-10T12:00:00+00:00",
        "finished_at": "2026-03-10T12:05:00+00:00",
        "node_meta": [
            {
                "node": "quality_gate",
                "request_id": "r1",
                "started_at": "2026-03-10T12:04:00+00:00",
                "finished_at": "2026-03-10T12:04:30+00:00",
                "status": "SUCCEEDED",
                "error_code": None,
            }
        ],
        "qa_report": {
            "decision": "PASS",
            "reasons": [],
        },
        "quality_gate": {
            "release_eligible": True,
            "qa_decision": "PASS",
            "reasons": [],
            "run_id": "b" * 32,
            "model_uri": f"runs:{'/' + 'b' * 32}/model",
            "processed_dataset_id": "cccccccc-cccc-cccc-cccc-cccccccccccc",
        },
    }
    values.update(overrides)
    return values


def test_pipeline_from_payload_extracts_qa_and_gate():
    view = pipeline_from_payload(_pipeline_payload())
    assert view.status == "SUCCEEDED"
    assert view.qa_decision == "PASS"
    assert view.gate_release_eligible is True
    assert view.run_id == "b" * 32
    assert len(view.node_meta) == 1
    assert view.node_meta[0].node == "quality_gate"


def test_get_pipeline_run():
    client = MagicMock()
    client.get.return_value = _pipeline_payload()
    run = get_pipeline_run(client, "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa")
    assert run.pipeline_run_id.startswith("aaaa")
    client.get.assert_called_once_with(
        "/api/v1/pipelines/runs/aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
    )


def test_list_pipeline_runs_items_envelope():
    client = MagicMock()
    client.get.return_value = {
        "items": [_pipeline_payload()],
        "limit": 50,
        "offset": 0,
    }
    result = list_pipeline_runs(client)
    assert len(result.items) == 1
    client.get.assert_called_once_with(
        "/api/v1/pipelines/runs",
        params={"limit": 50, "offset": 0},
    )


def test_list_pipeline_runs_bare_list():
    client = MagicMock()
    client.get.return_value = [_pipeline_payload()]
    result = list_pipeline_runs(client, limit=10)
    assert len(result.items) == 1
    assert result.limit == 10


def test_pipeline_from_payload_rejects_non_dict():
    with pytest.raises(ApiError, match="Invalid pipeline payload"):
        pipeline_from_payload([])
