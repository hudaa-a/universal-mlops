"""Unit tests for frontend.services.runs (mocked ApiClient)."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

FRONTEND_ROOT = Path(__file__).resolve().parents[2] / "frontend"
if str(FRONTEND_ROOT) not in sys.path:
    sys.path.insert(0, str(FRONTEND_ROOT))

from services.api_client import ApiError  # noqa: E402
from services.runs import (  # noqa: E402
    collect_metric_keys,
    filter_runs_by_query,
    filter_runs_by_status,
    get_run,
    run_from_payload,
    runs_as_table_rows,
    search_runs,
    status_distribution,
)


def _run_payload(**overrides):
    values = {
        "info": {
            "run_id": "abc123",
            "experiment_id": "9",
            "run_name": "demo-run",
            "status": "FINISHED",
            "start_time": 1_700_000_000_000,
            "end_time": 1_700_000_000_500,
            "artifact_uri": "mlflow-artifacts:/9/abc123/artifacts",
            "lifecycle_stage": "active",
        },
        "data": {
            "params": {"n_estimators": "50"},
            "metrics": {"accuracy": 0.95, "loss": 0.1},
            "tags": {"mlflow.runName": "demo-run"},
        },
    }
    # Allow shallow overrides for info/data
    info = values["info"].copy()
    data = {
        "params": values["data"]["params"].copy(),
        "metrics": values["data"]["metrics"].copy(),
        "tags": values["data"]["tags"].copy(),
    }
    if "info" in overrides and isinstance(overrides["info"], dict):
        info.update(overrides["info"])
    if "data" in overrides and isinstance(overrides["data"], dict):
        for key in ("params", "metrics", "tags"):
            if key in overrides["data"] and isinstance(overrides["data"][key], dict):
                data[key] = overrides["data"][key]
    return {"info": info, "data": data}


def test_run_from_payload_parses():
    run = run_from_payload(_run_payload())
    assert run.info.run_id == "abc123"
    assert run.info.status == "FINISHED"
    assert run.data.metrics["accuracy"] == 0.95
    assert run.data.params["n_estimators"] == "50"


def test_run_from_payload_rejects_missing_info():
    with pytest.raises(ApiError, match="missing info"):
        run_from_payload({"data": {}})


def test_search_runs_requires_experiment_ids():
    client = MagicMock()
    with pytest.raises(ApiError, match="experiment_ids"):
        search_runs(client, experiment_ids=[])
    with pytest.raises(ApiError, match="experiment_ids"):
        search_runs(client, experiment_ids=["  ", ""])
    client.post.assert_not_called()


def test_search_runs_success():
    client = MagicMock()
    client.post.return_value = [_run_payload()]
    runs = search_runs(
        client,
        experiment_ids=["9"],
        max_results=50,
        order_by=["start_time DESC"],
    )
    assert len(runs) == 1
    client.post.assert_called_once_with(
        "/api/v1/runs/search",
        json={
            "experiment_ids": ["9"],
            "filter_string": "",
            "max_results": 50,
            "order_by": ["start_time DESC"],
        },
    )


def test_search_runs_empty_list():
    client = MagicMock()
    client.post.return_value = []
    assert search_runs(client, experiment_ids=["9"]) == []


def test_get_run():
    client = MagicMock()
    client.get.return_value = _run_payload()
    run = get_run(client, "abc123")
    assert run.info.run_id == "abc123"
    client.get.assert_called_once_with("/api/v1/runs/abc123")


def test_filter_runs_by_status_and_query():
    finished = run_from_payload(_run_payload())
    failed = run_from_payload(
        _run_payload(info={"status": "FAILED", "run_id": "zzz", "run_name": "bad"})
    )
    runs = [finished, failed]
    assert len(filter_runs_by_status(runs, "FINISHED")) == 1
    assert len(filter_runs_by_status(runs, "ALL")) == 2
    assert filter_runs_by_query(runs, "zzz")[0].info.run_id == "zzz"
    assert filter_runs_by_query(runs, "demo")[0].info.run_name == "demo-run"


def test_status_distribution_and_metric_keys():
    runs = [
        run_from_payload(_run_payload()),
        run_from_payload(
            _run_payload(
                info={"status": "FAILED", "run_id": "f1"},
                data={"params": {}, "metrics": {"loss": 1.0}, "tags": {}},
            )
        ),
    ]
    dist = status_distribution(runs)
    assert dist["FINISHED"] == 1
    assert dist["FAILED"] == 1
    assert collect_metric_keys(runs) == ["accuracy", "loss"]


def test_runs_as_table_rows():
    rows = runs_as_table_rows([run_from_payload(_run_payload())])
    assert rows[0]["status"] == "FINISHED"
    assert rows[0]["metrics_count"] == 2


def test_search_runs_http_error():
    client = MagicMock()
    client.post.side_effect = ApiError(
        "API request failed with status 500.",
        status_code=500,
        error_code="internal_error",
    )
    with pytest.raises(ApiError, match="500"):
        search_runs(client, experiment_ids=["9"])


def test_search_runs_connection_failure():
    client = MagicMock()
    client.post.side_effect = ApiError(
        "Cannot reach API at http://127.0.0.1:8010."
    )
    with pytest.raises(ApiError, match="Cannot reach API"):
        search_runs(client, experiment_ids=["9"])


def test_get_run_timeout():
    client = MagicMock()
    client.get.side_effect = ApiError("API timeout after 5s (http://127.0.0.1:8010).")
    with pytest.raises(ApiError, match="timeout"):
        get_run(client, "abc123")
