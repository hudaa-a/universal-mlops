"""Unit tests for frontend.services.experiments (mocked ApiClient)."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

FRONTEND_ROOT = Path(__file__).resolve().parents[2] / "frontend"
if str(FRONTEND_ROOT) not in sys.path:
    sys.path.insert(0, str(FRONTEND_ROOT))

from services.api_client import ApiError  # noqa: E402
from services.experiments import (  # noqa: E402
    Experiment,
    create_experiment,
    experiment_from_payload,
    experiments_as_table_rows,
    filter_experiments_by_name,
    get_experiment,
    list_experiments,
)


def _experiment_payload(**overrides):
    values = {
        "experiment_id": "9",
        "name": "e2e_model_registry_demo",
        "artifact_location": "mlflow-artifacts:/9",
        "lifecycle_stage": "active",
        "tags": {"purpose": "e2e"},
        "creation_time": 1_700_000_000_000,
        "last_update_time": 1_700_000_000_100,
    }
    values.update(overrides)
    return values


def test_experiment_from_payload_parses():
    item = experiment_from_payload(_experiment_payload())
    assert item.experiment_id == "9"
    assert item.name == "e2e_model_registry_demo"
    assert item.lifecycle_stage == "active"
    assert item.tags["purpose"] == "e2e"


def test_experiment_from_payload_rejects_incomplete():
    with pytest.raises(ApiError, match="Incomplete"):
        experiment_from_payload({"name": "only-name"})


def test_list_experiments_empty():
    client = MagicMock()
    client.get.return_value = []
    assert list_experiments(client) == []
    client.get.assert_called_once_with(
        "/api/v1/experiments",
        params={"max_results": 1000},
    )


def test_list_experiments_with_filter_string():
    client = MagicMock()
    client.get.return_value = [_experiment_payload()]
    items = list_experiments(client, filter_string="name = 'x'", max_results=50)
    assert len(items) == 1
    client.get.assert_called_once_with(
        "/api/v1/experiments",
        params={"max_results": 50, "filter_string": "name = 'x'"},
    )


def test_list_experiments_rejects_non_list():
    client = MagicMock()
    client.get.return_value = {"items": []}
    with pytest.raises(ApiError, match="Unexpected experiment list"):
        list_experiments(client)


def test_create_experiment_success():
    client = MagicMock()
    client.post.return_value = {"experiment_id": "42"}
    experiment_id = create_experiment(
        client,
        name="  demo  ",
        artifact_location="",
        tags={"a": "b"},
    )
    assert experiment_id == "42"
    client.post.assert_called_once_with(
        "/api/v1/experiments",
        json={"name": "demo", "tags": {"a": "b"}},
    )


def test_create_experiment_requires_name():
    client = MagicMock()
    with pytest.raises(ApiError, match="required"):
        create_experiment(client, name="   ")


def test_get_experiment():
    client = MagicMock()
    client.get.return_value = _experiment_payload(experiment_id="7")
    item = get_experiment(client, "7")
    assert item.experiment_id == "7"
    client.get.assert_called_once_with("/api/v1/experiments/7")


def test_filter_experiments_by_name():
    items = [
        Experiment(experiment_id="1", name="alpha"),
        Experiment(experiment_id="2", name="beta-e2e"),
    ]
    assert len(filter_experiments_by_name(items, "e2e")) == 1
    assert filter_experiments_by_name(items, "1")[0].experiment_id == "1"
    assert filter_experiments_by_name(items, "") == items


def test_experiments_as_table_rows():
    rows = experiments_as_table_rows(
        [experiment_from_payload(_experiment_payload())]
    )
    assert rows[0]["name"] == "e2e_model_registry_demo"
    assert rows[0]["tags_count"] == 1


def test_list_experiments_connection_failure():
    client = MagicMock()
    client.get.side_effect = ApiError("Cannot reach API at http://127.0.0.1:8010.")
    with pytest.raises(ApiError, match="Cannot reach API"):
        list_experiments(client)


def test_list_experiments_timeout():
    client = MagicMock()
    client.get.side_effect = ApiError("API timeout after 5s (http://127.0.0.1:8010).")
    with pytest.raises(ApiError, match="timeout"):
        list_experiments(client)


def test_create_experiment_http_error():
    client = MagicMock()
    client.post.side_effect = ApiError(
        "Experiment already exists.",
        status_code=400,
        error_code="validation_error",
    )
    with pytest.raises(ApiError, match="already exists"):
        create_experiment(client, name="dup")
