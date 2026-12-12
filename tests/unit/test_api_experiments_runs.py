"""Tests unitaires API expériences et runs (PR 1).

Les fonctions ``tracking.*`` sont mockées : aucun serveur MLflow requis.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.dependencies import provide_mlflow_settings
from api.main import API_V1_PREFIX, create_app
from tracking.config import MlflowSettings
from tracking.errors import (
    ExperimentNotFoundError,
    RunNotFoundError,
    TrackingError,
    TrackingUnavailableError,
    TrackingValidationError,
)


def _experiment(
    *,
    experiment_id: str = "1",
    name: str = "demo",
    artifact_location: str = "mlflow-artifacts:/1",
) -> SimpleNamespace:
    return SimpleNamespace(
        experiment_id=experiment_id,
        name=name,
        artifact_location=artifact_location,
        lifecycle_stage="active",
        tags={"env": "test"},
        creation_time=100,
        last_update_time=200,
    )


def _run(
    *,
    run_id: str = "run-1",
    experiment_id: str = "1",
    status: str = "RUNNING",
) -> SimpleNamespace:
    return SimpleNamespace(
        info=SimpleNamespace(
            run_id=run_id,
            experiment_id=experiment_id,
            run_name="r1",
            status=status,
            start_time=1,
            end_time=None,
            artifact_uri="mlflow-artifacts:/1/run-1/artifacts",
            lifecycle_stage="active",
        ),
        data=SimpleNamespace(
            params={"alpha": "0.1"},
            metrics={"acc": 0.9},
            tags={"stage": "unit"},
        ),
    )


@pytest.fixture
def app() -> FastAPI:
    application = create_app()
    application.dependency_overrides[provide_mlflow_settings] = lambda: (
        MlflowSettings(tracking_uri="http://127.0.0.1:5000")
    )
    return application


@pytest.fixture
def client(app: FastAPI) -> TestClient:
    return TestClient(app)


# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------


def test_create_experiment_success(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        "api.routers.experiments.create_experiment",
        lambda name, **kwargs: "42",
    )
    response = client.post(
        f"{API_V1_PREFIX}/experiments",
        json={"name": "exp-a", "tags": {"k": "v"}},
    )
    assert response.status_code == 201
    assert response.json() == {"experiment_id": "42"}


def test_create_experiment_duplicate_maps_422(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    def _raise(*_a, **_k):
        raise TrackingValidationError("Une expérience portant ce nom existe déjà.")

    monkeypatch.setattr("api.routers.experiments.create_experiment", _raise)
    response = client.post(
        f"{API_V1_PREFIX}/experiments",
        json={"name": "dup"},
    )
    assert response.status_code == 422
    body = response.json()
    assert body["error"] == "validation_error"
    assert "existe déjà" in body["message"]


def test_create_experiment_invalid_payload(client: TestClient):
    response = client.post(
        f"{API_V1_PREFIX}/experiments",
        json={"name": "x", "unexpected": True},
    )
    assert response.status_code == 422


def test_ensure_experiment_success(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        "api.routers.experiments.ensure_experiment",
        lambda name, **kwargs: "7",
    )
    response = client.post(
        f"{API_V1_PREFIX}/experiments/ensure",
        json={"name": "exp-b"},
    )
    assert response.status_code == 200
    assert response.json() == {"experiment_id": "7"}


def test_list_experiments_success(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        "api.routers.experiments.search_experiments",
        lambda **kwargs: [_experiment(experiment_id="1", name="a")],
    )
    response = client.get(
        f"{API_V1_PREFIX}/experiments",
        params={"filter_string": "", "max_results": 10},
    )
    assert response.status_code == 200
    payload = response.json()
    assert len(payload) == 1
    assert payload[0]["experiment_id"] == "1"
    assert payload[0]["name"] == "a"
    assert payload[0]["tags"] == {"env": "test"}


def test_get_experiment_by_id_success(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(
        "api.routers.experiments.get_experiment",
        lambda experiment_id, **kwargs: _experiment(experiment_id=experiment_id),
    )
    response = client.get(f"{API_V1_PREFIX}/experiments/99")
    assert response.status_code == 200
    assert response.json()["experiment_id"] == "99"


def test_get_experiment_by_id_not_found(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    def _raise(experiment_id, **_k):
        raise ExperimentNotFoundError(
            f"Aucune expérience pour l'identifiant {experiment_id}."
        )

    monkeypatch.setattr("api.routers.experiments.get_experiment", _raise)
    response = client.get(f"{API_V1_PREFIX}/experiments/missing")
    assert response.status_code == 404
    assert response.json() == {
        "error": "not_found",
        "message": "Aucune expérience pour l'identifiant missing.",
    }


def test_get_experiment_by_name_success(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(
        "api.routers.experiments.get_experiment_by_name",
        lambda name, **kwargs: _experiment(name=name),
    )
    response = client.get(f"{API_V1_PREFIX}/experiments/by-name/demo")
    assert response.status_code == 200
    assert response.json()["name"] == "demo"


def test_get_experiment_by_name_not_found(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(
        "api.routers.experiments.get_experiment_by_name",
        lambda name, **kwargs: None,
    )
    response = client.get(f"{API_V1_PREFIX}/experiments/by-name/absent")
    assert response.status_code == 404
    assert response.json()["error"] == "not_found"


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------


def test_start_run_success(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        "api.routers.runs.start_run",
        lambda **kwargs: _run(),
    )
    response = client.post(
        f"{API_V1_PREFIX}/runs",
        json={"experiment_id": "1", "run_name": "r1", "tags": {"t": "1"}},
    )
    assert response.status_code == 201
    body = response.json()
    assert body["info"]["run_id"] == "run-1"
    assert body["data"]["params"]["alpha"] == "0.1"
    assert "http://" not in response.text
    assert "password" not in response.text.lower()


def test_get_run_success(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        "api.routers.runs.get_run",
        lambda run_id, **kwargs: _run(run_id=run_id),
    )
    response = client.get(f"{API_V1_PREFIX}/runs/run-9")
    assert response.status_code == 200
    assert response.json()["info"]["run_id"] == "run-9"


def test_get_run_not_found(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    def _raise(run_id, **_k):
        raise RunNotFoundError(f"Aucun run pour l'identifiant {run_id}.")

    monkeypatch.setattr("api.routers.runs.get_run", _raise)
    response = client.get(f"{API_V1_PREFIX}/runs/missing")
    assert response.status_code == 404
    assert response.json()["error"] == "not_found"


def test_search_runs_success(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    captured: dict = {}

    def _search(experiment_ids, **kwargs):
        captured["experiment_ids"] = experiment_ids
        captured.update(kwargs)
        return [_run()]

    monkeypatch.setattr("api.routers.runs.search_runs", _search)
    response = client.post(
        f"{API_V1_PREFIX}/runs/search",
        json={
            "experiment_ids": ["1"],
            "filter_string": "metrics.acc > 0",
            "max_results": 5,
            "order_by": ["start_time DESC"],
        },
    )
    assert response.status_code == 200
    assert len(response.json()) == 1
    assert captured["experiment_ids"] == ["1"]
    assert captured["filter_string"] == "metrics.acc > 0"
    assert captured["max_results"] == 5
    assert captured["order_by"] == ["start_time DESC"]


def test_search_runs_invalid_payload(client: TestClient):
    response = client.post(
        f"{API_V1_PREFIX}/runs/search",
        json={"experiment_ids": []},
    )
    assert response.status_code == 422


def test_end_run_success(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    called: dict = {}

    def _end(run_id, status="FINISHED", **kwargs):
        called["run_id"] = run_id
        called["status"] = status

    monkeypatch.setattr("api.routers.runs.end_run", _end)
    response = client.post(
        f"{API_V1_PREFIX}/runs/run-1/end",
        json={"status": "FAILED"},
    )
    assert response.status_code == 204
    assert response.content == b""
    assert called == {"run_id": "run-1", "status": "FAILED"}


def test_end_run_invalid_status(client: TestClient):
    response = client.post(
        f"{API_V1_PREFIX}/runs/run-1/end",
        json={"status": "RUNNING"},
    )
    assert response.status_code == 422


# ---------------------------------------------------------------------------
# Params / metrics / tags
# ---------------------------------------------------------------------------


def test_log_param_single(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    called: dict = {}

    def _log(run_id, key, value, **kwargs):
        called.update({"run_id": run_id, "key": key, "value": value})

    monkeypatch.setattr("api.routers.runs.log_param", _log)
    response = client.post(
        f"{API_V1_PREFIX}/runs/run-1/params",
        json={"key": "alpha", "value": "0.1"},
    )
    assert response.status_code == 204
    assert called == {"run_id": "run-1", "key": "alpha", "value": "0.1"}


def test_log_params_batch(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    called: dict = {}

    def _log(run_id, params, **kwargs):
        called.update({"run_id": run_id, "params": params})

    monkeypatch.setattr("api.routers.runs.log_params", _log)
    response = client.post(
        f"{API_V1_PREFIX}/runs/run-1/params",
        json={"params": {"a": "1", "b": "2"}},
    )
    assert response.status_code == 204
    assert called["params"] == {"a": "1", "b": "2"}


def test_log_params_invalid_both_forms(client: TestClient):
    response = client.post(
        f"{API_V1_PREFIX}/runs/run-1/params",
        json={"key": "a", "value": "1", "params": {"b": "2"}},
    )
    assert response.status_code == 422


def test_log_metric_single(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    called: dict = {}

    def _log(run_id, key, value, **kwargs):
        called.update(
            {
                "run_id": run_id,
                "key": key,
                "value": value,
                "step": kwargs.get("step"),
            }
        )

    monkeypatch.setattr("api.routers.runs.log_metric", _log)
    response = client.post(
        f"{API_V1_PREFIX}/runs/run-1/metrics",
        json={"key": "acc", "value": 0.95, "step": 1},
    )
    assert response.status_code == 204
    assert called["key"] == "acc"
    assert called["value"] == 0.95
    assert called["step"] == 1


def test_log_metrics_batch(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    called: dict = {}

    def _log(run_id, metrics, **kwargs):
        called.update({"run_id": run_id, "metrics": metrics, "step": kwargs.get("step")})

    monkeypatch.setattr("api.routers.runs.log_metrics", _log)
    response = client.post(
        f"{API_V1_PREFIX}/runs/run-1/metrics",
        json={"metrics": {"acc": 0.9, "loss": 0.1}, "step": 2},
    )
    assert response.status_code == 204
    assert called["metrics"] == {"acc": 0.9, "loss": 0.1}
    assert called["step"] == 2


def test_log_tag_single_and_batch(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    singles: list = []
    batches: list = []

    monkeypatch.setattr(
        "api.routers.runs.set_tag",
        lambda run_id, key, value, **kwargs: singles.append((run_id, key, value)),
    )
    monkeypatch.setattr(
        "api.routers.runs.set_tags",
        lambda run_id, tags, **kwargs: batches.append((run_id, tags)),
    )

    r1 = client.post(
        f"{API_V1_PREFIX}/runs/run-1/tags",
        json={"key": "stage", "value": "dev"},
    )
    r2 = client.post(
        f"{API_V1_PREFIX}/runs/run-1/tags",
        json={"tags": {"a": "1", "b": "2"}},
    )
    assert r1.status_code == 204
    assert r2.status_code == 204
    assert singles == [("run-1", "stage", "dev")]
    assert batches == [("run-1", {"a": "1", "b": "2"})]


def test_log_param_run_not_found(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    def _raise(*_a, **_k):
        raise RunNotFoundError("Aucun run pour l'identifiant run-x.")

    monkeypatch.setattr("api.routers.runs.log_param", _raise)
    response = client.post(
        f"{API_V1_PREFIX}/runs/run-x/params",
        json={"key": "a", "value": "1"},
    )
    assert response.status_code == 404
    assert response.json()["error"] == "not_found"


def test_tracking_error_does_not_leak_internal_details(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    def _raise(*_a, **_k):
        raise TrackingError("Création du run MLflow impossible.") from RuntimeError(
            "secret=super-secret tracking_uri=http://internal:5000"
        )

    monkeypatch.setattr("api.routers.runs.start_run", _raise)
    response = client.post(
        f"{API_V1_PREFIX}/runs",
        json={"experiment_id": "1"},
    )
    assert response.status_code == 500
    body = response.json()
    assert body["error"] == "internal_error"
    assert body["message"] == "Création du run MLflow impossible."
    assert "super-secret" not in response.text
    assert "internal:5000" not in response.text


def test_tracking_unavailable_maps_to_503(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    def _raise(*_a, **_k):
        raise TrackingUnavailableError(
            "Tracking Server MLflow indisponible."
        ) from RuntimeError(
            "secret=super-secret tracking_uri=http://internal:5000"
        )

    monkeypatch.setattr("api.routers.experiments.create_experiment", _raise)
    response = client.post(
        f"{API_V1_PREFIX}/experiments",
        json={"name": "demo"},
    )
    assert response.status_code == 503
    body = response.json()
    assert body["error"] == "dependency_unavailable"
    assert body["message"] == "Tracking Server MLflow indisponible."
    assert "super-secret" not in response.text
    assert "internal:5000" not in response.text


def test_tracking_validation_still_maps_to_422(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    def _raise(*_a, **_k):
        raise TrackingValidationError(
            "Une expérience portant ce nom existe déjà."
        )

    monkeypatch.setattr("api.routers.experiments.create_experiment", _raise)
    response = client.post(
        f"{API_V1_PREFIX}/experiments",
        json={"name": "demo"},
    )
    assert response.status_code == 422
    assert response.json()["error"] == "validation_error"


def test_openapi_includes_experiment_and_run_paths(client: TestClient):
    payload = client.get("/openapi.json").json()
    paths = payload["paths"]
    assert f"{API_V1_PREFIX}/experiments" in paths
    assert f"{API_V1_PREFIX}/experiments/ensure" in paths
    assert f"{API_V1_PREFIX}/experiments/by-name/{{name}}" in paths
    assert f"{API_V1_PREFIX}/runs" in paths
    assert f"{API_V1_PREFIX}/runs/search" in paths
    assert f"{API_V1_PREFIX}/runs/{{run_id}}/params" in paths
    assert f"{API_V1_PREFIX}/runs/{{run_id}}/metrics" in paths
    assert f"{API_V1_PREFIX}/runs/{{run_id}}/tags" in paths
