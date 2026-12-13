"""Tests unitaires du cycle de vie des runs (MlflowClient simulé)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from mlflow.exceptions import (
    INVALID_PARAMETER_VALUE,
    RESOURCE_DOES_NOT_EXIST,
    MlflowException,
)

from tracking.config import MlflowSettings
from tracking.errors import (
    ExperimentNotFoundError,
    RunNotFoundError,
    TrackingError,
    TrackingUnavailableError,
    TrackingValidationError,
)
from tracking.runs import (
    end_run,
    get_run,
    log_metric,
    log_metrics,
    log_param,
    log_params,
    search_runs,
    set_tag,
    set_tags,
    start_run,
)


def _settings() -> MlflowSettings:
    return MlflowSettings(tracking_uri="http://127.0.0.1:5000")


def _client_patch(client: MagicMock):
    return patch("tracking.runs.get_tracking_client", return_value=client)


def test_start_run_with_experiment_id():
    client = MagicMock()
    expected = MagicMock(name="Run")
    client.create_run.return_value = expected
    with _client_patch(client):
        result = start_run(
            experiment_id="42",
            run_name="unit-run",
            tags={"suite": "unit"},
            settings=_settings(),
        )
    assert result is expected
    client.create_run.assert_called_once_with(
        "42",
        tags={"suite": "unit"},
        run_name="unit-run",
    )


def test_start_run_with_experiment_name():
    client = MagicMock()
    expected = MagicMock(name="Run")
    client.create_run.return_value = expected
    settings = _settings()
    with (
        _client_patch(client),
        patch(
            "tracking.runs.ensure_experiment",
            return_value="99",
        ) as ensure,
    ):
        result = start_run(
            experiment_name="pytest/tracking/demo",
            settings=settings,
        )
    assert result is expected
    ensure.assert_called_once_with(
        "pytest/tracking/demo",
        settings=settings,
    )
    client.create_run.assert_called_once_with(
        "99",
        tags=None,
        run_name=None,
    )


def test_start_run_rejects_both_selectors():
    with pytest.raises(TrackingValidationError, match="exactement un"):
        start_run(
            experiment_id="1",
            experiment_name="demo",
            settings=_settings(),
        )


def test_start_run_rejects_neither_selector():
    with pytest.raises(TrackingValidationError, match="exactement un"):
        start_run(settings=_settings())


@pytest.mark.parametrize("experiment_id", ["", "   ", None])
def test_start_run_rejects_invalid_experiment_id(experiment_id):
    # None alone is "neither" when name also absent — covered separately.
    if experiment_id is None:
        with pytest.raises(TrackingValidationError):
            start_run(settings=_settings())
        return
    with pytest.raises(TrackingValidationError):
        start_run(experiment_id=experiment_id, settings=_settings())


@pytest.mark.parametrize("run_name", ["", "   "])
def test_start_run_rejects_blank_run_name(run_name):
    with pytest.raises(TrackingValidationError):
        start_run(
            experiment_id="1",
            run_name=run_name,
            settings=_settings(),
        )


def test_start_run_rejects_invalid_tags():
    with pytest.raises(TrackingValidationError):
        start_run(
            experiment_id="1",
            tags={"": "x"},
            settings=_settings(),
        )
    with pytest.raises(TrackingValidationError):
        start_run(
            experiment_id="1",
            tags={"k": 1},  # type: ignore[dict-item]
            settings=_settings(),
        )


def test_start_run_maps_missing_experiment():
    client = MagicMock()
    client.create_run.side_effect = MlflowException(
        "missing",
        error_code=RESOURCE_DOES_NOT_EXIST,
    )
    with _client_patch(client):
        with pytest.raises(ExperimentNotFoundError) as caught:
            start_run(experiment_id="missing", settings=_settings())
    assert caught.value.__cause__ is not None


def test_get_run_success():
    client = MagicMock()
    expected = MagicMock(name="Run")
    client.get_run.return_value = expected
    with _client_patch(client):
        assert get_run("abc", settings=_settings()) is expected
    client.get_run.assert_called_once_with("abc")


def test_get_run_missing_raises_not_found():
    client = MagicMock()
    original = MlflowException(
        "missing",
        error_code=RESOURCE_DOES_NOT_EXIST,
    )
    client.get_run.side_effect = original
    with _client_patch(client):
        with pytest.raises(RunNotFoundError) as caught:
            get_run("missing-run", settings=_settings())
    assert caught.value.__cause__ is original
    assert "missing-run" in str(caught.value)


def test_search_runs_forwards_arguments():
    client = MagicMock()
    run_a = MagicMock(name="A")
    client.search_runs.return_value = [run_a]
    with _client_patch(client):
        results = search_runs(
            ["1", "2"],
            filter_string="metrics.acc > 0.9",
            max_results=25,
            order_by=["start_time DESC"],
            settings=_settings(),
        )
    assert results == [run_a]
    client.search_runs.assert_called_once_with(
        ["1", "2"],
        filter_string="metrics.acc > 0.9",
        max_results=25,
        order_by=["start_time DESC"],
    )


@pytest.mark.parametrize(
    "experiment_ids",
    [[], "1", [""], ["  "], [1]],  # type: ignore[list-item]
)
def test_search_runs_rejects_invalid_experiment_ids(experiment_ids):
    with pytest.raises(TrackingValidationError):
        search_runs(experiment_ids, settings=_settings())  # type: ignore[arg-type]


@pytest.mark.parametrize("max_results", [0, -1, True, "10", 1.5])
def test_search_runs_rejects_invalid_max_results(max_results):
    with pytest.raises(TrackingValidationError):
        search_runs(
            ["1"],
            max_results=max_results,  # type: ignore[arg-type]
            settings=_settings(),
        )


def test_search_runs_rejects_invalid_filter_and_order_by():
    with pytest.raises(TrackingValidationError):
        search_runs(
            ["1"],
            filter_string=None,  # type: ignore[arg-type]
            settings=_settings(),
        )
    with pytest.raises(TrackingValidationError):
        search_runs(
            ["1"],
            order_by="start_time",  # type: ignore[arg-type]
            settings=_settings(),
        )
    with pytest.raises(TrackingValidationError):
        search_runs(
            ["1"],
            order_by=[""],
            settings=_settings(),
        )


@pytest.mark.parametrize("status", ["FINISHED", "FAILED", "KILLED", "finished"])
def test_end_run_accepts_terminal_statuses(status):
    client = MagicMock()
    with _client_patch(client):
        end_run("run-1", status=status, settings=_settings())
    client.set_terminated.assert_called_once_with(
        "run-1",
        status=status.strip().upper(),
    )


@pytest.mark.parametrize("status", ["RUNNING", "SCHEDULED", "", "DONE", 3])
def test_end_run_rejects_invalid_statuses(status):
    with pytest.raises(TrackingValidationError):
        end_run("run-1", status=status, settings=_settings())  # type: ignore[arg-type]


def test_end_run_missing_maps_not_found():
    client = MagicMock()
    original = MlflowException(
        "missing",
        error_code=RESOURCE_DOES_NOT_EXIST,
    )
    client.set_terminated.side_effect = original
    with _client_patch(client):
        with pytest.raises(RunNotFoundError) as caught:
            end_run("gone", settings=_settings())
    assert caught.value.__cause__ is original


def test_sdk_errors_wrapped_with_cause():
    client = MagicMock()
    original = MlflowException("offline", error_code="INTERNAL_ERROR")
    client.get_run.side_effect = original
    with _client_patch(client):
        with pytest.raises(TrackingError) as caught:
            get_run("x", settings=_settings())
    assert caught.value.__cause__ is original
    assert not isinstance(caught.value, TrackingUnavailableError)


def test_get_run_connection_refused_is_unavailable():
    client = MagicMock()
    original = MlflowException(
        "API request to http://127.0.0.1:5000 failed with exception "
        "Connection refused"
    )
    client.get_run.side_effect = original
    with _client_patch(client):
        with pytest.raises(TrackingUnavailableError) as caught:
            get_run("x", settings=_settings())
    assert caught.value.__cause__ is original
    assert "127.0.0.1" not in str(caught.value)


# ---------------------------------------------------------------------------
# Phase 4.2 — parameters / metrics / tags
# ---------------------------------------------------------------------------


def test_log_param_success():
    client = MagicMock()
    with _client_patch(client):
        log_param("run-1", "alpha", "0.1", settings=_settings())
    client.log_param.assert_called_once_with("run-1", "alpha", "0.1")


def test_log_params_uses_log_batch():
    client = MagicMock()
    with _client_patch(client):
        log_params(
            "run-1",
            {"alpha": "0.1", "solver": "lbfgs"},
            settings=_settings(),
        )
    client.log_batch.assert_called_once()
    kwargs = client.log_batch.call_args
    assert kwargs.args[0] == "run-1"
    params = kwargs.kwargs["params"]
    assert {(p.key, p.value) for p in params} == {
        ("alpha", "0.1"),
        ("solver", "lbfgs"),
    }


@pytest.mark.parametrize(
    ("key", "value"),
    [("", "x"), ("   ", "x"), ("k", ""), (None, "x"), ("k", 1)],
)
def test_log_param_rejects_invalid_key_or_value(key, value):
    with pytest.raises(TrackingValidationError):
        log_param("run-1", key, value, settings=_settings())  # type: ignore[arg-type]


def test_log_params_rejects_empty_or_wrong_types():
    with pytest.raises(TrackingValidationError):
        log_params("run-1", {}, settings=_settings())
    with pytest.raises(TrackingValidationError):
        log_params(
            "run-1",
            {"alpha": 0.1},  # type: ignore[dict-item]
            settings=_settings(),
        )


def test_log_param_immutability_maps_to_validation_error():
    client = MagicMock()
    original = MlflowException(
        "Changing param values is not allowed",
        error_code=INVALID_PARAMETER_VALUE,
    )
    client.log_param.side_effect = original
    with _client_patch(client):
        with pytest.raises(TrackingValidationError) as caught:
            log_param("run-1", "alpha", "0.2", settings=_settings())
    assert caught.value.__cause__ is original


def test_log_param_missing_run():
    client = MagicMock()
    original = MlflowException("missing", error_code=RESOURCE_DOES_NOT_EXIST)
    client.log_param.side_effect = original
    with _client_patch(client):
        with pytest.raises(RunNotFoundError) as caught:
            log_param("gone", "k", "v", settings=_settings())
    assert caught.value.__cause__ is original


def test_log_metric_accepts_int_and_float():
    client = MagicMock()
    with _client_patch(client):
        log_metric("run-1", "acc", 1, step=0, settings=_settings())
        log_metric(
            "run-1",
            "loss",
            0.25,
            timestamp=1_700_000_000_000,
            step=2,
            settings=_settings(),
        )
    assert client.log_metric.call_count == 2


def test_log_metrics_uses_log_batch():
    client = MagicMock()
    with _client_patch(client):
        log_metrics(
            "run-1",
            {"acc": 0.9, "f1": 0.8},
            step=3,
            settings=_settings(),
        )
    batch = client.log_batch.call_args.kwargs["metrics"]
    assert {(m.key, m.value, m.step) for m in batch} == {
        ("acc", 0.9, 3),
        ("f1", 0.8, 3),
    }


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_log_metric_rejects_non_finite(value):
    with pytest.raises(TrackingValidationError, match="finie"):
        log_metric("run-1", "acc", value, settings=_settings())


@pytest.mark.parametrize("value", [True, False, "0.9", None])
def test_log_metric_rejects_non_numeric(value):
    with pytest.raises(TrackingValidationError):
        log_metric("run-1", "acc", value, settings=_settings())  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("timestamp", "step"),
    [(-1, None), (None, -1), (True, None), (None, False), (1.5, None)],
)
def test_log_metric_rejects_invalid_timestamp_or_step(timestamp, step):
    with pytest.raises(TrackingValidationError):
        log_metric(
            "run-1",
            "acc",
            0.1,
            timestamp=timestamp,  # type: ignore[arg-type]
            step=step,  # type: ignore[arg-type]
            settings=_settings(),
        )


def test_log_metrics_rejects_empty_dict():
    with pytest.raises(TrackingValidationError):
        log_metrics("run-1", {}, settings=_settings())


def test_set_tag_and_set_tags():
    client = MagicMock()
    with _client_patch(client):
        set_tag("run-1", "stage", "unit", settings=_settings())
        set_tags(
            "run-1",
            {"owner": "houda", "suite": "unit"},
            settings=_settings(),
        )
    client.set_tag.assert_called_once_with("run-1", "stage", "unit")
    tags = client.log_batch.call_args.kwargs["tags"]
    assert {(t.key, t.value) for t in tags} == {
        ("owner", "houda"),
        ("suite", "unit"),
    }


@pytest.mark.parametrize(
    ("key", "value"),
    [("", "x"), ("k", ""), ("k", 1)],
)
def test_set_tag_rejects_invalid(key, value):
    with pytest.raises(TrackingValidationError):
        set_tag("run-1", key, value, settings=_settings())  # type: ignore[arg-type]


def test_set_tags_rejects_empty_dict():
    with pytest.raises(TrackingValidationError):
        set_tags("run-1", {}, settings=_settings())


def test_set_tag_missing_run():
    client = MagicMock()
    original = MlflowException("missing", error_code=RESOURCE_DOES_NOT_EXIST)
    client.set_tag.side_effect = original
    with _client_patch(client):
        with pytest.raises(RunNotFoundError) as caught:
            set_tag("gone", "k", "v", settings=_settings())
    assert caught.value.__cause__ is original
