"""Tests unitaires de tracking.experiments (MlflowClient simulé)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from mlflow.exceptions import (
    RESOURCE_ALREADY_EXISTS,
    RESOURCE_DOES_NOT_EXIST,
    TEMPORARILY_UNAVAILABLE,
    MlflowException,
)

from tracking.errors import (
    ExperimentNotFoundError,
    TrackingError,
    TrackingUnavailableError,
    TrackingValidationError,
)
from tracking.experiments import (
    create_experiment,
    ensure_experiment,
    get_experiment,
    get_experiment_by_name,
    search_experiments,
)
from tracking.config import MlflowSettings


def _settings() -> MlflowSettings:
    return MlflowSettings(tracking_uri="http://127.0.0.1:5000")


def _client_patch(client: MagicMock):
    return patch(
        "tracking.experiments.get_tracking_client",
        return_value=client,
    )


def test_create_experiment_returns_id():
    client = MagicMock()
    client.create_experiment.return_value = "42"
    with _client_patch(client):
        experiment_id = create_experiment(
            "demo-exp",
            tags={"stage": "unit"},
            settings=_settings(),
        )
    assert experiment_id == "42"
    client.create_experiment.assert_called_once_with(
        "demo-exp",
        artifact_location=None,
        tags={"stage": "unit"},
    )


@pytest.mark.parametrize("name", ["", "   ", None])
def test_create_experiment_rejects_invalid_name(name):
    with pytest.raises(TrackingValidationError):
        create_experiment(name, settings=_settings())  # type: ignore[arg-type]


def test_get_experiment_returns_entity():
    client = MagicMock()
    expected = MagicMock(name="Experiment")
    client.get_experiment.return_value = expected
    with _client_patch(client):
        result = get_experiment("7", settings=_settings())
    assert result is expected
    client.get_experiment.assert_called_once_with("7")


def test_get_experiment_unknown_raises_not_found():
    client = MagicMock()
    client.get_experiment.side_effect = MlflowException(
        "missing",
        error_code=RESOURCE_DOES_NOT_EXIST,
    )
    with _client_patch(client):
        with pytest.raises(ExperimentNotFoundError) as caught:
            get_experiment("missing-id", settings=_settings())
    assert caught.value.__cause__ is not None
    assert "missing-id" in str(caught.value)


def test_get_experiment_by_name_returns_none_when_absent():
    client = MagicMock()
    client.get_experiment_by_name.return_value = None
    with _client_patch(client):
        assert get_experiment_by_name("absent", settings=_settings()) is None


def test_get_experiment_by_name_server_error_not_treated_as_missing():
    client = MagicMock()
    client.get_experiment_by_name.side_effect = MlflowException(
        "boom",
        error_code="INTERNAL_ERROR",
    )
    with _client_patch(client):
        with pytest.raises(TrackingError) as caught:
            get_experiment_by_name("x", settings=_settings())
    assert caught.value.__cause__ is not None


def test_ensure_experiment_returns_existing_id():
    client = MagicMock()
    existing = MagicMock()
    existing.experiment_id = "99"
    client.get_experiment_by_name.return_value = existing
    with _client_patch(client):
        assert ensure_experiment("kept", settings=_settings()) == "99"
    client.create_experiment.assert_not_called()


def test_ensure_experiment_creates_when_missing():
    client = MagicMock()
    client.get_experiment_by_name.return_value = None
    client.create_experiment.return_value = "12"
    with _client_patch(client):
        assert ensure_experiment("new-one", settings=_settings()) == "12"
    client.create_experiment.assert_called_once()


def test_ensure_experiment_handles_create_race():
    """Création concurrente : RESOURCE_ALREADY_EXISTS puis relecture."""
    client = MagicMock()
    raced = MagicMock()
    raced.experiment_id = "55"
    client.get_experiment_by_name.side_effect = [None, raced]
    client.create_experiment.side_effect = MlflowException(
        "exists",
        error_code=RESOURCE_ALREADY_EXISTS,
    )
    with _client_patch(client):
        assert ensure_experiment("racy", settings=_settings()) == "55"


def test_search_experiments_returns_list():
    client = MagicMock()
    exp_a = MagicMock(name="A")
    exp_b = MagicMock(name="B")
    client.search_experiments.return_value = [exp_a, exp_b]
    with _client_patch(client):
        results = search_experiments(
            filter_string="name LIKE 'pytest/%'",
            max_results=50,
            settings=_settings(),
        )
    assert results == [exp_a, exp_b]
    client.search_experiments.assert_called_once_with(
        filter_string="name LIKE 'pytest/%'",
        max_results=50,
    )


@pytest.mark.parametrize("max_results", [0, -1, True, "10", 1.5])
def test_search_experiments_rejects_invalid_max_results(max_results):
    with pytest.raises(TrackingValidationError):
        search_experiments(max_results=max_results, settings=_settings())  # type: ignore[arg-type]


def test_create_experiment_wraps_unexpected_client_error():
    client = MagicMock()
    original = MlflowException("offline", error_code="INTERNAL_ERROR")
    client.create_experiment.side_effect = original
    with _client_patch(client):
        with pytest.raises(TrackingError) as caught:
            create_experiment("x", settings=_settings())
    assert caught.value.__cause__ is original
    assert not isinstance(caught.value, TrackingUnavailableError)


def test_create_experiment_connection_refused_is_unavailable():
    client = MagicMock()
    original = MlflowException(
        "API request to http://127.0.0.1:5000 failed with exception "
        "Connection refused"
    )
    client.create_experiment.side_effect = original
    with _client_patch(client):
        with pytest.raises(TrackingUnavailableError) as caught:
            create_experiment("x", settings=_settings())
    assert caught.value.__cause__ is original
    assert "127.0.0.1" not in str(caught.value)
    assert str(caught.value) == "Tracking Server MLflow indisponible."


def test_get_experiment_temporarily_unavailable():
    client = MagicMock()
    original = MlflowException(
        "busy",
        error_code=TEMPORARILY_UNAVAILABLE,
    )
    client.get_experiment.side_effect = original
    with _client_patch(client):
        with pytest.raises(TrackingUnavailableError) as caught:
            get_experiment("7", settings=_settings())
    assert caught.value.__cause__ is original
