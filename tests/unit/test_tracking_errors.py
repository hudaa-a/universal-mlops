"""Tests unitaires de la hiérarchie d'exceptions Tracking."""

from __future__ import annotations

import pytest

import requests
from mlflow.exceptions import MlflowException, RestException
from mlflow.protos.databricks_pb2 import INTERNAL_ERROR

from tracking.errors import (
    ExperimentNotFoundError,
    RunNotFoundError,
    TrackingConfigurationError,
    TrackingError,
    TrackingUnavailableError,
    TrackingValidationError,
    is_tracking_unavailable,
    reraise_mlflow_failure,
)


def test_tracking_error_is_base_exception():
    """TrackingError dérive de Exception."""
    assert issubclass(TrackingError, Exception)


@pytest.mark.parametrize(
    "exc_type",
    [
        TrackingConfigurationError,
        TrackingValidationError,
        TrackingUnavailableError,
        ExperimentNotFoundError,
        RunNotFoundError,
    ],
)
def test_domain_errors_inherit_tracking_error(exc_type):
    """Toutes les erreurs métier dérivent de TrackingError."""
    assert issubclass(exc_type, TrackingError)


def test_connection_refused_message_is_unavailable():
    """MLflow enveloppe ConnectionError sans __cause__ : message seul."""
    wrapped = MlflowException(
        "API request to http://127.0.0.1:5000 failed with exception "
        "Connection refused"
    )
    assert is_tracking_unavailable(wrapped)
    assert wrapped.__cause__ is None


def test_timeout_cause_is_unavailable():
    """Timeout requests chaîné → indisponibilité."""
    cause = requests.exceptions.Timeout("timed out")
    wrapped = MlflowException(
        "API request to http://127.0.0.1:5000 failed with timeout "
        f"exception {cause}."
    )
    wrapped.__cause__ = cause
    assert is_tracking_unavailable(wrapped)


def test_temporarily_unavailable_rest_exception():
    """RestException TEMPORARILY_UNAVAILABLE → indisponibilité."""
    rest = RestException(
        {
            "error_code": "TEMPORARILY_UNAVAILABLE",
            "message": "server overloaded",
        }
    )
    assert rest.error_code == "TEMPORARILY_UNAVAILABLE"
    assert is_tracking_unavailable(rest)


def test_internal_error_is_not_unavailable():
    """INTERNAL_ERROR générique reste une erreur interne."""
    exc = MlflowException("offline", error_code=INTERNAL_ERROR)
    assert not is_tracking_unavailable(exc)


def test_max_retries_on_http_500_is_not_unavailable():
    """Retries épuisés sur HTTP 500 : serveur joignable, pas une indispo."""
    wrapped = MlflowException(
        "API request to http://127.0.0.1:5000 failed with exception "
        "Max retries exceeded with url: /api/2.0/mlflow/experiments/get "
        '(Caused by ResponseError("too many 500 error responses"))'
    )
    assert not is_tracking_unavailable(wrapped)

    with pytest.raises(TrackingError) as caught:
        reraise_mlflow_failure(
            wrapped,
            failure_message="Création de l'expérience MLflow impossible.",
        )
    assert not isinstance(caught.value, TrackingUnavailableError)
    assert (
        str(caught.value)
        == "Création de l'expérience MLflow impossible."
    )
    assert caught.value.__cause__ is wrapped
    assert "127.0.0.1" not in str(caught.value)
    assert "Max retries" not in str(caught.value)


def test_requests_connection_error_cause_is_unavailable():
    """requests.ConnectionError dans la chaîne → indisponibilité."""
    cause = requests.exceptions.ConnectionError("Connection refused")
    wrapped = MlflowException(
        "API request to http://127.0.0.1:5000 failed with exception "
        f"{cause}"
    )
    wrapped.__cause__ = cause
    assert is_tracking_unavailable(wrapped)


def test_reraise_maps_unavailable_and_internal():
    """reraise_mlflow_failure distingue 503 métier et TrackingError."""
    refused = MlflowException(
        "API request to http://mlflow:5000 failed with exception "
        "Connection refused"
    )
    with pytest.raises(TrackingUnavailableError) as unavailable:
        reraise_mlflow_failure(refused, failure_message="échec métier")
    assert str(unavailable.value) == "Tracking Server MLflow indisponible."
    assert unavailable.value.__cause__ is refused
    assert "mlflow:5000" not in str(unavailable.value)

    internal = MlflowException("boom", error_code=INTERNAL_ERROR)
    with pytest.raises(TrackingError) as wrapped:
        reraise_mlflow_failure(internal, failure_message="échec métier")
    assert not isinstance(wrapped.value, TrackingUnavailableError)
    assert str(wrapped.value) == "échec métier"
    assert wrapped.value.__cause__ is internal


def test_configuration_error_message_is_meaningful():
    """Le message cite le contrat, sans secret."""
    exc = TrackingConfigurationError(
        "Variable d'environnement absente ou vide : MLFLOW_TRACKING_URI."
    )
    assert "MLFLOW_TRACKING_URI" in str(exc)
    assert "password" not in str(exc).lower()
    assert "secret" not in str(exc).lower()


def test_experiment_and_run_not_found_messages():
    """Messages distincts pour expérience et run introuvables."""
    exp = ExperimentNotFoundError("Expérience introuvable : demo.")
    run = RunNotFoundError("Run introuvable : abc123.")
    assert "Expérience" in str(exp)
    assert "Run" in str(run)


def test_exception_chaining_preserves_cause():
    """raise ... from conserve __cause__ pour le diagnostic."""
    original = ValueError("sdk failure")
    try:
        try:
            raise original
        except ValueError as exc:
            raise TrackingError(
                "Initialisation du client MLflow Tracking impossible."
            ) from exc
    except TrackingError as wrapped:
        assert wrapped.__cause__ is original
        assert "Initialisation" in str(wrapped)


def test_validation_error_is_catchable_as_tracking_error():
    """Un appelant peut filtrer via TrackingError."""
    with pytest.raises(TrackingError):
        raise TrackingValidationError("paramètre invalide.")
