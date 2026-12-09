"""Tests unitaires de la hiérarchie d'exceptions Tracking."""

from __future__ import annotations

import pytest

from tracking.errors import (
    ExperimentNotFoundError,
    RunNotFoundError,
    TrackingConfigurationError,
    TrackingError,
    TrackingValidationError,
)


def test_tracking_error_is_base_exception():
    """TrackingError dérive de Exception."""
    assert issubclass(TrackingError, Exception)


@pytest.mark.parametrize(
    "exc_type",
    [
        TrackingConfigurationError,
        TrackingValidationError,
        ExperimentNotFoundError,
        RunNotFoundError,
    ],
)
def test_domain_errors_inherit_tracking_error(exc_type):
    """Toutes les erreurs métier dérivent de TrackingError."""
    assert issubclass(exc_type, TrackingError)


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
