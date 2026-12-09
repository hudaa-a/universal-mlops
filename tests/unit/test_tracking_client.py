"""Tests unitaires de get_tracking_client().

Aucun Docker, aucun Tracking Server : MlflowClient est simulé.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from tracking.client import get_tracking_client
from tracking.config import MlflowSettings
from tracking.errors import TrackingConfigurationError, TrackingError


def _settings(uri: str = "http://127.0.0.1:5000") -> MlflowSettings:
    return MlflowSettings(tracking_uri=uri)


def test_get_tracking_client_uses_explicit_settings():
    """Les settings fournis pilotent tracking_uri passé à MlflowClient."""
    settings = _settings("http://10.0.0.5:5000")
    fake_client = MagicMock(name="MlflowClient")

    with patch("tracking.client.MlflowClient", return_value=fake_client) as ctor:
        client = get_tracking_client(settings)

    assert client is fake_client
    ctor.assert_called_once_with(tracking_uri="http://10.0.0.5:5000")


def test_get_tracking_client_uses_get_settings_when_omitted(
    isolated_mlflow_env,
):
    """Sans argument, get_settings() lit MLFLOW_TRACKING_URI."""
    isolated_mlflow_env.setenv(
        "MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"
    )
    fake_client = MagicMock(name="MlflowClient")

    with patch("tracking.client.MlflowClient", return_value=fake_client) as ctor:
        client = get_tracking_client()

    assert client is fake_client
    ctor.assert_called_once_with(tracking_uri="http://127.0.0.1:5000")


def test_get_tracking_client_does_not_mutate_fluent_global():
    """Aucune mutation de l'URI Fluent globale (set_tracking_uri)."""
    settings = _settings()
    fake_client = MagicMock(name="MlflowClient")

    with (
        patch("tracking.client.MlflowClient", return_value=fake_client),
        patch("mlflow.set_tracking_uri") as set_uri,
    ):
        get_tracking_client(settings)

    set_uri.assert_not_called()


def test_invalid_configuration_propagates(isolated_mlflow_env):
    """URI absente : TrackingConfigurationError, sans encapsuler."""
    isolated_mlflow_env.delenv("MLFLOW_TRACKING_URI", raising=False)

    with pytest.raises(TrackingConfigurationError) as caught:
        get_tracking_client()

    assert "MLFLOW_TRACKING_URI" in str(caught.value)
    assert caught.value.__cause__ is None


def test_mlflow_client_init_failure_wrapped():
    """Échec constructeur SDK → TrackingError avec __cause__."""
    settings = _settings()
    original = RuntimeError("simulated sdk init failure")

    with patch("tracking.client.MlflowClient", side_effect=original):
        with pytest.raises(TrackingError) as caught:
            get_tracking_client(settings)

    assert (
        str(caught.value)
        == "Initialisation du client MLflow Tracking impossible."
    )
    assert caught.value.__cause__ is original
    assert "simulated sdk init failure" not in str(caught.value)


def test_error_message_omits_tracking_uri_details():
    """Le message d'échec d'init ne recopié pas l'URI (userinfo possible)."""
    secret = "super-secret-token"
    settings = MlflowSettings(
        tracking_uri=f"http://user:{secret}@127.0.0.1:5000"
    )
    with patch(
        "tracking.client.MlflowClient",
        side_effect=RuntimeError("boom"),
    ):
        with pytest.raises(TrackingError) as caught:
            get_tracking_client(settings)

    assert secret not in str(caught.value)
    assert "user:" not in str(caught.value)
