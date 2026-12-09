"""Tests unitaires de tracking.get_settings().

Ils ne démarrent pas Docker, ne contactent pas le Tracking Server et
ne lisent pas le fichier .env. L'environnement est vidé par
isolated_mlflow_env, puis chaque test pose uniquement les variables
qu'il veut observer.
"""

from __future__ import annotations

import pytest

from tracking.config import (
    TrackingConfigurationError,
    get_settings,
    validate_tracking_uri,
)


def test_get_settings_reads_environment(isolated_mlflow_env):
    """MLFLOW_TRACKING_URI devient tracking_uri après validation."""
    isolated_mlflow_env.setenv(
        "MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"
    )

    settings = get_settings()

    assert settings.tracking_uri == "http://127.0.0.1:5000"
    assert settings.client_kwargs() == {
        "tracking_uri": "http://127.0.0.1:5000"
    }


def test_get_settings_strips_whitespace(isolated_mlflow_env):
    """Les espaces autour de l'URI sont retirés."""
    isolated_mlflow_env.setenv(
        "MLFLOW_TRACKING_URI", "  http://mlflow:5000  "
    )

    assert get_settings().tracking_uri == "http://mlflow:5000"


@pytest.mark.parametrize("blank", [None, "", "   "])
def test_missing_tracking_uri_raises_configuration_error(
    isolated_mlflow_env, blank
):
    """URI absente ou vide : erreur de configuration, nom de variable cité."""
    if blank is None:
        isolated_mlflow_env.delenv("MLFLOW_TRACKING_URI", raising=False)
    else:
        isolated_mlflow_env.setenv("MLFLOW_TRACKING_URI", blank)

    with pytest.raises(TrackingConfigurationError) as caught:
        get_settings()

    assert (
        str(caught.value)
        == "Variable d'environnement absente ou vide : MLFLOW_TRACKING_URI."
    )


@pytest.mark.parametrize(
    "raw_uri",
    [
        "ftp://127.0.0.1:5000",
        "file:///tmp/mlruns",
        "127.0.0.1:5000",
        "not-a-uri",
    ],
)
def test_invalid_scheme_raises_configuration_error(
    isolated_mlflow_env, raw_uri
):
    """Seuls http et https sont acceptés pour le client Tracking."""
    isolated_mlflow_env.setenv("MLFLOW_TRACKING_URI", raw_uri)

    with pytest.raises(TrackingConfigurationError) as caught:
        get_settings()

    assert "http ou https" in str(caught.value)


@pytest.mark.parametrize(
    "raw_uri",
    [
        "http://",
        "https://",
        "http:///path-only",
    ],
)
def test_missing_host_raises_configuration_error(
    isolated_mlflow_env, raw_uri
):
    """Une URI http(s) sans hôte est refusée."""
    isolated_mlflow_env.setenv("MLFLOW_TRACKING_URI", raw_uri)

    with pytest.raises(TrackingConfigurationError) as caught:
        get_settings()

    assert "hôte non vide" in str(caught.value)


def test_validate_tracking_uri_rejects_blank():
    """validate_tracking_uri refuse None / vide sans passer par l'env."""
    with pytest.raises(TrackingConfigurationError):
        validate_tracking_uri("")
    with pytest.raises(TrackingConfigurationError):
        validate_tracking_uri("   ")


def test_validate_tracking_uri_accepts_https():
    """https est accepté au même titre que http."""
    assert (
        validate_tracking_uri("https://mlflow.example.com:443")
        == "https://mlflow.example.com:443"
    )


def test_error_message_omits_userinfo_secret():
    """Le message ne recopie pas userinfo (éventuel secret dans l'URI)."""
    secret = "super-secret-token"
    uri = f"ftp://user:{secret}@127.0.0.1:5000"

    with pytest.raises(TrackingConfigurationError) as caught:
        validate_tracking_uri(uri)

    assert secret not in str(caught.value)
    assert "http ou https" in str(caught.value)


def test_settings_repr_contains_tracking_uri(isolated_mlflow_env):
    """repr expose l'URI (pas un secret) pour le debug local."""
    isolated_mlflow_env.setenv(
        "MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"
    )
    settings = get_settings()
    assert "http://127.0.0.1:5000" in repr(settings)
