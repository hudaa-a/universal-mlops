"""Test unitaire de connect() lorsqu'une erreur du pilote survient.

Aucun socket n'est ouvert : psycopg.connect est remplacé par un faux.
Le settings est passé en argument, donc get_settings() et le fichier
.env ne participent pas à ce test.
"""

from unittest.mock import patch

import psycopg
import pytest

from db.config import PostgresSettings
from db.connection import CONNECT_TIMEOUT_SECONDS, DatabaseConnectionError, connect

SENTINEL_PASSWORD = "sentinel-password-not-for-use"


def test_connect_wraps_driver_error(assert_secret_hidden):
    """psycopg.Error à l'ouverture devient DatabaseConnectionError.

    Le message public est fixe. L'erreur du pilote reste dans __cause__.
    Le mot de passe transmis au pilote n'est pas repris dans ce message.
    """
    settings = PostgresSettings(
        host="127.0.0.1",
        port=5432,
        user="mlops_admin",
        password=SENTINEL_PASSWORD,
        dbname="mlops",
    )
    driver_error = psycopg.OperationalError("driver failure")

    with patch(
        "db.connection.psycopg.connect", side_effect=driver_error
    ) as mocked:
        with pytest.raises(DatabaseConnectionError) as caught:
            with connect(settings):
                pytest.fail(
                    "Le bloc ne doit pas s'exécuter si l'ouverture échoue."
                )

    mocked.assert_called_once_with(
        **settings.connection_kwargs(),
        connect_timeout=CONNECT_TIMEOUT_SECONDS,
    )
    assert str(caught.value) == "Connexion à PostgreSQL impossible."
    assert caught.value.__cause__ is driver_error
    assert_secret_hidden(SENTINEL_PASSWORD, str(caught.value))
