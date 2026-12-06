"""Tests d'intégration de la connexion PostgreSQL.

Ils utilisent le pilote réel et le service démarré par Docker Compose.
Ils ne font pas partie de la commande pytest seule.
Aucun d'eux ne supprime le volume postgres_data.
"""

import threading
from dataclasses import replace

import psycopg
import pytest

from db.config import PostgresSettings
from db.connection import DatabaseConnectionError, connect

FAKE_PASSWORD = "wrong-password-for-test"
CLOSED_LOCAL_PORT = 59999
PORT_LIMIT_SECONDS = 5

pytestmark = pytest.mark.integration


def _fail_if_unavailable(exc: DatabaseConnectionError) -> None:
    pytest.fail(
        "Le service PostgreSQL est indisponible. "
        "Depuis universal-mlops : docker compose up -d. "
        "Le volume postgres_data n'a pas été supprimé. "
        f"Message : {exc}"
    )


def test_authenticated_connection(integration_settings: PostgresSettings):
    """Une session authentifiée voit l'utilisateur et la base configurés."""
    try:
        with connect(integration_settings) as connection:
            row = connection.execute(
                "SELECT current_user, current_database()"
            ).fetchone()
    except DatabaseConnectionError as exc:
        _fail_if_unavailable(exc)

    assert row == (integration_settings.user, integration_settings.dbname)


def test_select_one(integration_settings: PostgresSettings):
    """SELECT 1 renvoie la valeur 1 dans la première colonne du tuple."""
    try:
        with connect(integration_settings) as connection:
            row = connection.execute("SELECT 1 AS ok").fetchone()
    except DatabaseConnectionError as exc:
        _fail_if_unavailable(exc)

    assert row == (1,)


def test_wrong_password_is_rejected(
    integration_settings: PostgresSettings, assert_secret_hidden
):
    """Un mot de passe fictif est refusé alors que le service répond.

    La connexion valide est tentée d'abord. Si le service est arrêté,
    l'échec est explicite : il n'est pas confondu avec un refus
    d'authentification.
    """
    try:
        with connect(integration_settings):
            pass
    except DatabaseConnectionError as exc:
        _fail_if_unavailable(exc)

    refused = replace(integration_settings, password=FAKE_PASSWORD)
    with pytest.raises(DatabaseConnectionError) as caught:
        with connect(refused):
            pass

    cause = caught.value.__cause__
    texts = [str(caught.value)]
    if cause is not None:
        texts.append(str(cause))
        assert isinstance(cause, psycopg.Error)
    assert_secret_hidden(integration_settings.password, *texts)
    assert_secret_hidden(FAKE_PASSWORD, *texts)


def test_wrong_port_fails_within_five_seconds(
    integration_settings: PostgresSettings, assert_secret_hidden
):
    """Un port local fermé lève DatabaseConnectionError en moins de 5 secondes.

    Le service réel est d'abord vérifié. connect() transmet connect_timeout
    au pilote, car Windows peut ignorer un port fermé au lieu de le refuser.
    Le test vérifie que l'échec reste dans son budget de 5 secondes.
    """
    try:
        with connect(integration_settings):
            pass
    except DatabaseConnectionError as exc:
        _fail_if_unavailable(exc)

    refused = replace(integration_settings, port=CLOSED_LOCAL_PORT)
    outcome: dict[str, object] = {"connected": False, "error": None}

    def attempt() -> None:
        try:
            with connect(refused):
                outcome["connected"] = True
        except BaseException as exc:
            outcome["error"] = exc

    worker = threading.Thread(target=attempt, daemon=True)
    worker.start()
    worker.join(PORT_LIMIT_SECONDS)
    if worker.is_alive():
        pytest.fail(
            "La connexion vers le port local fermé "
            f"{CLOSED_LOCAL_PORT} a dépassé {PORT_LIMIT_SECONDS} secondes."
        )
    if outcome["connected"]:
        pytest.fail(
            f"La connexion vers le port {CLOSED_LOCAL_PORT} a réussi. "
            "Ce port local n'était pas fermé."
        )

    error = outcome["error"]
    if not isinstance(error, DatabaseConnectionError):
        if error is None:
            pytest.fail("La tentative de connexion n'a ni réussi ni échoué.")
        raise error

    cause = error.__cause__
    texts = [str(error)]
    if cause is not None:
        texts.append(str(cause))
    assert_secret_hidden(integration_settings.password, *texts)
