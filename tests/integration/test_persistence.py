"""Persistance des données après redémarrage du conteneur postgres.

Ce test est isolé : il porte la marque persistence et ne part ni avec
pytest seul, ni avec la suite d'intégration ordinaire.

Commande qu'il exécute : docker compose restart postgres.
Il ne lance jamais docker compose down, ni docker compose down -v.
La seule table supprimée est persistence_probe.
"""

import subprocess
import time
from pathlib import Path

import pytest

from db.config import PostgresSettings
from db.connection import DatabaseConnectionError, connect

REPO_ROOT = Path(__file__).resolve().parents[2]
PROBE_NOTE = "marqueur avant redémarrage"
RESTART_DEADLINE_SECONDS = 60

pytestmark = [pytest.mark.integration, pytest.mark.persistence]


def _drop_probe(settings: PostgresSettings) -> None:
    with connect(settings) as connection:
        connection.execute("DROP TABLE IF EXISTS persistence_probe")


def test_data_survives_container_restart(integration_settings: PostgresSettings):
    """La ligne écrite avant restart postgres est relue ensuite.

    integration_settings charge le fichier .env. get_settings() ne le
    lit pas elle-même : sans cette fixture, POSTGRES_PORT est absent
    quand le test est lancé seul. Le context manager valide la
    transaction à la sortie du bloc. La ligne est contrôlée avant le
    redémarrage, puis après. Le nettoyage a lieu même si une assertion
    échoue.
    """
    created = False
    try:
        try:
            with connect(integration_settings) as connection:
                connection.execute("DROP TABLE IF EXISTS persistence_probe")
                connection.execute(
                    """
                    CREATE TABLE persistence_probe (
                        id integer PRIMARY KEY,
                        note text NOT NULL
                    )
                    """
                )
                connection.execute(
                    "INSERT INTO persistence_probe (id, note) VALUES (%s, %s)",
                    (1, PROBE_NOTE),
                )
            created = True
        except DatabaseConnectionError as exc:
            pytest.fail(
                "Le service PostgreSQL est indisponible. "
                "Depuis universal-mlops : docker compose up -d. "
                "Le volume postgres_data n'a pas été supprimé. "
                f"Message : {exc}"
            )

        with connect(integration_settings) as connection:
            before = connection.execute(
                "SELECT id, note FROM persistence_probe WHERE id = %s",
                (1,),
            ).fetchone()
        assert before == (1, PROBE_NOTE)

        compose_file = REPO_ROOT / "docker-compose.yml"
        if not compose_file.is_file():
            pytest.fail(
                "docker-compose.yml est absent. "
                "Le redémarrage n'a pas été lancé "
                "et le volume postgres_data n'a pas été supprimé."
            )

        completed = subprocess.run(
            [
                "docker",
                "compose",
                "--file",
                str(compose_file),
                "restart",
                "postgres",
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode != 0:
            detail = completed.stderr.strip() or completed.stdout.strip()
            pytest.fail(
                "docker compose restart postgres a échoué. "
                "Aucune commande down -v n'a été lancée. "
                f"Code {completed.returncode}. {detail}"
            )

        deadline = time.monotonic() + RESTART_DEADLINE_SECONDS
        after = None
        while time.monotonic() < deadline:
            try:
                with connect(integration_settings) as connection:
                    after = connection.execute(
                        "SELECT id, note FROM persistence_probe WHERE id = %s",
                        (1,),
                    ).fetchone()
            except DatabaseConnectionError:
                time.sleep(1)
                continue
            break
        else:
            pytest.fail(
                "PostgreSQL n'a pas accepté de connexion dans les "
                f"{RESTART_DEADLINE_SECONDS} secondes après le redémarrage. "
                "Le volume postgres_data n'a pas été supprimé."
            )

        assert after == (1, PROBE_NOTE)
    finally:
        if created:
            try:
                _drop_probe(integration_settings)
            except DatabaseConnectionError as exc:
                pytest.fail(
                    "Impossible de supprimer persistence_probe. "
                    "Le volume postgres_data n'a pas été supprimé. "
                    f"Message : {exc}"
                )
