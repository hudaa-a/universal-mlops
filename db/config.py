"""Lecture de la configuration PostgreSQL depuis l'environnement."""

import os
from dataclasses import dataclass, field


class DatabaseConfigurationError(Exception):
    """Les variables d'environnement ne permettent pas d'ouvrir PostgreSQL.

    Le message cite le nom de la variable concernée, jamais sa valeur.
    """


@dataclass(frozen=True)
class PostgresSettings:
    """Paramètres de connexion déjà validés.

    ``password`` est exclu de l'affichage : un log ou une exception
    ne doit pas révéler le secret.
    """

    host: str
    port: int
    user: str
    password: str = field(repr=False)
    dbname: str

    def connection_kwargs(self) -> dict[str, object]:
        """Arguments attendus par ``psycopg.connect``.

        La variable d'environnement ``POSTGRES_DB`` correspond à
        l'argument ``dbname`` du pilote.
        """
        return {
            "host": self.host,
            "port": self.port,
            "user": self.user,
            "password": self.password,
            "dbname": self.dbname,
        }


def get_settings() -> PostgresSettings:
    """Construit ``PostgresSettings`` à partir des variables du processus.

    ``POSTGRES_USER``, ``POSTGRES_PASSWORD``, ``POSTGRES_DB`` et
    ``POSTGRES_PORT`` sont obligatoires. ``POSTGRES_HOST`` vaut
    ``127.0.0.1`` lorsqu'elle est absente ou vide, ce qui correspond
    au port publié sur la machine de développement.

    Cette fonction ne lit pas le fichier ``.env``. L'appelant charge
    ce fichier avant, si le processus n'a pas déjà reçu les variables.
    """
    host = os.environ.get("POSTGRES_HOST", "").strip() or "127.0.0.1"
    return PostgresSettings(
        host=host,
        port=_required_port("POSTGRES_PORT"),
        user=_required_text("POSTGRES_USER"),
        password=_required_secret("POSTGRES_PASSWORD"),
        dbname=_required_text("POSTGRES_DB"),
    )


def _required_text(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise DatabaseConfigurationError(
            f"Variable d'environnement absente ou vide : {name}."
        )
    return value


def _required_secret(name: str) -> str:
    """Lit un secret sans le tronquer : les espaces font partie de la valeur."""
    value = os.environ.get(name)
    if value is None or value == "":
        raise DatabaseConfigurationError(
            f"Variable d'environnement absente ou vide : {name}."
        )
    return value


def _required_port(name: str) -> int:
    raw_value = _required_text(name)
    try:
        port = int(raw_value)
    except ValueError as exc:
        raise DatabaseConfigurationError(
            f"{name} doit être un entier, valeur reçue : {raw_value!r}."
        ) from exc
    if not 1 <= port <= 65535:
        raise DatabaseConfigurationError(
            f"{name} doit être compris entre 1 et 65535, valeur reçue : {port}."
        )
    return port
