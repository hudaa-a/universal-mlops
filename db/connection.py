"""Ouverture et fermeture d'une connexion PostgreSQL."""

from collections.abc import Iterator
from contextlib import contextmanager

import psycopg
from psycopg import Connection

from db.config import PostgresSettings, get_settings

# Sur Windows, un port local fermé peut ne jamais répondre.
# Sans ce délai, libpq attend bien plus longtemps que le budget des tests.
CONNECT_TIMEOUT_SECONDS = 3


class DatabaseConnectionError(Exception):
    """La session PostgreSQL n'a pas pu être ouverte.

    L'exception d'origine du pilote reste accessible via ``__cause__``.
    Le message ne reprend pas le mot de passe.
    """


@contextmanager
def connect(
    settings: PostgresSettings | None = None,
) -> Iterator[Connection]:
    """Ouvre une connexion et garantit sa fermeture.

    Comportement :

    1. Résout la configuration : l'argument ``settings`` s'il est fourni,
       sinon ``get_settings()``.
    2. Ouvre la connexion avec ``autocommit`` désactivé, pour qu'une
       transaction explicite existe. L'attente d'ouverture est limitée
       à ``CONNECT_TIMEOUT_SECONDS`` secondes.
    3. Donne cette connexion à l'appelant. Les tests peuvent écrire
       ``conn.execute(...).fetchone()`` : ``execute`` appartient à la
       connexion psycopg 3 et renvoie un curseur, ``fetchone`` appartient
       à ce curseur.
    4. Si le bloc se termine sans exception, valide la transaction
       avec ``commit``.
    5. Si le bloc lève une exception, annule la transaction avec
       ``rollback``, puis laisse l'exception d'origine se propager.
       Un échec du ``rollback`` ne masque pas cette exception : la
       fermeture de session fera de toute façon annuler le travail
       non validé par PostgreSQL.
    6. Ferme la connexion dans tous les cas.

    Une erreur au moment de l'ouverture devient
    ``DatabaseConnectionError``. Une erreur de configuration reste
    ``DatabaseConfigurationError``. Une erreur SQL pendant le bloc
    reste une exception du pilote, afin que le test voie la cause.
    """
    resolved = get_settings() if settings is None else settings
    try:
        connection = psycopg.connect(
            **resolved.connection_kwargs(),
            connect_timeout=CONNECT_TIMEOUT_SECONDS,
        )
    except psycopg.Error as exc:
        raise DatabaseConnectionError(
            "Connexion à PostgreSQL impossible."
        ) from exc

    try:
        connection.autocommit = False
        yield connection
    except Exception:
        try:
            connection.rollback()
        except psycopg.Error:
            pass
        raise
    else:
        connection.commit()
    finally:
        connection.close()
