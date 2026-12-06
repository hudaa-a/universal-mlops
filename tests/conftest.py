"""Fixtures communes.

Les tests unitaires reçoivent un environnement vidé de toute variable
POSTGRES_*. Le fichier .env n'est pas lu pour eux.

Le fichier .env n'est chargé que si un test d'intégration demande
explicitement integration_settings.
"""

from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

POSTGRES_VARIABLES = (
    "POSTGRES_HOST",
    "POSTGRES_PORT",
    "POSTGRES_USER",
    "POSTGRES_PASSWORD",
    "POSTGRES_DB",
)


@pytest.fixture
def isolated_postgres_env(monkeypatch):
    """Enlève les variables PostgreSQL du processus, puis les restaure."""
    for name in POSTGRES_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


@pytest.fixture
def assert_secret_hidden():
    """Échoue sans recopier le mot de passe dans le message de Pytest."""

    def check(secret: str, *texts: str) -> None:
        for text in texts:
            if secret and secret in text:
                pytest.fail("Un mot de passe apparaît dans une sortie de test.")

    return check


@pytest.fixture
def integration_settings():
    """Lit la configuration réelle après chargement du .env local."""
    env_file = REPO_ROOT / ".env"
    if not env_file.is_file():
        pytest.fail(
            "Fichier .env introuvable. "
            "Copie .env.example vers .env et définis le mot de passe local. "
            "Aucun volume n'a été supprimé."
        )
    try:
        from dotenv import load_dotenv
    except ImportError:
        pytest.fail(
            "python-dotenv n'est pas installé. "
            "Il est déclaré dans requirements.txt."
        )
    load_dotenv(env_file, override=False)
    from db.config import DatabaseConfigurationError, get_settings

    try:
        return get_settings()
    except DatabaseConfigurationError as exc:
        pytest.fail(
            "Configuration PostgreSQL inutilisable pour les tests "
            f"d'intégration : {exc}"
        )
