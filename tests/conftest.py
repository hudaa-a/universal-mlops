"""Fixtures communes.

Les tests unitaires PostgreSQL reçoivent un environnement vidé de toute
variable POSTGRES_*. Les tests unitaires MinIO reçoivent un environnement
vidé de toute variable MINIO_*. Le fichier .env n'est pas lu pour eux.

Le fichier .env n'est chargé que si un test d'intégration demande
explicitement integration_settings ou minio_integration_settings.
"""

from pathlib import Path
from uuid import uuid4

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

# Bucket réservé aux tests. Jamais le bucket datasets de production locale
# pour les objets temporaires : le préfixe pytest/ isole les clés.
TEST_BUCKET = "mlops-tests"

POSTGRES_VARIABLES = (
    "POSTGRES_HOST",
    "POSTGRES_PORT",
    "POSTGRES_USER",
    "POSTGRES_PASSWORD",
    "POSTGRES_DB",
)

MINIO_VARIABLES = (
    "MINIO_HOST",
    "MINIO_API_PORT",
    "MINIO_ROOT_USER",
    "MINIO_ROOT_PASSWORD",
    "MINIO_SECURE",
    "MINIO_BUCKET",
    "MINIO_CONSOLE_PORT",
)


@pytest.fixture
def isolated_postgres_env(monkeypatch):
    """Enlève les variables PostgreSQL du processus, puis les restaure."""
    for name in POSTGRES_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


@pytest.fixture
def isolated_minio_env(monkeypatch):
    """Enlève les variables MinIO du processus, puis les restaure."""
    for name in MINIO_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


@pytest.fixture
def assert_secret_hidden():
    """Échoue sans recopier le secret dans le message de Pytest."""

    def check(secret: str, *texts: str) -> None:
        for text in texts:
            if secret and secret in text:
                pytest.fail("Un secret apparaît dans une sortie de test.")

    return check


@pytest.fixture
def integration_settings():
    """Lit la configuration PostgreSQL réelle après chargement du .env."""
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


@pytest.fixture
def minio_integration_settings():
    """Lit la configuration MinIO réelle après chargement du .env."""
    env_file = REPO_ROOT / ".env"
    if not env_file.is_file():
        pytest.fail(
            "Fichier .env introuvable. "
            "Copie .env.example vers .env et définis MINIO_ROOT_PASSWORD. "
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
    from storage.config import StorageConfigurationError, get_settings

    try:
        return get_settings()
    except StorageConfigurationError as exc:
        pytest.fail(
            "Configuration MinIO inutilisable pour les tests "
            f"d'intégration : {exc}"
        )


@pytest.fixture
def minio_test_prefix():
    """Préfixe unique pour les objets de test, sans collision entre runs."""
    return f"pytest/{uuid4().hex}/"
