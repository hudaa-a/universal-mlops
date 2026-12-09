"""Fixtures communes.

Les tests unitaires PostgreSQL reçoivent un environnement vidé de toute
variable POSTGRES_*. Les tests unitaires MinIO reçoivent un environnement
vidé de toute variable MINIO_*. Les tests unitaires Tracking reçoivent
un environnement vidé de toute variable MLFLOW_* client. Le fichier
.env n'est pas lu pour eux.

Le fichier .env n'est chargé que si un test d'intégration demande
explicitement integration_settings, minio_integration_settings ou
mlflow_integration_settings.

Les fixtures Dataset (fichiers temporaires, schéma, nettoyage) réutilisent
les settings d'intégration existants. Le nettoyage cible uniquement un
id PostgreSQL et une clé MinIO enregistrés par le test.
"""

from __future__ import annotations

from pathlib import Path
from uuid import UUID, uuid4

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

# Variables client Tracking. Les secrets serveur (MLFLOW_POSTGRES_*,
# MLFLOW_S3_*) ne sont pas lus par tracking.get_settings() ; ils sont
# tout de même retirés des tests unitaires pour éviter toute fuite
# accidentelle depuis l'environnement du développeur.
MLFLOW_VARIABLES = (
    "MLFLOW_TRACKING_URI",
    "MLFLOW_PORT",
    "MLFLOW_POSTGRES_USER",
    "MLFLOW_POSTGRES_PASSWORD",
    "MLFLOW_POSTGRES_DB",
    "MLFLOW_ARTIFACT_BUCKET",
    "MLFLOW_S3_ACCESS_KEY",
    "MLFLOW_S3_SECRET_KEY",
)

# Contenu CSV générique : pas de schéma métier imposé.
_SAMPLE_CSV_TEXT = "id,value\n1,alpha\n2,beta\n"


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
def isolated_mlflow_env(monkeypatch):
    """Enlève les variables MLflow du processus, puis les restaure."""
    for name in MLFLOW_VARIABLES:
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


@pytest.fixture
def mlflow_integration_settings():
    """Lit MLFLOW_TRACKING_URI après chargement du .env."""
    env_file = REPO_ROOT / ".env"
    if not env_file.is_file():
        pytest.fail(
            "Fichier .env introuvable. "
            "Copie .env.example vers .env et définis MLFLOW_TRACKING_URI. "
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
    from tracking.config import TrackingConfigurationError, get_settings

    try:
        return get_settings()
    except TrackingConfigurationError as exc:
        pytest.fail(
            "Configuration MLflow inutilisable pour les tests "
            f"d'intégration : {exc}"
        )


@pytest.fixture
def cleanup_mlflow_experiment(mlflow_integration_settings):
    """Supprime uniquement les expériences MLflow enregistrées par le test.

    Usage ::

        experiment_id = create_experiment(...)
        cleanup_mlflow_experiment(experiment_id)

    ``delete_experiment`` est soft-delete côté MLflow. Aucune base ni
    bucket partagé n'est vidé.
    """
    import warnings

    tracked: list[str] = []

    def track(experiment_id: str) -> str:
        tracked.append(experiment_id)
        return experiment_id

    yield track

    from tracking.client import get_tracking_client

    client = get_tracking_client(mlflow_integration_settings)
    for experiment_id in reversed(tracked):
        try:
            client.delete_experiment(experiment_id)
        except Exception as exc:
            warnings.warn(
                "Nettoyage expérience MLflow incomplet "
                f"(experiment_id={experiment_id}): {exc}",
                stacklevel=1,
            )


@pytest.fixture
def sample_csv_file(tmp_path: Path) -> Path:
    """Fichier CSV temporaire générique pour les tests Dataset."""
    path = tmp_path / "sample.csv"
    path.write_text(_SAMPLE_CSV_TEXT, encoding="utf-8")
    return path


@pytest.fixture
def sample_parquet_file(tmp_path: Path) -> Path:
    """Fichier temporaire à extension .parquet, sans dépendance PyArrow.

    Sert uniquement à tester la détection d'extension et le content-type.
    Le contenu n'est pas un Parquet valide.
    """
    path = tmp_path / "sample.parquet"
    path.write_bytes(b"not-a-real-parquet-payload")
    return path


@pytest.fixture
def ensure_dataset_schema(integration_settings):
    """Vérifie que la table ``datasets`` existe, sans exécuter de migration.

    Échoue avec les commandes Compose documentées dans pytest.ini.
    """
    from db.connection import DatabaseConnectionError, connect

    try:
        with connect(integration_settings) as conn:
            row = conn.execute(
                """
                SELECT 1
                FROM information_schema.tables
                WHERE table_schema = 'public'
                  AND table_name = 'datasets'
                """
            ).fetchone()
    except DatabaseConnectionError as exc:
        pytest.fail(
            "Le service PostgreSQL est indisponible. "
            "Depuis universal-mlops : docker compose up -d. "
            "Le volume postgres_data n'a pas été supprimé. "
            f"Message : {exc}"
        )

    if row is None:
        pytest.fail(
            "Table datasets absente. Appliquer manuellement "
            "sql/001_datasets.sql (pas de migration automatique) : "
            "Get-Content .\\sql\\001_datasets.sql -Raw | "
            "docker compose exec -T postgres psql -U mlops_admin -d mlops. "
            "Vérification : docker compose exec -T postgres "
            'psql -U mlops_admin -d mlops -c "\\d datasets". '
            "Aucun volume n'a été supprimé."
        )


@pytest.fixture
def cleanup_dataset(integration_settings, minio_integration_settings):
    """Nettoie uniquement les datasets explicitement enregistrés par le test.

    Usage ::

        dataset = register_dataset(...)
        cleanup_dataset(dataset)

    Après le test (succès ou échec) : suppression PostgreSQL ciblée
    (id, bucket, object_key) puis ``remove_object`` sur la même clé.
    Les deux étapes sont indépendantes. Un échec de teardown émet un
    ``warning`` et ne masque pas le résultat du test.
    """
    import warnings

    tracked: list[tuple[UUID, str, str]] = []

    def track(dataset) -> object:
        tracked.append((dataset.id, dataset.bucket, dataset.object_key))
        return dataset

    yield track

    from db.connection import connect
    from storage.client import get_client, remove_object

    for dataset_id, bucket, object_key in reversed(tracked):
        try:
            with connect(integration_settings) as conn:
                conn.execute(
                    """
                    DELETE FROM datasets
                    WHERE id = %s
                      AND bucket = %s
                      AND object_key = %s
                    """,
                    (dataset_id, bucket, object_key),
                )
        except Exception as exc:
            warnings.warn(
                "Nettoyage PostgreSQL Dataset incomplet "
                f"(id={dataset_id}): {exc}",
                stacklevel=1,
            )

        try:
            client = get_client(minio_integration_settings)
            remove_object(
                client,
                object_key,
                bucket=bucket,
                settings=minio_integration_settings,
                confirm=True,
            )
        except Exception as exc:
            warnings.warn(
                "Nettoyage MinIO Dataset incomplet "
                f"(bucket={bucket!r}, object_key={object_key!r}): {exc}",
                stacklevel=1,
            )
