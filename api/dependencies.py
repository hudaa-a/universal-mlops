"""Fournisseurs de dépendances FastAPI (configuration injectable).

Les ``get_settings`` des packages existants lisent l'environnement du
processus. Ils ne chargent pas ``.env`` : le bord applicatif
(``create_app`` / lifespan) peut le faire avant.
"""

from __future__ import annotations

from db.config import PostgresSettings
from db.config import get_settings as get_postgres_settings
from storage.config import MinioSettings
from storage.config import get_settings as get_minio_settings
from tracking.config import MlflowSettings
from tracking.config import get_settings as get_mlflow_settings


def provide_postgres_settings() -> PostgresSettings:
    """Résout la configuration PostgreSQL pour injection FastAPI."""
    return get_postgres_settings()


def provide_minio_settings() -> MinioSettings:
    """Résout la configuration MinIO pour injection FastAPI."""
    return get_minio_settings()


def provide_mlflow_settings() -> MlflowSettings:
    """Résout la configuration Tracking MLflow pour injection FastAPI."""
    return get_mlflow_settings()
