"""Fournisseurs de dépendances FastAPI (configuration injectable).

Les ``get_settings`` des packages existants lisent l'environnement du
processus. Ils ne chargent pas ``.env`` : le bord applicatif
(``create_app`` / lifespan) peut le faire avant.
"""

from __future__ import annotations

import os
import secrets

from fastapi import Header, HTTPException, status

from db.config import PostgresSettings
from db.config import get_settings as get_postgres_settings
from storage.config import MinioSettings
from storage.config import get_settings as get_minio_settings
from tracking.config import MlflowSettings
from tracking.config import get_settings as get_mlflow_settings

# Env var for the decide endpoint. Never hardcode a production value.
APPROVAL_DECIDE_API_KEY_ENV = "APPROVAL_DECIDE_API_KEY"
APPROVAL_API_KEY_HEADER = "X-Approval-Api-Key"


def provide_postgres_settings() -> PostgresSettings:
    """Résout la configuration PostgreSQL pour injection FastAPI."""
    return get_postgres_settings()


def provide_minio_settings() -> MinioSettings:
    """Résout la configuration MinIO pour injection FastAPI."""
    return get_minio_settings()


def provide_mlflow_settings() -> MlflowSettings:
    """Résout la configuration Tracking MLflow pour injection FastAPI."""
    return get_mlflow_settings()


def get_approval_decide_api_key() -> str | None:
    """Return configured decide API key, or ``None`` if unset/blank."""
    raw = os.getenv(APPROVAL_DECIDE_API_KEY_ENV)
    if raw is None:
        return None
    cleaned = raw.strip()
    return cleaned or None


def require_approval_decide_api_key(
    x_approval_api_key: str | None = Header(
        default=None,
        alias=APPROVAL_API_KEY_HEADER,
    ),
) -> None:
    """Gate the decide endpoint with a server-configured API key.

    ``approver`` in the JSON body is audit-only and must never replace this
    check. If ``APPROVAL_DECIDE_API_KEY`` is unset, decide is refused (503).
    """
    expected = get_approval_decide_api_key()
    if expected is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "error": "configuration_error",
                "message": (
                    f"{APPROVAL_DECIDE_API_KEY_ENV} is not configured; "
                    "approval decisions are disabled."
                ),
            },
        )
    provided = (x_approval_api_key or "").strip()
    if not provided or not secrets.compare_digest(provided, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={
                "error": "unauthorized",
                "message": "Invalid or missing approval API key.",
            },
            headers={"WWW-Authenticate": APPROVAL_API_KEY_HEADER},
        )
