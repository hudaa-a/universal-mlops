"""Endpoints de liveness et de readiness."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, Response, status

from api.dependencies import (
    provide_minio_settings,
    provide_mlflow_settings,
    provide_postgres_settings,
)
from api.schemas.common import HealthResponse, ReadyResponse
from db.config import DatabaseConfigurationError, PostgresSettings
from db.connection import DatabaseConnectionError, connect
from storage.client import StorageError, bucket_exists, get_client
from storage.config import MinioSettings, StorageConfigurationError
from tracking.client import get_tracking_client
from tracking.config import MlflowSettings
from tracking.errors import TrackingConfigurationError, TrackingError

router = APIRouter(tags=["health"])

StatusValue = Literal["ok", "unavailable"]


def _check_postgres(settings: PostgresSettings) -> StatusValue:
    try:
        with connect(settings) as conn:
            conn.execute("SELECT 1")
        return "ok"
    except (DatabaseConnectionError, DatabaseConfigurationError):
        return "unavailable"
    except Exception:
        return "unavailable"


def _check_minio(settings: MinioSettings) -> StatusValue:
    try:
        client = get_client(settings)
        if not bucket_exists(client, settings=settings):
            return "unavailable"
        return "ok"
    except (StorageError, StorageConfigurationError):
        return "unavailable"
    except Exception:
        return "unavailable"


def _check_mlflow(settings: MlflowSettings) -> StatusValue:
    try:
        client = get_tracking_client(settings)
        client.search_experiments(max_results=1)
        return "ok"
    except (TrackingError, TrackingConfigurationError):
        return "unavailable"
    except Exception:
        return "unavailable"


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Liveness probe",
)
def get_health() -> HealthResponse:
    """Indique que le processus API répond (sans tester les dépendances)."""
    return HealthResponse(status="ok")


@router.get(
    "/ready",
    response_model=ReadyResponse,
    summary="Readiness probe",
    responses={
        503: {
            "model": ReadyResponse,
            "description": "Une ou plusieurs dépendances sont indisponibles.",
        },
    },
)
def get_ready(
    response: Response,
    postgres_settings: PostgresSettings = Depends(provide_postgres_settings),
    minio_settings: MinioSettings = Depends(provide_minio_settings),
    mlflow_settings: MlflowSettings = Depends(provide_mlflow_settings),
) -> ReadyResponse:
    """Vérifie PostgreSQL, le bucket MinIO et le Tracking Server MLflow."""
    body = ReadyResponse(
        postgres=_check_postgres(postgres_settings),
        minio=_check_minio(minio_settings),
        mlflow=_check_mlflow(mlflow_settings),
    )
    if (
        body.postgres != "ok"
        or body.minio != "ok"
        or body.mlflow != "ok"
    ):
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return body
