"""Routeur HTTP des datasets (métadonnées PostgreSQL + objets MinIO).

Couche d'adaptation uniquement : la logique métier reste dans
``datasets.service``. Aucun accès direct au repository, à PostgreSQL
ou à MinIO depuis ce module.

Limite d'upload API
-------------------
``MAX_UPLOAD_BYTES`` (100 MiB) borne la taille écrite sur disque temporaire
lors de ``POST /datasets``. Le flux est écrit par chunks (pas de lecture
intégrale en mémoire). La validation format/checksum reste celle du service.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from uuid import UUID

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    Query,
    UploadFile,
    status,
)
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask

from api.dependencies import provide_minio_settings, provide_postgres_settings
from api.schemas.datasets import (
    DatasetListResponse,
    DatasetResponse,
    DatasetStatusFilter,
)
from api.serializers import serialize_dataset
from datasets.errors import DatasetRegistrationError
from datasets.repository import DatasetValidationError
from datasets.service import (
    download_dataset,
    get_dataset,
    list_datasets,
    register_dataset,
    verify_dataset,
)
from db.config import PostgresSettings
from storage.config import MinioSettings

router = APIRouter(prefix="/datasets", tags=["datasets"])

# Plafond API pour le corps multipart (écriture disque chunkée).
MAX_UPLOAD_BYTES = 100 * 1024 * 1024
_UPLOAD_CHUNK_SIZE = 1024 * 1024
_ALLOWED_UPLOAD_SUFFIXES = frozenset({".csv", ".parquet"})


def _safe_upload_filename(filename: str | None) -> str:
    """Conserve uniquement le basename ; refuse les noms vides."""
    if filename is None or not str(filename).strip():
        raise DatasetRegistrationError(
            "Nom de fichier d'upload manquant."
        )
    safe = Path(str(filename)).name.strip()
    if not safe or safe in {".", ".."}:
        raise DatasetRegistrationError(
            "Nom de fichier d'upload invalide."
        )
    if Path(safe).suffix.lower() not in _ALLOWED_UPLOAD_SUFFIXES:
        # DatasetValidationError → 422 via handlers PR0 (sans les modifier).
        raise DatasetValidationError(
            "Format non supporté : seuls .csv et .parquet sont acceptés."
        )
    return safe


def _write_upload_to_temp(upload: UploadFile, destination: Path) -> None:
    """Écrit l'upload par chunks jusqu'à ``MAX_UPLOAD_BYTES``."""
    total = 0
    with destination.open("wb") as handle:
        while True:
            chunk = upload.file.read(_UPLOAD_CHUNK_SIZE)
            if not chunk:
                break
            total += len(chunk)
            if total > MAX_UPLOAD_BYTES:
                raise DatasetRegistrationError(
                    f"Fichier trop volumineux : maximum "
                    f"{MAX_UPLOAD_BYTES} octets."
                )
            handle.write(chunk)


def _cleanup_paths(*paths: Path) -> None:
    for path in paths:
        try:
            if path.is_file():
                path.unlink(missing_ok=True)
            elif path.is_dir():
                path.rmdir()
        except OSError:
            pass


@router.post(
    "",
    response_model=DatasetResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Enregistrer un dataset",
)
def post_dataset(
    name: str = Form(..., min_length=1),
    file: UploadFile = File(...),
    bucket: str | None = Form(default=None),
    postgres_settings: PostgresSettings = Depends(provide_postgres_settings),
    minio_settings: MinioSettings = Depends(provide_minio_settings),
) -> DatasetResponse:
    safe_name = _safe_upload_filename(file.filename)
    tmp_dir = Path(tempfile.mkdtemp(prefix="mlops-api-upload-"))
    tmp_path = tmp_dir / safe_name
    try:
        _write_upload_to_temp(file, tmp_path)
        dataset = register_dataset(
            tmp_path,
            name=name,
            bucket=bucket,
            minio_settings=minio_settings,
            postgres_settings=postgres_settings,
        )
        return DatasetResponse.model_validate(serialize_dataset(dataset))
    finally:
        _cleanup_paths(tmp_path, tmp_dir)


@router.get(
    "",
    response_model=DatasetListResponse,
    summary="Lister les datasets",
)
def get_datasets(
    status_filter: DatasetStatusFilter | None = Query(
        default=None,
        alias="status",
        description="Filtre optionnel : pending, ready ou failed.",
    ),
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    postgres_settings: PostgresSettings = Depends(provide_postgres_settings),
) -> DatasetListResponse:
    datasets = list_datasets(
        status=status_filter,
        limit=limit,
        offset=offset,
        postgres_settings=postgres_settings,
    )
    items = [
        DatasetResponse.model_validate(serialize_dataset(item))
        for item in datasets
    ]
    return DatasetListResponse(items=items, limit=limit, offset=offset)


@router.get(
    "/{dataset_id}",
    response_model=DatasetResponse,
    summary="Lire un dataset",
)
def get_dataset_by_id(
    dataset_id: UUID,
    postgres_settings: PostgresSettings = Depends(provide_postgres_settings),
) -> DatasetResponse:
    dataset = get_dataset(dataset_id, postgres_settings=postgres_settings)
    return DatasetResponse.model_validate(serialize_dataset(dataset))


@router.post(
    "/{dataset_id}/verify",
    response_model=DatasetResponse,
    summary="Vérifier l'intégrité d'un dataset",
)
def post_verify_dataset(
    dataset_id: UUID,
    postgres_settings: PostgresSettings = Depends(provide_postgres_settings),
    minio_settings: MinioSettings = Depends(provide_minio_settings),
) -> DatasetResponse:
    dataset = verify_dataset(
        dataset_id,
        postgres_settings=postgres_settings,
        minio_settings=minio_settings,
    )
    return DatasetResponse.model_validate(serialize_dataset(dataset))


@router.get(
    "/{dataset_id}/download",
    summary="Télécharger un dataset",
    response_class=FileResponse,
)
def get_dataset_download(
    dataset_id: UUID,
    postgres_settings: PostgresSettings = Depends(provide_postgres_settings),
    minio_settings: MinioSettings = Depends(provide_minio_settings),
) -> FileResponse:
    # Métadonnées d'abord (404 / non-ready) avant d'allouer un temporaire.
    meta = get_dataset(dataset_id, postgres_settings=postgres_settings)
    safe_name = Path(meta.original_filename).name or "dataset.bin"
    tmp_dir = Path(tempfile.mkdtemp(prefix="mlops-api-download-"))
    tmp_path = tmp_dir / safe_name
    try:
        download_dataset(
            dataset_id,
            tmp_path,
            postgres_settings=postgres_settings,
            minio_settings=minio_settings,
        )
    except Exception:
        _cleanup_paths(tmp_path, tmp_dir)
        raise

    return FileResponse(
        path=tmp_path,
        filename=safe_name,
        media_type=meta.content_type or "application/octet-stream",
        background=BackgroundTask(_cleanup_paths, tmp_path, tmp_dir),
    )
