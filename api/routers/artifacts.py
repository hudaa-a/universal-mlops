"""Routeur HTTP des artefacts et modeles MLflow (proxy Tracking).

Couche d'adaptation uniquement : appelle model_artifacts.*.
Aucun MlflowClient, MinIO ou PostgreSQL depuis ce module.

Les uploads sont ecrits dans un repertoire temporaire puis passes
aux services (chemins locaux). Nettoyage systematique apres appel.
"""

from __future__ import annotations

import shutil
import tempfile
import zipfile
from pathlib import Path

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    Query,
    Response,
    UploadFile,
    status,
)
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask

from api.dependencies import provide_mlflow_settings
from api.schemas.artifacts import (
    ArtifactListResponse,
    FileInfoResponse,
    LogModelDirectoryResponse,
    RegisterLoggedModelRequest,
)
from api.schemas.registry import ModelVersionResponse
from api.serializers import serialize_file_info, serialize_model_version
from model_artifacts import (
    download_artifacts,
    list_artifacts,
    log_artifact,
    log_model_directory,
    register_logged_model,
)
from model_artifacts.errors import ModelArtifactValidationError
from tracking.config import MlflowSettings

router = APIRouter(prefix="/runs", tags=["artifacts"])

MAX_UPLOAD_BYTES = 100 * 1024 * 1024
_UPLOAD_CHUNK_SIZE = 1024 * 1024


def _safe_upload_filename(filename: str | None) -> str:
    if filename is None or not str(filename).strip():
        raise ModelArtifactValidationError(
            "Nom de fichier d'upload manquant."
        )
    safe = Path(str(filename)).name.strip()
    if not safe or safe in {".", ".."}:
        raise ModelArtifactValidationError(
            "Nom de fichier d'upload invalide."
        )
    return safe


def _write_upload_to_temp(upload: UploadFile, destination: Path) -> None:
    total = 0
    with destination.open("wb") as handle:
        while True:
            chunk = upload.file.read(_UPLOAD_CHUNK_SIZE)
            if not chunk:
                break
            total += len(chunk)
            if total > MAX_UPLOAD_BYTES:
                raise ModelArtifactValidationError(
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
                shutil.rmtree(path, ignore_errors=True)
        except OSError:
            pass


def _extract_zip_to_dir(zip_path: Path, destination: Path) -> None:
    try:
        with zipfile.ZipFile(zip_path, "r") as archive:
            archive.extractall(destination)
    except zipfile.BadZipFile as exc:
        raise ModelArtifactValidationError(
            "Archive zip invalide."
        ) from exc


@router.get(
    "/{run_id}/artifacts",
    response_model=ArtifactListResponse,
    summary="Lister les artefacts d'un run",
)
def get_run_artifacts(
    run_id: str,
    path: str | None = Query(default=None),
    settings: MlflowSettings = Depends(provide_mlflow_settings),
) -> ArtifactListResponse:
    items = list_artifacts(run_id, path=path, settings=settings)
    return ArtifactListResponse(
        items=[
            FileInfoResponse.model_validate(serialize_file_info(item))
            for item in items
        ]
    )


@router.post(
    "/{run_id}/artifacts",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Logger un fichier artefact",
    response_class=Response,
)
def post_run_artifact(
    run_id: str,
    file: UploadFile = File(...),
    artifact_path: str | None = Form(default=None),
    settings: MlflowSettings = Depends(provide_mlflow_settings),
) -> Response:
    safe_name = _safe_upload_filename(file.filename)
    tmp_dir = Path(tempfile.mkdtemp(prefix="mlops-api-artifact-"))
    tmp_path = tmp_dir / safe_name
    try:
        _write_upload_to_temp(file, tmp_path)
        log_artifact(
            run_id,
            str(tmp_path),
            artifact_path=artifact_path,
            settings=settings,
        )
    finally:
        _cleanup_paths(tmp_path, tmp_dir)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get(
    "/{run_id}/artifacts/download",
    summary="Telecharger un artefact fichier",
    response_class=FileResponse,
)
def get_run_artifact_download(
    run_id: str,
    path: str = Query(..., min_length=1),
    settings: MlflowSettings = Depends(provide_mlflow_settings),
) -> FileResponse:
    tmp_dir = Path(tempfile.mkdtemp(prefix="mlops-api-artifact-dl-"))
    try:
        local = download_artifacts(
            run_id,
            path,
            dst_path=str(tmp_dir),
            settings=settings,
        )
        local_path = Path(local)
        if local_path.is_dir():
            raise ModelArtifactValidationError(
                "Le telechargement HTTP ne supporte que les fichiers, "
                "pas les repertoires d'artefacts."
            )
        if not local_path.is_file():
            raise ModelArtifactValidationError(
                "Chemin d'artefact telecharge invalide."
            )
        filename = local_path.name
    except Exception:
        _cleanup_paths(tmp_dir)
        raise

    return FileResponse(
        path=local_path,
        filename=filename,
        media_type="application/octet-stream",
        background=BackgroundTask(_cleanup_paths, local_path, tmp_dir),
    )


@router.post(
    "/{run_id}/models",
    response_model=LogModelDirectoryResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Logger un repertoire modele MLflow (archive zip)",
)
def post_run_model_directory(
    run_id: str,
    file: UploadFile = File(...),
    artifact_path: str = Form(default="model"),
    settings: MlflowSettings = Depends(provide_mlflow_settings),
) -> LogModelDirectoryResponse:
    safe_name = _safe_upload_filename(file.filename)
    if not safe_name.lower().endswith(".zip"):
        raise ModelArtifactValidationError(
            "log_model_directory via l'API attend une archive zip "
            "contenant un fichier MLmodel a la racine."
        )

    tmp_root = Path(tempfile.mkdtemp(prefix="mlops-api-model-"))
    zip_path = tmp_root / safe_name
    extract_dir = tmp_root / "extracted"
    extract_dir.mkdir()
    try:
        _write_upload_to_temp(file, zip_path)
        _extract_zip_to_dir(zip_path, extract_dir)
        model_uri = log_model_directory(
            run_id,
            str(extract_dir),
            artifact_path=artifact_path,
            settings=settings,
        )
    finally:
        _cleanup_paths(tmp_root)
    return LogModelDirectoryResponse(model_uri=model_uri)


@router.post(
    "/{run_id}/models/register",
    response_model=ModelVersionResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Enregistrer un modele logge dans le Model Registry",
)
def post_register_logged_model(
    run_id: str,
    body: RegisterLoggedModelRequest,
    settings: MlflowSettings = Depends(provide_mlflow_settings),
) -> ModelVersionResponse:
    version = register_logged_model(
        run_id,
        model_uri=body.model_uri,
        artifact_path=body.artifact_path,
        registered_model_name=body.registered_model_name,
        await_creation_for=body.await_creation_for,
        tags=body.tags,
        description=body.description,
        settings=settings,
    )
    return ModelVersionResponse.model_validate(
        serialize_model_version(version)
    )
