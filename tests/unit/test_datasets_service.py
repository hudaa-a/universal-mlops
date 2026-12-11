"""Tests unitaires de datasets.service avec PostgreSQL et MinIO simulés.

Les dépendances sont patchées dans ``datasets.service`` (lieu d'usage).
Aucun socket n'est ouvert. Les fichiers locaux utilisent ``tmp_path``.
"""

from __future__ import annotations

import hashlib
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, call, patch
from uuid import UUID, uuid4

import pytest

from datasets.errors import (
    DatasetIntegrityError,
    DatasetNotFoundError,
    DatasetRegistrationError,
    DatasetServiceError,
)
from datasets.models import Dataset
from datasets.repository import (
    DatasetConflictError,
    DatasetRepositoryError,
    DatasetValidationError,
)
from datasets.service import (
    download_dataset,
    get_dataset,
    register_dataset,
    verify_dataset,
)
from db.config import PostgresSettings
from storage.config import MinioSettings, StorageConfigurationError
from storage.client import StorageError

SENTINEL_PG = "sentinel-password-not-for-use"
SENTINEL_MINIO = "sentinel-secret-not-for-use"
STORAGE_UUID = UUID("11111111-1111-1111-1111-111111111111")
DATASET_ID = UUID("22222222-2222-2222-2222-222222222222")
CREATED_AT = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)


def _pg_settings() -> PostgresSettings:
    return PostgresSettings(
        host="127.0.0.1",
        port=5432,
        user="mlops_admin",
        password=SENTINEL_PG,
        dbname="mlops",
    )


def _minio_settings() -> MinioSettings:
    return MinioSettings(
        endpoint="127.0.0.1:9000",
        access_key="mlops_minio",
        secret_key=SENTINEL_MINIO,
        secure=False,
        bucket="mlops-tests",
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _dataset_from_file(
    path: Path,
    *,
    status: str = "pending",
    format_name: str | None = None,
    content_type: str | None = None,
    object_key: str | None = None,
) -> Dataset:
    fmt = format_name or (
        "parquet" if path.suffix.lower() == ".parquet" else "csv"
    )
    ctype = content_type or (
        "application/vnd.apache.parquet"
        if fmt == "parquet"
        else "text/csv"
    )
    key = object_key or f"datasets/{STORAGE_UUID}/{path.name}"
    return Dataset(
        id=DATASET_ID,
        name="unit-dataset",
        format=fmt,
        bucket="mlops-tests",
        object_key=key,
        original_filename=path.name,
        content_type=ctype,
        size_bytes=path.stat().st_size,
        checksum_sha256=_sha256(path),
        status=status,
        created_at=CREATED_AT,
        updated_at=CREATED_AT,
    )


@contextmanager
def _connect_yielding(conn: MagicMock):
    yield conn


def _patch_connect(conn: MagicMock):
    return patch(
        "datasets.service.connect",
        side_effect=lambda settings=None: _connect_yielding(conn),
    )


# ---------------------------------------------------------------------------
# register_dataset — succès
# ---------------------------------------------------------------------------


def test_register_dataset_csv_reaches_ready(sample_csv_file: Path):
    """CSV valide : pending → upload → ready, avec taille et checksum corrects."""
    pending = _dataset_from_file(sample_csv_file, status="pending")
    ready = Dataset(**{**pending.__dict__, "status": "ready"})
    conn = MagicMock()
    client = MagicMock()
    order: list[str] = []

    def _create(*args, **kwargs):
        order.append("create")
        return pending

    def _ensure(*args, **kwargs):
        order.append("ensure_bucket")
        return True

    def _upload(*args, **kwargs):
        order.append("upload_file")
        return pending.object_key

    def _exists(*args, **kwargs):
        order.append("object_exists")
        return True

    def _update(*args, **kwargs):
        order.append("update_ready")
        return ready

    with (
        _patch_connect(conn),
        patch("datasets.service.create", side_effect=_create) as create_mock,
        patch("datasets.service.update_status", side_effect=_update) as update_mock,
        patch("datasets.service.get_client", return_value=client),
        patch("datasets.service.ensure_bucket", side_effect=_ensure),
        patch("datasets.service.upload_file", side_effect=_upload) as upload_mock,
        patch("datasets.service.object_exists", side_effect=_exists),
        patch("datasets.service.uuid4", return_value=STORAGE_UUID),
        patch("datasets.service.remove_object") as remove_mock,
    ):
        result = register_dataset(
            sample_csv_file,
            name="unit-dataset",
            bucket="mlops-tests",
            minio_settings=_minio_settings(),
            postgres_settings=_pg_settings(),
        )

    assert result.status == "ready"
    assert result.size_bytes == sample_csv_file.stat().st_size
    assert result.checksum_sha256 == _sha256(sample_csv_file)
    assert result.object_key == f"datasets/{STORAGE_UUID}/sample.csv"
    assert result.content_type == "text/csv"

    assert create_mock.call_args.kwargs["status"] == "pending"
    assert create_mock.call_args.kwargs["checksum_sha256"] == _sha256(
        sample_csv_file
    )
    assert upload_mock.call_args.kwargs["content_type"] == "text/csv"
    assert update_mock.call_args == call(conn, DATASET_ID, "ready")
    remove_mock.assert_not_called()
    assert order == [
        "create",
        "ensure_bucket",
        "upload_file",
        "object_exists",
        "update_ready",
    ]


def test_register_dataset_parquet_content_type(sample_parquet_file: Path):
    """Extension .parquet → content-type application/vnd.apache.parquet."""
    pending = _dataset_from_file(sample_parquet_file, status="pending")
    ready = Dataset(**{**pending.__dict__, "status": "ready"})
    conn = MagicMock()

    with (
        _patch_connect(conn),
        patch("datasets.service.create", return_value=pending) as create_mock,
        patch("datasets.service.update_status", return_value=ready),
        patch("datasets.service.get_client", return_value=MagicMock()),
        patch("datasets.service.ensure_bucket"),
        patch("datasets.service.upload_file") as upload_mock,
        patch("datasets.service.object_exists", return_value=True),
        patch("datasets.service.uuid4", return_value=STORAGE_UUID),
    ):
        result = register_dataset(
            sample_parquet_file,
            name="unit-parquet",
            bucket="mlops-tests",
            minio_settings=_minio_settings(),
            postgres_settings=_pg_settings(),
        )

    assert result.format == "parquet"
    assert create_mock.call_args.kwargs["content_type"] == (
        "application/vnd.apache.parquet"
    )
    assert upload_mock.call_args.kwargs["content_type"] == (
        "application/vnd.apache.parquet"
    )


# ---------------------------------------------------------------------------
# register_dataset — négatifs et compensation
# ---------------------------------------------------------------------------


def test_register_missing_file(tmp_path: Path):
    """Fichier absent → DatasetRegistrationError, sans SQL ni MinIO."""
    missing = tmp_path / "absent.csv"
    with (
        patch("datasets.service.create") as create_mock,
        patch("datasets.service.upload_file") as upload_mock,
    ):
        with pytest.raises(DatasetRegistrationError, match="introuvable"):
            register_dataset(
                missing,
                name="x",
                postgres_settings=_pg_settings(),
                minio_settings=_minio_settings(),
            )
    create_mock.assert_not_called()
    upload_mock.assert_not_called()


def test_register_directory_rejected(tmp_path: Path):
    """Un répertoire n'est pas un fichier régulier."""
    directory = tmp_path / "dir"
    directory.mkdir()
    with pytest.raises(DatasetRegistrationError, match="fichier régulier"):
        register_dataset(
            directory,
            name="x",
            postgres_settings=_pg_settings(),
            minio_settings=_minio_settings(),
        )


def test_register_unsupported_extension(tmp_path: Path):
    """Extension hors csv/parquet refusée avant insertion."""
    path = tmp_path / "notes.txt"
    path.write_text("hello", encoding="utf-8")
    with (
        patch("datasets.service.create") as create_mock,
        patch("datasets.service.upload_file") as upload_mock,
    ):
        with pytest.raises(DatasetRegistrationError, match="Format non supporté"):
            register_dataset(
                path,
                name="x",
                postgres_settings=_pg_settings(),
                minio_settings=_minio_settings(),
            )
    create_mock.assert_not_called()
    upload_mock.assert_not_called()


def test_register_postgres_insert_failure_skips_minio(sample_csv_file: Path):
    """Échec create → DatasetRegistrationError, upload non appelé."""
    conn = MagicMock()
    with (
        _patch_connect(conn),
        patch(
            "datasets.service.create",
            side_effect=DatasetRepositoryError("insert failed"),
        ),
        patch("datasets.service.upload_file") as upload_mock,
        patch("datasets.service.get_client") as get_client_mock,
    ):
        with pytest.raises(
            DatasetRegistrationError, match="métadonnées pending"
        ) as caught:
            register_dataset(
                sample_csv_file,
                name="x",
                bucket="mlops-tests",
                postgres_settings=_pg_settings(),
                minio_settings=_minio_settings(),
            )

    assert isinstance(caught.value.__cause__, DatasetRepositoryError)
    upload_mock.assert_not_called()
    get_client_mock.assert_not_called()


def test_register_conflict_skips_minio(sample_csv_file: Path):
    """DatasetConflictError à l'insert se propage (pas d'upload MinIO)."""
    conn = MagicMock()
    with (
        _patch_connect(conn),
        patch(
            "datasets.service.create",
            side_effect=DatasetConflictError("duplicate"),
        ),
        patch("datasets.service.upload_file") as upload_mock,
        patch("datasets.service.get_client") as get_client_mock,
    ):
        with pytest.raises(DatasetConflictError, match="duplicate"):
            register_dataset(
                sample_csv_file,
                name="x",
                bucket="mlops-tests",
                postgres_settings=_pg_settings(),
                minio_settings=_minio_settings(),
            )
    upload_mock.assert_not_called()
    get_client_mock.assert_not_called()


def test_register_validation_error_skips_minio(sample_csv_file: Path):
    """DatasetValidationError à l'insert se propage (pas d'upload MinIO)."""
    conn = MagicMock()
    with (
        _patch_connect(conn),
        patch(
            "datasets.service.create",
            side_effect=DatasetValidationError("name est obligatoire."),
        ),
        patch("datasets.service.upload_file") as upload_mock,
        patch("datasets.service.get_client") as get_client_mock,
    ):
        with pytest.raises(DatasetValidationError, match="name"):
            register_dataset(
                sample_csv_file,
                name="x",
                bucket="mlops-tests",
                postgres_settings=_pg_settings(),
                minio_settings=_minio_settings(),
            )
    upload_mock.assert_not_called()
    get_client_mock.assert_not_called()


def test_register_minio_client_failure_compensates(sample_csv_file: Path):
    """Échec get_client après pending → compensation failed + message."""
    pending = _dataset_from_file(sample_csv_file, status="pending")
    conn = MagicMock()
    update_mock = MagicMock(return_value=Dataset(**{**pending.__dict__, "status": "failed"}))

    with (
        _patch_connect(conn),
        patch("datasets.service.create", return_value=pending),
        patch("datasets.service.update_status", update_mock),
        patch(
            "datasets.service.get_client",
            side_effect=StorageConfigurationError("bad minio config"),
        ),
        patch("datasets.service.upload_file") as upload_mock,
        patch("datasets.service.object_exists", return_value=False),
        patch("datasets.service.remove_object") as remove_mock,
        patch("datasets.service.uuid4", return_value=STORAGE_UUID),
    ):
        with pytest.raises(DatasetRegistrationError, match="Compensation") as caught:
            register_dataset(
                sample_csv_file,
                name="x",
                bucket="mlops-tests",
                postgres_settings=_pg_settings(),
                minio_settings=_minio_settings(),
            )

    upload_mock.assert_not_called()
    update_mock.assert_called_with(conn, DATASET_ID, "failed")
    assert "StorageConfigurationError" in str(caught.value)
    assert isinstance(caught.value.__cause__, StorageConfigurationError)
    # get_client a échoué : pas de remove possible dans ce tour MinIO
    # (compensation tente get_client à nouveau et note l'échec)


def test_register_ensure_bucket_failure_compensates(sample_csv_file: Path):
    """ensure_bucket échoue → compensation."""
    pending = _dataset_from_file(sample_csv_file, status="pending")
    conn = MagicMock()
    update_mock = MagicMock(
        return_value=Dataset(**{**pending.__dict__, "status": "failed"})
    )

    with (
        _patch_connect(conn),
        patch("datasets.service.create", return_value=pending),
        patch("datasets.service.update_status", update_mock),
        patch("datasets.service.get_client", return_value=MagicMock()),
        patch(
            "datasets.service.ensure_bucket",
            side_effect=StorageError("bucket failed"),
        ),
        patch("datasets.service.upload_file") as upload_mock,
        patch("datasets.service.object_exists", return_value=False),
        patch("datasets.service.remove_object"),
        patch("datasets.service.uuid4", return_value=STORAGE_UUID),
    ):
        with pytest.raises(DatasetRegistrationError) as caught:
            register_dataset(
                sample_csv_file,
                name="x",
                bucket="mlops-tests",
                postgres_settings=_pg_settings(),
                minio_settings=_minio_settings(),
            )

    upload_mock.assert_not_called()
    update_mock.assert_called_with(conn, DATASET_ID, "failed")
    assert isinstance(caught.value.__cause__, StorageError)


def test_register_upload_failure_compensates_and_removes(
    sample_csv_file: Path,
):
    """Upload échoue → failed + tentative remove si objet présent."""
    pending = _dataset_from_file(sample_csv_file, status="pending")
    conn = MagicMock()
    update_mock = MagicMock(
        return_value=Dataset(**{**pending.__dict__, "status": "failed"})
    )
    # compensation: object_exists True puis False après remove
    exists_mock = MagicMock(side_effect=[True, False])

    with (
        _patch_connect(conn),
        patch("datasets.service.create", return_value=pending),
        patch("datasets.service.update_status", update_mock),
        patch("datasets.service.get_client", return_value=MagicMock()),
        patch("datasets.service.ensure_bucket", return_value=True),
        patch(
            "datasets.service.upload_file",
            side_effect=StorageError("upload failed"),
        ),
        patch("datasets.service.object_exists", exists_mock),
        patch("datasets.service.remove_object") as remove_mock,
        patch("datasets.service.uuid4", return_value=STORAGE_UUID),
    ):
        with pytest.raises(DatasetRegistrationError, match="Compensation") as caught:
            register_dataset(
                sample_csv_file,
                name="x",
                bucket="mlops-tests",
                postgres_settings=_pg_settings(),
                minio_settings=_minio_settings(),
            )

    update_mock.assert_called_with(conn, DATASET_ID, "failed")
    remove_mock.assert_called_once()
    assert remove_mock.call_args.kwargs["confirm"] is True
    assert "objet MinIO supprimé" in str(caught.value)
    assert isinstance(caught.value.__cause__, StorageError)


def test_register_object_missing_after_upload_compensates(
    sample_csv_file: Path,
):
    """object_exists False après upload → StorageError puis compensation."""
    pending = _dataset_from_file(sample_csv_file, status="pending")
    conn = MagicMock()
    update_mock = MagicMock(
        return_value=Dataset(**{**pending.__dict__, "status": "failed"})
    )
    # upload path: exists False → raise ; compensation: exists False → rien à supprimer
    exists_mock = MagicMock(return_value=False)

    with (
        _patch_connect(conn),
        patch("datasets.service.create", return_value=pending),
        patch("datasets.service.update_status", update_mock),
        patch("datasets.service.get_client", return_value=MagicMock()),
        patch("datasets.service.ensure_bucket", return_value=True),
        patch("datasets.service.upload_file", return_value=pending.object_key),
        patch("datasets.service.object_exists", exists_mock),
        patch("datasets.service.remove_object") as remove_mock,
        patch("datasets.service.uuid4", return_value=STORAGE_UUID),
    ):
        with pytest.raises(DatasetRegistrationError) as caught:
            register_dataset(
                sample_csv_file,
                name="x",
                bucket="mlops-tests",
                postgres_settings=_pg_settings(),
                minio_settings=_minio_settings(),
            )

    update_mock.assert_called_with(conn, DATASET_ID, "failed")
    remove_mock.assert_not_called()
    assert "aucun objet MinIO à supprimer" in str(caught.value)
    assert isinstance(caught.value.__cause__, StorageError)


def test_register_ready_update_failure_compensates(sample_csv_file: Path):
    """Échec update_status(ready) → compensation failed."""
    pending = _dataset_from_file(sample_csv_file, status="pending")
    conn = MagicMock()
    update_mock = MagicMock(
        side_effect=[
            DatasetRepositoryError("ready failed"),
            Dataset(**{**pending.__dict__, "status": "failed"}),
        ]
    )

    with (
        _patch_connect(conn),
        patch("datasets.service.create", return_value=pending),
        patch("datasets.service.update_status", update_mock),
        patch("datasets.service.get_client", return_value=MagicMock()),
        patch("datasets.service.ensure_bucket", return_value=True),
        patch("datasets.service.upload_file", return_value=pending.object_key),
        patch("datasets.service.object_exists", return_value=True),
        patch("datasets.service.remove_object") as remove_mock,
        patch("datasets.service.uuid4", return_value=STORAGE_UUID),
    ):
        with pytest.raises(DatasetRegistrationError) as caught:
            register_dataset(
                sample_csv_file,
                name="x",
                bucket="mlops-tests",
                postgres_settings=_pg_settings(),
                minio_settings=_minio_settings(),
            )

    assert update_mock.call_args_list[0] == call(conn, DATASET_ID, "ready")
    assert update_mock.call_args_list[1] == call(conn, DATASET_ID, "failed")
    remove_mock.assert_called_once()
    assert isinstance(caught.value.__cause__, DatasetRepositoryError)


def test_register_ready_none_compensates(sample_csv_file: Path):
    """update_status(ready) renvoie None → compensation."""
    pending = _dataset_from_file(sample_csv_file, status="pending")
    conn = MagicMock()
    update_mock = MagicMock(
        side_effect=[
            None,
            Dataset(**{**pending.__dict__, "status": "failed"}),
        ]
    )

    with (
        _patch_connect(conn),
        patch("datasets.service.create", return_value=pending),
        patch("datasets.service.update_status", update_mock),
        patch("datasets.service.get_client", return_value=MagicMock()),
        patch("datasets.service.ensure_bucket", return_value=True),
        patch("datasets.service.upload_file", return_value=pending.object_key),
        patch(
            "datasets.service.object_exists",
            side_effect=[True, True, False],
        ),
        patch("datasets.service.remove_object"),
        patch("datasets.service.uuid4", return_value=STORAGE_UUID),
    ):
        with pytest.raises(DatasetRegistrationError, match="Compensation") as caught:
            register_dataset(
                sample_csv_file,
                name="x",
                bucket="mlops-tests",
                postgres_settings=_pg_settings(),
                minio_settings=_minio_settings(),
            )

    assert update_mock.call_args_list[1] == call(conn, DATASET_ID, "failed")
    assert isinstance(caught.value.__cause__, DatasetRegistrationError)
    assert "introuvable" in str(caught.value.__cause__)


def test_register_compensation_failed_status_update_still_tries_minio(
    sample_csv_file: Path,
):
    """Échec update_status(failed) n'empêche pas la compensation MinIO."""
    pending = _dataset_from_file(sample_csv_file, status="pending")
    conn = MagicMock()
    update_mock = MagicMock(
        side_effect=DatasetRepositoryError("cannot mark failed")
    )

    with (
        _patch_connect(conn),
        patch("datasets.service.create", return_value=pending),
        patch("datasets.service.update_status", update_mock),
        patch("datasets.service.get_client", return_value=MagicMock()),
        patch("datasets.service.ensure_bucket", return_value=True),
        patch(
            "datasets.service.upload_file",
            side_effect=StorageError("upload failed"),
        ),
        patch(
            "datasets.service.object_exists",
            side_effect=[True, False],
        ),
        patch("datasets.service.remove_object") as remove_mock,
        patch("datasets.service.uuid4", return_value=STORAGE_UUID),
    ):
        with pytest.raises(DatasetRegistrationError) as caught:
            register_dataset(
                sample_csv_file,
                name="x",
                bucket="mlops-tests",
                postgres_settings=_pg_settings(),
                minio_settings=_minio_settings(),
            )

    remove_mock.assert_called_once()
    assert "impossible de passer le statut à failed" in str(caught.value)
    assert "objet MinIO supprimé" in str(caught.value)


def test_register_compensation_minio_cleanup_failure(sample_csv_file: Path):
    """Échec remove_object pendant compensation → note orphelin, erreur levée."""
    pending = _dataset_from_file(sample_csv_file, status="pending")
    conn = MagicMock()
    update_mock = MagicMock(
        return_value=Dataset(**{**pending.__dict__, "status": "failed"})
    )

    with (
        _patch_connect(conn),
        patch("datasets.service.create", return_value=pending),
        patch("datasets.service.update_status", update_mock),
        patch("datasets.service.get_client", return_value=MagicMock()),
        patch("datasets.service.ensure_bucket", return_value=True),
        patch(
            "datasets.service.upload_file",
            side_effect=StorageError("upload failed"),
        ),
        patch("datasets.service.object_exists", return_value=True),
        patch(
            "datasets.service.remove_object",
            side_effect=StorageError("remove failed"),
        ),
        patch("datasets.service.uuid4", return_value=STORAGE_UUID),
    ):
        with pytest.raises(DatasetRegistrationError) as caught:
            register_dataset(
                sample_csv_file,
                name="x",
                bucket="mlops-tests",
                postgres_settings=_pg_settings(),
                minio_settings=_minio_settings(),
            )

    assert "compensation MinIO incomplète" in str(caught.value)
    assert "orphelin" in str(caught.value)


# ---------------------------------------------------------------------------
# get_dataset
# ---------------------------------------------------------------------------


def test_get_dataset_found(sample_csv_file: Path):
    """UUID connu renvoie le Dataset repository."""
    dataset = _dataset_from_file(sample_csv_file, status="ready")
    conn = MagicMock()
    with (
        _patch_connect(conn),
        patch("datasets.service.get_by_id", return_value=dataset) as get_mock,
    ):
        result = get_dataset(DATASET_ID, postgres_settings=_pg_settings())

    assert result is dataset
    get_mock.assert_called_once_with(conn, DATASET_ID)


def test_get_dataset_not_found():
    """UUID inconnu → DatasetNotFoundError."""
    conn = MagicMock()
    with (
        _patch_connect(conn),
        patch("datasets.service.get_by_id", return_value=None),
    ):
        with pytest.raises(DatasetNotFoundError, match=str(DATASET_ID)):
            get_dataset(DATASET_ID, postgres_settings=_pg_settings())


def test_get_dataset_rejects_non_uuid():
    """Identifiant non UUID → DatasetServiceError."""
    with pytest.raises(DatasetServiceError, match="UUID"):
        get_dataset("not-a-uuid", postgres_settings=_pg_settings())  # type: ignore[arg-type]


def test_get_dataset_repository_error():
    """DatasetRepositoryError → DatasetServiceError avec __cause__."""
    conn = MagicMock()
    with (
        _patch_connect(conn),
        patch(
            "datasets.service.get_by_id",
            side_effect=DatasetRepositoryError("read failed"),
        ),
    ):
        with pytest.raises(DatasetServiceError, match="métadonnées") as caught:
            get_dataset(DATASET_ID, postgres_settings=_pg_settings())
    assert isinstance(caught.value.__cause__, DatasetRepositoryError)


# ---------------------------------------------------------------------------
# download_dataset
# ---------------------------------------------------------------------------


def test_download_dataset_success(sample_csv_file: Path, tmp_path: Path):
    """Téléchargement prêt : destination remplacée après contrôles."""
    dataset = _dataset_from_file(sample_csv_file, status="ready")
    destination = tmp_path / "out" / "downloaded.csv"
    payload = sample_csv_file.read_bytes()

    def fake_download(client, key, dest, **kwargs):
        Path(dest).write_bytes(payload)

    conn = MagicMock()
    with (
        _patch_connect(conn),
        patch("datasets.service.get_by_id", return_value=dataset),
        patch("datasets.service.get_client", return_value=MagicMock()),
        patch("datasets.service.object_exists", return_value=True),
        patch("datasets.service.download_file", side_effect=fake_download),
    ):
        result = download_dataset(
            DATASET_ID,
            destination,
            postgres_settings=_pg_settings(),
            minio_settings=_minio_settings(),
        )

    assert result == destination
    assert destination.read_bytes() == payload


def test_download_rejects_non_ready(sample_csv_file: Path, tmp_path: Path):
    """Statut pending → DatasetIntegrityError."""
    dataset = _dataset_from_file(sample_csv_file, status="pending")
    conn = MagicMock()
    with (
        _patch_connect(conn),
        patch("datasets.service.get_by_id", return_value=dataset),
        patch("datasets.service.download_file") as download_mock,
    ):
        with pytest.raises(DatasetIntegrityError, match="pas ready"):
            download_dataset(
                DATASET_ID,
                tmp_path / "out.csv",
                postgres_settings=_pg_settings(),
                minio_settings=_minio_settings(),
            )
    download_mock.assert_not_called()


def test_download_size_mismatch_keeps_destination(
    sample_csv_file: Path, tmp_path: Path
):
    """Taille incohérente : destination existante inchangée, tmp nettoyé."""
    dataset = _dataset_from_file(sample_csv_file, status="ready")
    destination = tmp_path / "kept.csv"
    destination.write_text("original-destination", encoding="utf-8")

    def fake_download(client, key, dest, **kwargs):
        Path(dest).write_bytes(b"short")

    conn = MagicMock()
    with (
        _patch_connect(conn),
        patch("datasets.service.get_by_id", return_value=dataset),
        patch("datasets.service.get_client", return_value=MagicMock()),
        patch("datasets.service.object_exists", return_value=True),
        patch("datasets.service.download_file", side_effect=fake_download),
    ):
        with pytest.raises(DatasetIntegrityError, match="Taille"):
            download_dataset(
                DATASET_ID,
                destination,
                postgres_settings=_pg_settings(),
                minio_settings=_minio_settings(),
            )

    assert destination.read_text(encoding="utf-8") == "original-destination"
    leftovers = list(tmp_path.glob("mlops-dataset-dl-*"))
    assert leftovers == []


def test_download_checksum_mismatch_keeps_destination(
    sample_csv_file: Path, tmp_path: Path
):
    """Checksum faux : destination inchangée."""
    dataset = _dataset_from_file(sample_csv_file, status="ready")
    # Forcer un checksum métadonnées différent tout en gardant la taille
    wrong = Dataset(
        **{
            **dataset.__dict__,
            "checksum_sha256": "b" * 64,
        }
    )
    destination = tmp_path / "kept.csv"
    destination.write_text("original-destination", encoding="utf-8")
    payload = sample_csv_file.read_bytes()

    def fake_download(client, key, dest, **kwargs):
        Path(dest).write_bytes(payload)

    conn = MagicMock()
    with (
        _patch_connect(conn),
        patch("datasets.service.get_by_id", return_value=wrong),
        patch("datasets.service.get_client", return_value=MagicMock()),
        patch("datasets.service.object_exists", return_value=True),
        patch("datasets.service.download_file", side_effect=fake_download),
    ):
        with pytest.raises(DatasetIntegrityError, match="Checksum"):
            download_dataset(
                DATASET_ID,
                destination,
                postgres_settings=_pg_settings(),
                minio_settings=_minio_settings(),
            )

    assert destination.read_text(encoding="utf-8") == "original-destination"


def test_download_minio_failure(sample_csv_file: Path, tmp_path: Path):
    """StorageError au download → DatasetServiceError."""
    dataset = _dataset_from_file(sample_csv_file, status="ready")
    destination = tmp_path / "out.csv"
    conn = MagicMock()
    with (
        _patch_connect(conn),
        patch("datasets.service.get_by_id", return_value=dataset),
        patch("datasets.service.get_client", return_value=MagicMock()),
        patch("datasets.service.object_exists", return_value=True),
        patch(
            "datasets.service.download_file",
            side_effect=StorageError("download failed"),
        ),
    ):
        with pytest.raises(DatasetServiceError, match="Téléchargement") as caught:
            download_dataset(
                DATASET_ID,
                destination,
                postgres_settings=_pg_settings(),
                minio_settings=_minio_settings(),
            )
    assert isinstance(caught.value.__cause__, StorageError)
    assert not destination.exists()


def test_download_creates_parent_directory(
    sample_csv_file: Path, tmp_path: Path
):
    """Les répertoires parents de destination sont créés."""
    dataset = _dataset_from_file(sample_csv_file, status="ready")
    destination = tmp_path / "nested" / "dir" / "file.csv"
    payload = sample_csv_file.read_bytes()

    def fake_download(client, key, dest, **kwargs):
        Path(dest).write_bytes(payload)

    conn = MagicMock()
    with (
        _patch_connect(conn),
        patch("datasets.service.get_by_id", return_value=dataset),
        patch("datasets.service.get_client", return_value=MagicMock()),
        patch("datasets.service.object_exists", return_value=True),
        patch("datasets.service.download_file", side_effect=fake_download),
    ):
        result = download_dataset(
            DATASET_ID,
            destination,
            postgres_settings=_pg_settings(),
            minio_settings=_minio_settings(),
        )

    assert result.exists()
    assert destination.parent.is_dir()


def test_download_missing_object(sample_csv_file: Path, tmp_path: Path):
    """Objet MinIO absent → DatasetIntegrityError."""
    dataset = _dataset_from_file(sample_csv_file, status="ready")
    conn = MagicMock()
    with (
        _patch_connect(conn),
        patch("datasets.service.get_by_id", return_value=dataset),
        patch("datasets.service.get_client", return_value=MagicMock()),
        patch("datasets.service.object_exists", return_value=False),
        patch("datasets.service.download_file") as download_mock,
    ):
        with pytest.raises(DatasetIntegrityError, match="absent"):
            download_dataset(
                DATASET_ID,
                tmp_path / "out.csv",
                postgres_settings=_pg_settings(),
                minio_settings=_minio_settings(),
            )
    download_mock.assert_not_called()


# ---------------------------------------------------------------------------
# verify_dataset
# ---------------------------------------------------------------------------


def test_verify_dataset_ok(sample_csv_file: Path):
    """Dataset ready cohérent → retourne le même Dataset."""
    dataset = _dataset_from_file(sample_csv_file, status="ready")
    payload = sample_csv_file.read_bytes()

    def fake_download(client, key, dest, **kwargs):
        Path(dest).write_bytes(payload)

    conn = MagicMock()
    with (
        _patch_connect(conn),
        patch("datasets.service.get_by_id", return_value=dataset),
        patch("datasets.service.get_client", return_value=MagicMock()),
        patch("datasets.service.object_exists", return_value=True),
        patch("datasets.service.download_file", side_effect=fake_download),
    ):
        result = verify_dataset(
            DATASET_ID,
            postgres_settings=_pg_settings(),
            minio_settings=_minio_settings(),
        )

    assert result is dataset


def test_verify_missing_object(sample_csv_file: Path):
    """Objet absent → DatasetIntegrityError."""
    dataset = _dataset_from_file(sample_csv_file, status="ready")
    conn = MagicMock()
    with (
        _patch_connect(conn),
        patch("datasets.service.get_by_id", return_value=dataset),
        patch("datasets.service.get_client", return_value=MagicMock()),
        patch("datasets.service.object_exists", return_value=False),
    ):
        with pytest.raises(DatasetIntegrityError, match="absent"):
            verify_dataset(
                DATASET_ID,
                postgres_settings=_pg_settings(),
                minio_settings=_minio_settings(),
            )


@pytest.mark.parametrize("status", ["pending", "failed"])
def test_verify_rejects_non_ready(sample_csv_file: Path, status: str):
    """pending/failed → DatasetIntegrityError."""
    dataset = _dataset_from_file(sample_csv_file, status=status)
    conn = MagicMock()
    with (
        _patch_connect(conn),
        patch("datasets.service.get_by_id", return_value=dataset),
        patch("datasets.service.object_exists") as exists_mock,
    ):
        with pytest.raises(DatasetIntegrityError, match="pas ready"):
            verify_dataset(
                DATASET_ID,
                postgres_settings=_pg_settings(),
                minio_settings=_minio_settings(),
            )
    exists_mock.assert_not_called()


def test_verify_size_mismatch(sample_csv_file: Path):
    """Taille différente → DatasetIntegrityError."""
    dataset = _dataset_from_file(sample_csv_file, status="ready")

    def fake_download(client, key, dest, **kwargs):
        Path(dest).write_bytes(b"x")

    conn = MagicMock()
    with (
        _patch_connect(conn),
        patch("datasets.service.get_by_id", return_value=dataset),
        patch("datasets.service.get_client", return_value=MagicMock()),
        patch("datasets.service.object_exists", return_value=True),
        patch("datasets.service.download_file", side_effect=fake_download),
    ):
        with pytest.raises(DatasetIntegrityError, match="Taille"):
            verify_dataset(
                DATASET_ID,
                postgres_settings=_pg_settings(),
                minio_settings=_minio_settings(),
            )


def test_verify_checksum_mismatch(sample_csv_file: Path):
    """Checksum différent → DatasetIntegrityError."""
    dataset = _dataset_from_file(sample_csv_file, status="ready")
    wrong = Dataset(**{**dataset.__dict__, "checksum_sha256": "c" * 64})
    payload = sample_csv_file.read_bytes()

    def fake_download(client, key, dest, **kwargs):
        Path(dest).write_bytes(payload)

    conn = MagicMock()
    with (
        _patch_connect(conn),
        patch("datasets.service.get_by_id", return_value=wrong),
        patch("datasets.service.get_client", return_value=MagicMock()),
        patch("datasets.service.object_exists", return_value=True),
        patch("datasets.service.download_file", side_effect=fake_download),
    ):
        with pytest.raises(DatasetIntegrityError, match="Checksum"):
            verify_dataset(
                DATASET_ID,
                postgres_settings=_pg_settings(),
                minio_settings=_minio_settings(),
            )


def test_verify_object_exists_storage_error(sample_csv_file: Path):
    """StorageError sur object_exists → DatasetServiceError."""
    dataset = _dataset_from_file(sample_csv_file, status="ready")
    conn = MagicMock()
    with (
        _patch_connect(conn),
        patch("datasets.service.get_by_id", return_value=dataset),
        patch("datasets.service.get_client", return_value=MagicMock()),
        patch(
            "datasets.service.object_exists",
            side_effect=StorageError("stat failed"),
        ),
    ):
        with pytest.raises(DatasetServiceError, match="Vérification MinIO") as caught:
            verify_dataset(
                DATASET_ID,
                postgres_settings=_pg_settings(),
                minio_settings=_minio_settings(),
            )
    assert isinstance(caught.value.__cause__, StorageError)


def test_verify_download_storage_error(sample_csv_file: Path):
    """StorageError au téléchargement de vérification → DatasetServiceError."""
    dataset = _dataset_from_file(sample_csv_file, status="ready")
    conn = MagicMock()
    with (
        _patch_connect(conn),
        patch("datasets.service.get_by_id", return_value=dataset),
        patch("datasets.service.get_client", return_value=MagicMock()),
        patch("datasets.service.object_exists", return_value=True),
        patch(
            "datasets.service.download_file",
            side_effect=StorageError("dl failed"),
        ),
    ):
        with pytest.raises(
            DatasetServiceError, match="Téléchargement de vérification"
        ) as caught:
            verify_dataset(
                DATASET_ID,
                postgres_settings=_pg_settings(),
                minio_settings=_minio_settings(),
            )
    assert isinstance(caught.value.__cause__, StorageError)
