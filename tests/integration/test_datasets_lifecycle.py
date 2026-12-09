"""Tests d'intégration du cycle de vie Dataset (PostgreSQL + MinIO).

Utilisent les services Docker réels. Aucun mock du SDK ou de psycopg.
Marqueur integration : exclus de ``pytest`` seul.
Aucun ``docker compose down`` / ``down -v``.
Les objets vont dans ``TEST_BUCKET`` (mlops-tests), jamais le bucket datasets
de production locale. Chaque Dataset créé est enregistré auprès de
``cleanup_dataset``.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from datasets.errors import DatasetIntegrityError
from datasets.repository import list_datasets
from datasets.service import (
    download_dataset,
    get_dataset,
    register_dataset,
    verify_dataset,
)
from db.connection import connect
from storage.client import get_client, object_exists, remove_object
from tests.conftest import TEST_BUCKET

pytestmark = pytest.mark.integration


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fail_if_unavailable(exc: BaseException) -> None:
    pytest.fail(
        "PostgreSQL ou MinIO est indisponible. "
        "Depuis universal-mlops : docker compose up -d. "
        "Appliquer sql/001_datasets.sql si la table manque. "
        "Aucun volume n'a été supprimé. "
        f"Message : {exc}"
    )


def test_register_and_get_csv(
    sample_csv_file: Path,
    ensure_dataset_schema,
    cleanup_dataset,
    integration_settings,
    minio_integration_settings,
):
    """Enregistre un CSV réel, vérifie ready, métadonnées et objet MinIO."""
    try:
        dataset = register_dataset(
            sample_csv_file,
            name="integration-csv",
            bucket=TEST_BUCKET,
            postgres_settings=integration_settings,
            minio_settings=minio_integration_settings,
        )
    except Exception as exc:
        _fail_if_unavailable(exc)

    cleanup_dataset(dataset)

    assert dataset.id is not None
    assert dataset.status == "ready"
    assert dataset.format == "csv"
    assert dataset.bucket == TEST_BUCKET
    assert dataset.content_type == "text/csv"
    assert dataset.size_bytes == sample_csv_file.stat().st_size
    assert dataset.checksum_sha256 == _sha256(sample_csv_file)

    loaded = get_dataset(
        dataset.id, postgres_settings=integration_settings
    )
    assert loaded.id == dataset.id
    assert loaded.status == "ready"
    assert loaded.object_key == dataset.object_key

    client = get_client(minio_integration_settings)
    assert object_exists(
        client,
        dataset.object_key,
        bucket=TEST_BUCKET,
        settings=minio_integration_settings,
    )


def test_download_roundtrip(
    sample_csv_file: Path,
    tmp_path: Path,
    ensure_dataset_schema,
    cleanup_dataset,
    integration_settings,
    minio_integration_settings,
):
    """Téléchargement : octets et SHA-256 identiques à l'original."""
    try:
        dataset = register_dataset(
            sample_csv_file,
            name="integration-download",
            bucket=TEST_BUCKET,
            postgres_settings=integration_settings,
            minio_settings=minio_integration_settings,
        )
    except Exception as exc:
        _fail_if_unavailable(exc)

    cleanup_dataset(dataset)

    destination = tmp_path / "downloaded.csv"
    downloaded = download_dataset(
        dataset.id,
        destination,
        postgres_settings=integration_settings,
        minio_settings=minio_integration_settings,
    )

    assert downloaded == destination
    assert destination.read_bytes() == sample_csv_file.read_bytes()
    assert _sha256(destination) == dataset.checksum_sha256
    assert _sha256(destination) == _sha256(sample_csv_file)


def test_verify_after_register(
    sample_csv_file: Path,
    ensure_dataset_schema,
    cleanup_dataset,
    integration_settings,
    minio_integration_settings,
):
    """verify_dataset réussit pour un CSV freshly registered ready."""
    try:
        dataset = register_dataset(
            sample_csv_file,
            name="integration-verify",
            bucket=TEST_BUCKET,
            postgres_settings=integration_settings,
            minio_settings=minio_integration_settings,
        )
    except Exception as exc:
        _fail_if_unavailable(exc)

    cleanup_dataset(dataset)

    verified = verify_dataset(
        dataset.id,
        postgres_settings=integration_settings,
        minio_settings=minio_integration_settings,
    )
    assert verified.id == dataset.id
    assert verified.status == "ready"


def test_verify_fails_if_object_removed(
    sample_csv_file: Path,
    ensure_dataset_schema,
    cleanup_dataset,
    integration_settings,
    minio_integration_settings,
):
    """Objet MinIO supprimé → DatasetIntegrityError ; cleanup PG reste possible."""
    try:
        dataset = register_dataset(
            sample_csv_file,
            name="integration-missing-object",
            bucket=TEST_BUCKET,
            postgres_settings=integration_settings,
            minio_settings=minio_integration_settings,
        )
    except Exception as exc:
        _fail_if_unavailable(exc)

    cleanup_dataset(dataset)

    client = get_client(minio_integration_settings)
    remove_object(
        client,
        dataset.object_key,
        bucket=dataset.bucket,
        settings=minio_integration_settings,
        confirm=True,
    )
    assert not object_exists(
        client,
        dataset.object_key,
        bucket=dataset.bucket,
        settings=minio_integration_settings,
    )

    with pytest.raises(DatasetIntegrityError, match="absent"):
        verify_dataset(
            dataset.id,
            postgres_settings=integration_settings,
            minio_settings=minio_integration_settings,
        )


def test_register_parquet_extension(
    sample_parquet_file: Path,
    ensure_dataset_schema,
    cleanup_dataset,
    integration_settings,
    minio_integration_settings,
):
    """Fichier .parquet minimal : extension, content-type, ready.

    Le contenu n'est pas un Parquet valide (pas de PyArrow) ; le service
    n'exige que l'extension et stocke les octets tels quels.
    """
    try:
        dataset = register_dataset(
            sample_parquet_file,
            name="integration-parquet",
            bucket=TEST_BUCKET,
            postgres_settings=integration_settings,
            minio_settings=minio_integration_settings,
        )
    except Exception as exc:
        _fail_if_unavailable(exc)

    cleanup_dataset(dataset)

    assert dataset.status == "ready"
    assert dataset.format == "parquet"
    assert dataset.content_type == "application/vnd.apache.parquet"
    assert dataset.original_filename.endswith(".parquet")
    assert dataset.size_bytes == sample_parquet_file.stat().st_size
    assert dataset.checksum_sha256 == _sha256(sample_parquet_file)

    client = get_client(minio_integration_settings)
    assert object_exists(
        client,
        dataset.object_key,
        bucket=TEST_BUCKET,
        settings=minio_integration_settings,
    )


def test_list_includes_registered(
    sample_csv_file: Path,
    ensure_dataset_schema,
    cleanup_dataset,
    integration_settings,
    minio_integration_settings,
):
    """list_datasets(status='ready') contient le dataset nouvellement créé."""
    try:
        dataset = register_dataset(
            sample_csv_file,
            name="integration-list",
            bucket=TEST_BUCKET,
            postgres_settings=integration_settings,
            minio_settings=minio_integration_settings,
        )
    except Exception as exc:
        _fail_if_unavailable(exc)

    cleanup_dataset(dataset)

    with connect(integration_settings) as conn:
        rows = list_datasets(conn, status="ready", limit=100, offset=0)

    ids = {item.id for item in rows}
    assert dataset.id in ids
    matched = next(item for item in rows if item.id == dataset.id)
    assert matched.bucket == TEST_BUCKET
    assert matched.status == "ready"
