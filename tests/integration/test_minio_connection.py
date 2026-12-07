"""Tests d'intégration du client MinIO.

Ils utilisent le SDK réel et le service démarré par Docker Compose.
Ils ne font pas partie de la commande pytest seule.
Aucun d'eux ne lance docker compose down, ni down -v.
Les objets créés portent un préfixe unique sous le bucket mlops-tests.
"""

from pathlib import Path

import pytest
from minio.error import S3Error

from storage.client import (
    StorageError,
    download_file,
    ensure_bucket,
    get_client,
    list_objects,
    object_exists,
    remove_object,
    upload_file,
)
from storage.config import MinioSettings
from tests.conftest import TEST_BUCKET

CSV_CONTENT = "id,label\n1,alpha\n2,beta\n"

pytestmark = pytest.mark.integration


def _fail_if_unavailable(exc: BaseException) -> None:
    pytest.fail(
        "Le service MinIO est indisponible. "
        "Depuis universal-mlops : docker compose up -d. "
        "Le volume minio_data n'a pas été supprimé. "
        f"Message : {exc}"
    )


def _cleanup(client, object_name: str, settings: MinioSettings) -> None:
    remove_object(
        client,
        object_name,
        bucket=TEST_BUCKET,
        settings=settings,
        confirm=True,
    )


def test_minio_connection_and_roundtrip(
    minio_integration_settings: MinioSettings,
    minio_test_prefix: str,
    tmp_path: Path,
    assert_secret_hidden,
):
    """Connexion, bucket de test, upload CSV, listage, téléchargement, nettoyage."""
    settings = minio_integration_settings
    client = get_client(settings)
    object_name = f"{minio_test_prefix}sample.csv"
    source = tmp_path / "sample.csv"
    source.write_text(CSV_CONTENT, encoding="utf-8")
    downloaded = tmp_path / "downloaded.csv"
    created = False

    try:
        try:
            ensure_bucket(client, TEST_BUCKET, settings=settings)
            upload_file(
                client,
                source,
                object_name=object_name,
                bucket=TEST_BUCKET,
                settings=settings,
                content_type="text/csv",
            )
            created = True
        except (StorageError, S3Error) as exc:
            _fail_if_unavailable(exc)

        assert object_exists(
            client, object_name, bucket=TEST_BUCKET, settings=settings
        )

        names = list_objects(
            client,
            bucket=TEST_BUCKET,
            prefix=minio_test_prefix,
            settings=settings,
        )
        assert object_name in names

        download_file(
            client,
            object_name,
            downloaded,
            bucket=TEST_BUCKET,
            settings=settings,
        )
        assert downloaded.read_text(encoding="utf-8") == CSV_CONTENT
        assert_secret_hidden(settings.secret_key, repr(settings))
    finally:
        if created:
            try:
                _cleanup(client, object_name, settings)
            except StorageError as exc:
                pytest.fail(
                    "Impossible de supprimer l'objet de test. "
                    "Le volume minio_data n'a pas été supprimé. "
                    f"Message : {exc}"
                )
            assert not object_exists(
                client, object_name, bucket=TEST_BUCKET, settings=settings
            )


def test_missing_object_is_reported_absent(
    minio_integration_settings: MinioSettings,
    minio_test_prefix: str,
):
    """Un objet jamais uploadé renvoie False, sans lever StorageError."""
    settings = minio_integration_settings
    client = get_client(settings)
    try:
        ensure_bucket(client, TEST_BUCKET, settings=settings)
        missing = f"{minio_test_prefix}absent.csv"
        assert (
            object_exists(
                client, missing, bucket=TEST_BUCKET, settings=settings
            )
            is False
        )
    except (StorageError, S3Error) as exc:
        _fail_if_unavailable(exc)


def test_remove_without_confirm_is_refused(
    minio_integration_settings: MinioSettings,
    minio_test_prefix: str,
    tmp_path: Path,
):
    """La garde confirm=False reste active contre un vrai serveur."""
    settings = minio_integration_settings
    client = get_client(settings)
    object_name = f"{minio_test_prefix}guard.csv"
    source = tmp_path / "guard.csv"
    source.write_text("x\n", encoding="utf-8")
    created = False

    try:
        try:
            ensure_bucket(client, TEST_BUCKET, settings=settings)
            upload_file(
                client,
                source,
                object_name=object_name,
                bucket=TEST_BUCKET,
                settings=settings,
            )
            created = True
        except (StorageError, S3Error) as exc:
            _fail_if_unavailable(exc)

        with pytest.raises(StorageError) as caught:
            remove_object(
                client,
                object_name,
                bucket=TEST_BUCKET,
                settings=settings,
            )
        assert "confirm=True" in str(caught.value)
        assert object_exists(
            client, object_name, bucket=TEST_BUCKET, settings=settings
        )
    finally:
        if created:
            _cleanup(client, object_name, settings)
