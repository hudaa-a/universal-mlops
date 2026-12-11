"""Tests unitaires du client MinIO avec un SDK simulé.

Aucun socket n'est ouvert : les méthodes du client Minio sont remplacées.
Les settings sont passés en argument, donc get_settings() et le fichier
.env ne participent pas à ces tests.
"""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from minio.error import S3Error

from storage.client import (
    StorageError,
    bucket_exists,
    download_file,
    ensure_bucket,
    get_client,
    list_objects,
    object_exists,
    remove_object,
    resolve_bucket,
    upload_file,
)
from storage.config import MinioSettings

SENTINEL_SECRET = "sentinel-secret-not-for-use"


def _settings(**overrides) -> MinioSettings:
    values = {
        "endpoint": "127.0.0.1:9000",
        "access_key": "mlops_minio",
        "secret_key": SENTINEL_SECRET,
        "secure": False,
        "bucket": "datasets",
    }
    values.update(overrides)
    return MinioSettings(**values)


def _s3_error(code: str = "InternalError") -> S3Error:
    return S3Error(
        MagicMock(name="response"),
        code,
        "simulated failure",
        "resource",
        "request-id",
        "host-id",
        "bucket",
    )


def test_get_client_passes_client_kwargs():
    """get_client() construit Minio avec les arguments de configuration."""
    settings = _settings()
    with patch("storage.client.Minio") as mocked:
        mocked.return_value = MagicMock(name="client")
        client = get_client(settings)

    mocked.assert_called_once_with(**settings.client_kwargs())
    assert client is mocked.return_value


def test_resolve_bucket_uses_default_then_validates():
    """Sans nom, le bucket de settings est pris. Un nom fourni est validé."""
    settings = _settings(bucket="datasets")
    assert resolve_bucket(None, settings) == "datasets"
    assert resolve_bucket("mlops-tests", settings) == "mlops-tests"


def test_bucket_exists_true_and_false():
    """bucket_exists() renvoie le booléen du SDK."""
    client = MagicMock()
    client.bucket_exists.side_effect = [True, False]
    settings = _settings()

    assert bucket_exists(client, "mlops-tests", settings=settings) is True
    assert bucket_exists(client, "mlops-tests", settings=settings) is False
    assert client.bucket_exists.call_count == 2


def test_bucket_exists_wraps_s3_error(assert_secret_hidden):
    """Une S3Error devient StorageError sans exposer le secret."""
    client = MagicMock()
    client.bucket_exists.side_effect = _s3_error()
    settings = _settings()

    with pytest.raises(StorageError) as caught:
        bucket_exists(client, "mlops-tests", settings=settings)

    assert "mlops-tests" in str(caught.value)
    assert isinstance(caught.value.__cause__, S3Error)
    assert_secret_hidden(SENTINEL_SECRET, str(caught.value))


def test_ensure_bucket_creates_when_missing():
    """ensure_bucket() crée le bucket absent et renvoie True."""
    client = MagicMock()
    client.bucket_exists.return_value = False
    settings = _settings()

    created = ensure_bucket(client, "mlops-tests", settings=settings)

    assert created is True
    client.make_bucket.assert_called_once_with("mlops-tests")


def test_ensure_bucket_skips_when_present():
    """ensure_bucket() ne recrée pas un bucket déjà présent."""
    client = MagicMock()
    client.bucket_exists.return_value = True
    settings = _settings()

    created = ensure_bucket(client, "mlops-tests", settings=settings)

    assert created is False
    client.make_bucket.assert_not_called()


@pytest.mark.parametrize(
    "code",
    ["BucketAlreadyExists", "BucketAlreadyOwnedByYou"],
)
def test_ensure_bucket_race_returns_false_when_accessible(code: str):
    """Course concurrente : already-exists + bucket accessible → False."""
    client = MagicMock()
    # Première vérif : absent ; après make_bucket en échec : accessible.
    client.bucket_exists.side_effect = [False, True]
    client.make_bucket.side_effect = _s3_error(code)
    settings = _settings()

    created = ensure_bucket(client, "mlops-tests", settings=settings)

    assert created is False
    assert client.bucket_exists.call_count == 2
    client.make_bucket.assert_called_once_with("mlops-tests")


@pytest.mark.parametrize(
    "code",
    ["BucketAlreadyExists", "BucketAlreadyOwnedByYou"],
)
def test_ensure_bucket_race_raises_when_not_accessible(code: str):
    """Already-exists mais bucket inaccessible ensuite → StorageError."""
    client = MagicMock()
    client.bucket_exists.side_effect = [False, False]
    client.make_bucket.side_effect = _s3_error(code)
    settings = _settings()

    with pytest.raises(StorageError) as caught:
        ensure_bucket(client, "mlops-tests", settings=settings)

    assert "mlops-tests" in str(caught.value)
    assert isinstance(caught.value.__cause__, S3Error)
    assert caught.value.__cause__.code == code


def test_ensure_bucket_race_raises_when_probe_fails():
    """Already-exists puis échec de bucket_exists (ex. AccessDenied)."""
    client = MagicMock()
    client.bucket_exists.side_effect = [
        False,
        _s3_error("AccessDenied"),
    ]
    client.make_bucket.side_effect = _s3_error("BucketAlreadyExists")
    settings = _settings()

    with pytest.raises(StorageError) as caught:
        ensure_bucket(client, "mlops-tests", settings=settings)

    assert isinstance(caught.value.__cause__, S3Error)
    assert caught.value.__cause__.code == "AccessDenied"


def test_ensure_bucket_unrelated_s3_error_is_wrapped():
    """Une erreur MinIO non liée à already-exists reste StorageError."""
    client = MagicMock()
    client.bucket_exists.return_value = False
    client.make_bucket.side_effect = _s3_error("InternalError")
    settings = _settings()

    with pytest.raises(StorageError) as caught:
        ensure_bucket(client, "mlops-tests", settings=settings)

    assert isinstance(caught.value.__cause__, S3Error)
    assert caught.value.__cause__.code == "InternalError"
    # Pas de seconde sonde : ce n'est pas un cas already-exists.
    assert client.bucket_exists.call_count == 1


def test_upload_file_uses_path_name_when_object_omitted(tmp_path):
    """Sans object_name, le nom de fichier local devient la clé."""
    source = tmp_path / "sample.csv"
    source.write_text("a,b\n1,2\n", encoding="utf-8")
    client = MagicMock()
    settings = _settings()

    key = upload_file(
        client,
        source,
        bucket="mlops-tests",
        settings=settings,
        content_type="text/csv",
    )

    assert key == "sample.csv"
    client.fput_object.assert_called_once_with(
        "mlops-tests",
        "sample.csv",
        str(source),
        content_type="text/csv",
    )


def test_upload_file_missing_local_file_raises():
    """Un chemin local absent lève StorageError avant tout appel réseau."""
    client = MagicMock()
    settings = _settings()

    with pytest.raises(StorageError) as caught:
        upload_file(
            client,
            Path("fichier-absent-pytest.csv"),
            bucket="mlops-tests",
            settings=settings,
        )

    assert "introuvable" in str(caught.value)
    client.fput_object.assert_not_called()


def test_upload_file_wraps_s3_error(tmp_path, assert_secret_hidden):
    """Une S3Error d'upload devient StorageError."""
    source = tmp_path / "sample.csv"
    source.write_text("x\n", encoding="utf-8")
    client = MagicMock()
    client.fput_object.side_effect = _s3_error()
    settings = _settings()

    with pytest.raises(StorageError) as caught:
        upload_file(
            client,
            source,
            object_name="pytest/sample.csv",
            bucket="mlops-tests",
            settings=settings,
        )

    assert "Upload impossible" in str(caught.value)
    assert_secret_hidden(SENTINEL_SECRET, str(caught.value))


def test_download_file_creates_parents_and_returns_path(tmp_path):
    """download_file() crée les dossiers parents puis appelle fget_object."""
    destination = tmp_path / "out" / "copy.csv"
    client = MagicMock()
    settings = _settings()

    result = download_file(
        client,
        "pytest/sample.csv",
        destination,
        bucket="mlops-tests",
        settings=settings,
    )

    assert result == destination
    assert destination.parent.is_dir()
    client.fget_object.assert_called_once_with(
        "mlops-tests",
        "pytest/sample.csv",
        str(destination),
    )


def test_object_exists_true_false_and_other_error():
    """object_exists() mappe NoSuchKey à False et les autres codes à StorageError."""
    client = MagicMock()
    settings = _settings()

    client.stat_object.return_value = MagicMock()
    assert object_exists(
        client, "pytest/a.csv", bucket="mlops-tests", settings=settings
    )

    client.stat_object.side_effect = _s3_error("NoSuchKey")
    assert (
        object_exists(
            client, "pytest/a.csv", bucket="mlops-tests", settings=settings
        )
        is False
    )

    client.stat_object.side_effect = _s3_error("AccessDenied")
    with pytest.raises(StorageError):
        object_exists(
            client, "pytest/a.csv", bucket="mlops-tests", settings=settings
        )


def test_list_objects_returns_names():
    """list_objects() extrait object_name et ignore les entrées vides."""
    client = MagicMock()
    first = MagicMock(object_name="pytest/a.csv")
    second = MagicMock(object_name=None)
    third = MagicMock(object_name="pytest/b.csv")
    client.list_objects.return_value = [first, second, third]
    settings = _settings()

    names = list_objects(
        client,
        bucket="mlops-tests",
        prefix="pytest/",
        settings=settings,
    )

    assert names == ["pytest/a.csv", "pytest/b.csv"]
    client.list_objects.assert_called_once_with(
        "mlops-tests",
        prefix="pytest/",
        recursive=True,
    )


def test_remove_object_requires_confirm():
    """Sans confirm=True, aucune suppression n'est tentée."""
    client = MagicMock()
    settings = _settings()

    with pytest.raises(StorageError) as caught:
        remove_object(
            client,
            "pytest/a.csv",
            bucket="mlops-tests",
            settings=settings,
        )

    assert "confirm=True" in str(caught.value)
    client.remove_object.assert_not_called()


def test_remove_object_with_confirm_calls_sdk():
    """Avec confirm=True, remove_object délègue au SDK."""
    client = MagicMock()
    settings = _settings()

    remove_object(
        client,
        "pytest/a.csv",
        bucket="mlops-tests",
        settings=settings,
        confirm=True,
    )

    client.remove_object.assert_called_once_with("mlops-tests", "pytest/a.csv")
