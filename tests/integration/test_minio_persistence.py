"""Persistance des objets après redémarrage du conteneur minio.

Ce test est isolé : il porte la marque persistence et ne part ni avec
pytest seul, ni avec la suite d'intégration ordinaire.

Commande qu'il exécute : docker compose restart minio.
Il ne lance jamais docker compose down, ni docker compose down -v.
Seul l'objet de test sous mlops-tests/pytest/... est supprimé.
À lancer seul, pas en parallèle avec d'autres tests MinIO.
"""

from __future__ import annotations

import subprocess
import time
from collections.abc import Callable
from pathlib import Path

import pytest
from minio import Minio
from minio.error import S3Error
from urllib3.exceptions import HTTPError as Urllib3HTTPError

from storage.client import (
    StorageError,
    download_file,
    ensure_bucket,
    get_client,
    object_exists,
    remove_object,
    upload_file,
)
from storage.config import MinioSettings
from tests.conftest import TEST_BUCKET

REPO_ROOT = Path(__file__).resolve().parents[2]
PROBE_CONTENT = "id,note\n1,marqueur avant redemarrage\n"
RESTART_DEADLINE_SECONDS = 60

# MinIO Python SDK talks HTTP via urllib3 (no botocore in this project).
# Transient types observed when the server is restarting / unreachable:
# MaxRetryError, ProtocolError, NewConnectionError (all under Urllib3HTTPError),
# plus stdlib ConnectionError / TimeoutError (and ConnectionRefusedError).
_TRANSIENT_CONNECTIVITY_TYPES: tuple[type[BaseException], ...] = (
    Urllib3HTTPError,
    ConnectionError,
    TimeoutError,
)

# S3 application errors that must not be retried as "MinIO still starting".
_PERMANENT_S3_CODES = frozenset(
    {
        "AccessDenied",
        "InvalidAccessKeyId",
        "SignatureDoesNotMatch",
        "InvalidArgument",
        "AuthorizationHeaderMalformed",
        "InvalidBucketName",
    }
)

pytestmark = [pytest.mark.integration, pytest.mark.persistence]


class ObjectMissingAfterRestartError(Exception):
    """MinIO answered but the probe object is absent (persistence failure)."""


class MinioRestartWaitTimeoutError(Exception):
    """Connectivity never recovered before the restart deadline."""


def _iter_exception_chain(exc: BaseException):
    """Yield ``exc`` then its ``__cause__`` / ``__context__`` chain."""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        yield current
        seen.add(id(current))
        nxt = current.__cause__
        if nxt is None:
            nxt = current.__context__
        current = nxt


def is_transient_minio_connectivity_error(exc: BaseException) -> bool:
    """Return True only for temporary transport failures during restart.

    Permanent S3 auth/config errors (and StorageError wrapping them) are
    not treated as transient. botocore is not used by ``storage.client``.
    """
    saw_permanent_s3 = False
    saw_transient = False
    for item in _iter_exception_chain(exc):
        if isinstance(item, S3Error) and item.code in _PERMANENT_S3_CODES:
            saw_permanent_s3 = True
        if isinstance(item, _TRANSIENT_CONNECTIVITY_TYPES):
            saw_transient = True
    if saw_permanent_s3:
        return False
    return saw_transient


def wait_for_object_after_minio_restart(
    *,
    settings: MinioSettings,
    object_name: str,
    bucket: str,
    deadline_seconds: float = RESTART_DEADLINE_SECONDS,
    sleep: Callable[[float], None] = time.sleep,
    monotonic: Callable[[], float] = time.monotonic,
    get_client_fn: Callable[[MinioSettings], Minio] = get_client,
    object_exists_fn: Callable[..., bool] = object_exists,
) -> Minio:
    """Poll until the object exists or fail with a clear error.

    - Retries only transient connectivity errors until ``deadline_seconds``.
    - On a successful MinIO response with ``exists is False``, raises
      ``ObjectMissingAfterRestartError`` (does not keep waiting).
    - Re-raises permanent auth/config/storage errors immediately.
    """
    deadline = monotonic() + deadline_seconds
    while monotonic() < deadline:
        try:
            client = get_client_fn(settings)
            exists = object_exists_fn(
                client,
                object_name,
                bucket=bucket,
                settings=settings,
            )
        except Exception as exc:
            if is_transient_minio_connectivity_error(exc):
                sleep(1)
                continue
            raise

        if exists:
            return client

        raise ObjectMissingAfterRestartError(
            "MinIO a répondu après le redémarrage mais l'objet "
            f"{bucket!r}/{object_name!r} est absent. "
            "Le volume minio_data n'a pas été supprimé."
        )

    raise MinioRestartWaitTimeoutError(
        "MinIO n'a pas accepté de lecture dans les "
        f"{deadline_seconds} secondes après le redémarrage. "
        "Le volume minio_data n'a pas été supprimé."
    )


def _cleanup(client: Minio, object_name: str, settings: MinioSettings) -> None:
    remove_object(
        client,
        object_name,
        bucket=TEST_BUCKET,
        settings=settings,
        confirm=True,
    )


def test_object_survives_minio_restart(
    minio_integration_settings: MinioSettings,
    minio_test_prefix: str,
    tmp_path: Path,
):
    """L'objet écrit avant restart minio est relu ensuite.

    minio_integration_settings charge le fichier .env. get_settings()
    ne le lit pas elle-même. Le nettoyage a lieu même si une assertion
    échoue. Le volume minio_data n'est jamais supprimé.
    """
    settings = minio_integration_settings
    client = get_client(settings)
    object_name = f"{minio_test_prefix}persistence_probe.csv"
    source = tmp_path / "persistence_probe.csv"
    source.write_text(PROBE_CONTENT, encoding="utf-8")
    downloaded = tmp_path / "after_restart.csv"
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
            pytest.fail(
                "Le service MinIO est indisponible. "
                "Depuis universal-mlops : docker compose up -d. "
                "Le volume minio_data n'a pas été supprimé. "
                f"Message : {exc}"
            )

        assert object_exists(
            client, object_name, bucket=TEST_BUCKET, settings=settings
        )

        compose_file = REPO_ROOT / "docker-compose.yml"
        if not compose_file.is_file():
            pytest.fail(
                "docker-compose.yml est absent. "
                "Le redémarrage n'a pas été lancé "
                "et le volume minio_data n'a pas été supprimé."
            )

        completed = subprocess.run(
            [
                "docker",
                "compose",
                "--file",
                str(compose_file),
                "restart",
                "minio",
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode != 0:
            detail = completed.stderr.strip() or completed.stdout.strip()
            pytest.fail(
                "docker compose restart minio a échoué. "
                "Aucune commande down -v n'a été lancée. "
                f"Code {completed.returncode}. {detail}"
            )

        try:
            client = wait_for_object_after_minio_restart(
                settings=settings,
                object_name=object_name,
                bucket=TEST_BUCKET,
            )
        except ObjectMissingAfterRestartError as exc:
            pytest.fail(str(exc))
        except MinioRestartWaitTimeoutError as exc:
            pytest.fail(str(exc))

        download_file(
            client,
            object_name,
            downloaded,
            bucket=TEST_BUCKET,
            settings=settings,
        )
        assert downloaded.read_text(encoding="utf-8") == PROBE_CONTENT
    finally:
        if created:
            try:
                client = get_client(settings)
                _cleanup(client, object_name, settings)
            except StorageError as exc:
                pytest.fail(
                    "Impossible de supprimer l'objet de test. "
                    "Le volume minio_data n'a pas été supprimé. "
                    f"Message : {exc}"
                )
