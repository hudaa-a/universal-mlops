"""Persistance des objets après redémarrage du conteneur minio.

Ce test est isolé : il porte la marque persistence et ne part ni avec
pytest seul, ni avec la suite d'intégration ordinaire.

Commande qu'il exécute : docker compose restart minio.
Il ne lance jamais docker compose down, ni docker compose down -v.
Seul l'objet de test sous mlops-tests/pytest/... est supprimé.
À lancer seul, pas en parallèle avec d'autres tests MinIO.
"""

import subprocess
import time
from pathlib import Path

import pytest
from minio.error import S3Error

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

pytestmark = [pytest.mark.integration, pytest.mark.persistence]


def _cleanup(client, object_name: str, settings: MinioSettings) -> None:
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

        deadline = time.monotonic() + RESTART_DEADLINE_SECONDS
        after_exists = False
        while time.monotonic() < deadline:
            try:
                client = get_client(settings)
                after_exists = object_exists(
                    client,
                    object_name,
                    bucket=TEST_BUCKET,
                    settings=settings,
                )
                if after_exists:
                    break
            except StorageError:
                time.sleep(1)
                continue
            time.sleep(1)
        else:
            pytest.fail(
                "MinIO n'a pas accepté de lecture dans les "
                f"{RESTART_DEADLINE_SECONDS} secondes après le redémarrage. "
                "Le volume minio_data n'a pas été supprimé."
            )

        assert after_exists is True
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
