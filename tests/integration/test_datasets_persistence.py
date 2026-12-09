"""Persistance Dataset après redémarrage PostgreSQL ou MinIO.

Isolé : marqueurs integration + persistence. Exclu de ``pytest`` seul
et de la suite ``integration and not persistence``.

Commandes : ``docker compose restart postgres`` ou ``minio``.
Jamais ``docker compose down`` / ``down -v``.
Objets dans ``TEST_BUCKET`` (mlops-tests) uniquement.
Chaque Dataset est suivi via ``cleanup_dataset`` juste après register.
À lancer seul (fichier entier), pas en parallèle avec d'autres
tests de persistance.
"""

from __future__ import annotations

import hashlib
import subprocess
import time
from pathlib import Path

import pytest

from datasets.service import (
    download_dataset,
    get_dataset,
    register_dataset,
    verify_dataset,
)
from db.connection import DatabaseConnectionError
from storage.client import StorageError, get_client, object_exists
from tests.conftest import TEST_BUCKET

REPO_ROOT = Path(__file__).resolve().parents[2]
RESTART_DEADLINE_SECONDS = 60

pytestmark = [pytest.mark.integration, pytest.mark.persistence]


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


def _compose_restart(service: str) -> None:
    compose_file = REPO_ROOT / "docker-compose.yml"
    if not compose_file.is_file():
        pytest.fail(
            "docker-compose.yml est absent. "
            "Le redémarrage n'a pas été lancé "
            "et aucun volume n'a été supprimé."
        )

    completed = subprocess.run(
        [
            "docker",
            "compose",
            "--file",
            str(compose_file),
            "restart",
            service,
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip()
        pytest.fail(
            f"docker compose restart {service} a échoué. "
            "Aucune commande down -v n'a été lancée. "
            f"Code {completed.returncode}. {detail}"
        )


def test_dataset_survives_postgres_restart(
    sample_csv_file: Path,
    ensure_dataset_schema,
    cleanup_dataset,
    integration_settings,
    minio_integration_settings,
):
    """Métadonnées Dataset relues après ``docker compose restart postgres``.

    Le volume postgres_data n'est jamais supprimé. Le nettoyage
    ``cleanup_dataset`` s'exécute après reconnexion réussie dans le
    corps du test ; les settings ne conservent pas de socket ouvert.
    """
    try:
        dataset = register_dataset(
            sample_csv_file,
            name="persistence-pg-dataset",
            bucket=TEST_BUCKET,
            postgres_settings=integration_settings,
            minio_settings=minio_integration_settings,
        )
    except Exception as exc:
        _fail_if_unavailable(exc)

    cleanup_dataset(dataset)

    expected_id = dataset.id
    expected_status = dataset.status
    expected_bucket = dataset.bucket
    expected_object_key = dataset.object_key

    assert expected_status == "ready"
    assert expected_bucket == TEST_BUCKET

    _compose_restart("postgres")

    deadline = time.monotonic() + RESTART_DEADLINE_SECONDS
    loaded = None
    while time.monotonic() < deadline:
        try:
            loaded = get_dataset(
                expected_id, postgres_settings=integration_settings
            )
            break
        except DatabaseConnectionError:
            time.sleep(1)
            continue
    else:
        pytest.fail(
            "PostgreSQL n'a pas accepté de connexion dans les "
            f"{RESTART_DEADLINE_SECONDS} secondes après le redémarrage. "
            "Le volume postgres_data n'a pas été supprimé."
        )

    assert loaded.id == expected_id
    assert loaded.status == expected_status
    assert loaded.bucket == expected_bucket
    assert loaded.object_key == expected_object_key


def test_dataset_survives_minio_restart(
    sample_csv_file: Path,
    tmp_path: Path,
    ensure_dataset_schema,
    cleanup_dataset,
    integration_settings,
    minio_integration_settings,
):
    """Objet MinIO et intégrité Dataset après ``docker compose restart minio``.

    Le volume minio_data n'est jamais supprimé. Après redémarrage :
    existence de l'objet, ``verify_dataset``, puis téléchargement et
    comparaison SHA-256. ``cleanup_dataset`` reconnecte via
    ``get_client`` au teardown.
    """
    try:
        dataset = register_dataset(
            sample_csv_file,
            name="persistence-minio-dataset",
            bucket=TEST_BUCKET,
            postgres_settings=integration_settings,
            minio_settings=minio_integration_settings,
        )
    except Exception as exc:
        _fail_if_unavailable(exc)

    cleanup_dataset(dataset)

    object_key = dataset.object_key
    expected_checksum = dataset.checksum_sha256
    assert dataset.bucket == TEST_BUCKET
    assert object_key != str(dataset.id)

    _compose_restart("minio")

    deadline = time.monotonic() + RESTART_DEADLINE_SECONDS
    after_exists = False
    client = None
    while time.monotonic() < deadline:
        try:
            client = get_client(minio_integration_settings)
            after_exists = object_exists(
                client,
                object_key,
                bucket=TEST_BUCKET,
                settings=minio_integration_settings,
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
    assert client is not None

    verified = verify_dataset(
        dataset.id,
        postgres_settings=integration_settings,
        minio_settings=minio_integration_settings,
    )
    assert verified.id == dataset.id
    assert verified.status == "ready"
    assert verified.checksum_sha256 == expected_checksum

    destination = tmp_path / "after_minio_restart.csv"
    download_dataset(
        dataset.id,
        destination,
        postgres_settings=integration_settings,
        minio_settings=minio_integration_settings,
    )
    assert _sha256(destination) == expected_checksum
    assert destination.read_bytes() == sample_csv_file.read_bytes()
