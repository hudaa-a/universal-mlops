"""Persistance des métadonnées de datasets via psycopg.

Les fonctions reçoivent une connexion déjà ouverte. Le commit et le
rollback restent la responsabilité exclusive de ``db.connect()``.

Application du script SQL (une fois, depuis la racine du dépôt) :

    Get-Content .\\sql\\001_datasets.sql -Raw |
      docker exec -i universal-mlops-postgres-1 psql -U mlops_admin -d mlops

Vérification :

    docker exec -it universal-mlops-postgres-1 `
      psql -U mlops_admin -d mlops -c "\\d datasets"
"""

from __future__ import annotations

import re
from typing import Any
from uuid import UUID

from psycopg import Connection
from psycopg.errors import Error as PsycopgError
from psycopg.errors import UniqueViolation

from datasets.models import Dataset

ALLOWED_FORMATS = frozenset({"csv", "parquet"})
ALLOWED_STATUSES = frozenset({"pending", "ready", "failed"})
_CHECKSUM_PATTERN = re.compile(r"^[0-9a-f]{64}$")

_DATASET_COLUMNS = (
    "id, name, format, bucket, object_key, original_filename, "
    "content_type, size_bytes, checksum_sha256, status, "
    "created_at, updated_at"
)


class DatasetValidationError(Exception):
    """Les données fournies ne respectent pas le contrat du repository."""


class DatasetConflictError(Exception):
    """La paire (bucket, object_key) existe déjà."""


class DatasetRepositoryError(Exception):
    """Une opération SQL sur ``datasets`` a échoué.

    L'exception d'origine du pilote reste accessible via ``__cause__``.
    """


def create(
    conn: Connection,
    *,
    name: str,
    format: str,
    bucket: str,
    object_key: str,
    original_filename: str,
    content_type: str,
    size_bytes: int,
    checksum_sha256: str,
    status: str = "pending",
) -> Dataset:
    """Insère une métadonnée de dataset et retourne la ligne créée.

    ``id``, ``created_at`` et ``updated_at`` sont produits par PostgreSQL.
    """
    _validate_name(name)
    _validate_format(format)
    _validate_bucket(bucket)
    _validate_object_key(object_key)
    _validate_original_filename(original_filename)
    _validate_content_type(content_type)
    _validate_size_bytes(size_bytes)
    _validate_checksum(checksum_sha256)
    _validate_status(status)

    sql = f"""
        INSERT INTO datasets (
            name, format, bucket, object_key, original_filename,
            content_type, size_bytes, checksum_sha256, status
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
        RETURNING {_DATASET_COLUMNS}
    """
    params = (
        name,
        format,
        bucket,
        object_key,
        original_filename,
        content_type,
        size_bytes,
        checksum_sha256,
        status,
    )
    try:
        row = conn.execute(sql, params).fetchone()
    except UniqueViolation as exc:
        raise DatasetConflictError(
            "Un dataset existe déjà pour cette paire (bucket, object_key)."
        ) from exc
    except PsycopgError as exc:
        raise DatasetRepositoryError(
            "Insertion du dataset impossible."
        ) from exc

    if row is None:
        raise DatasetRepositoryError(
            "Insertion du dataset sans ligne retournée."
        )
    return _row_to_dataset(row)


def get_by_id(conn: Connection, dataset_id: UUID) -> Dataset | None:
    """Retourne le dataset correspondant à ``dataset_id``, ou ``None``."""
    if not isinstance(dataset_id, UUID):
        raise DatasetValidationError("dataset_id doit être un UUID.")

    sql = f"""
        SELECT {_DATASET_COLUMNS}
        FROM datasets
        WHERE id = %s
    """
    try:
        row = conn.execute(sql, (dataset_id,)).fetchone()
    except PsycopgError as exc:
        raise DatasetRepositoryError(
            "Lecture du dataset impossible."
        ) from exc

    if row is None:
        return None
    return _row_to_dataset(row)


def list_datasets(
    conn: Connection,
    *,
    status: str | None = None,
    limit: int = 100,
    offset: int = 0,
) -> list[Dataset]:
    """Liste les datasets, du plus récent au plus ancien.

    Si ``status`` est fourni, seuls les datasets de ce statut sont
    retournés. ``limit`` et ``offset`` bornent la pagination.
    """
    if status is not None:
        _validate_status(status)
    if not isinstance(limit, int) or limit < 1:
        raise DatasetValidationError("limit doit être un entier >= 1.")
    if not isinstance(offset, int) or offset < 0:
        raise DatasetValidationError("offset doit être un entier >= 0.")

    if status is None:
        sql = f"""
            SELECT {_DATASET_COLUMNS}
            FROM datasets
            ORDER BY created_at DESC, id DESC
            LIMIT %s OFFSET %s
        """
        params: tuple[Any, ...] = (limit, offset)
    else:
        sql = f"""
            SELECT {_DATASET_COLUMNS}
            FROM datasets
            WHERE status = %s
            ORDER BY created_at DESC, id DESC
            LIMIT %s OFFSET %s
        """
        params = (status, limit, offset)

    try:
        rows = conn.execute(sql, params).fetchall()
    except PsycopgError as exc:
        raise DatasetRepositoryError(
            "Liste des datasets impossible."
        ) from exc

    return [_row_to_dataset(row) for row in rows]


def update_status(
    conn: Connection,
    dataset_id: UUID,
    status: str,
) -> Dataset | None:
    """Met à jour le statut et ``updated_at = now()``.

    Retourne la ligne mise à jour, ou ``None`` si l'UUID est inconnu.
    """
    if not isinstance(dataset_id, UUID):
        raise DatasetValidationError("dataset_id doit être un UUID.")
    _validate_status(status)

    sql = f"""
        UPDATE datasets
        SET status = %s,
            updated_at = now()
        WHERE id = %s
        RETURNING {_DATASET_COLUMNS}
    """
    try:
        row = conn.execute(sql, (status, dataset_id)).fetchone()
    except PsycopgError as exc:
        raise DatasetRepositoryError(
            "Mise à jour du statut impossible."
        ) from exc

    if row is None:
        return None
    return _row_to_dataset(row)


def _row_to_dataset(row: tuple[Any, ...]) -> Dataset:
    return Dataset(
        id=row[0],
        name=row[1],
        format=row[2],
        bucket=row[3],
        object_key=row[4],
        original_filename=row[5],
        content_type=row[6],
        size_bytes=int(row[7]),
        checksum_sha256=row[8],
        status=row[9],
        created_at=row[10],
        updated_at=row[11],
    )


def _validate_name(name: str) -> None:
    if not isinstance(name, str) or name.strip() == "":
        raise DatasetValidationError("name est obligatoire.")


def _validate_format(format_value: str) -> None:
    if format_value not in ALLOWED_FORMATS:
        raise DatasetValidationError(
            "format doit valoir 'csv' ou 'parquet'."
        )


def _validate_bucket(bucket: str) -> None:
    if not isinstance(bucket, str) or bucket.strip() == "":
        raise DatasetValidationError("bucket est obligatoire.")


def _validate_object_key(object_key: str) -> None:
    if not isinstance(object_key, str) or object_key.strip() == "":
        raise DatasetValidationError("object_key est obligatoire.")


def _validate_original_filename(original_filename: str) -> None:
    if (
        not isinstance(original_filename, str)
        or original_filename.strip() == ""
    ):
        raise DatasetValidationError("original_filename est obligatoire.")


def _validate_content_type(content_type: str) -> None:
    if not isinstance(content_type, str) or content_type.strip() == "":
        raise DatasetValidationError("content_type est obligatoire.")


def _validate_size_bytes(size_bytes: int) -> None:
    if not isinstance(size_bytes, int) or isinstance(size_bytes, bool):
        raise DatasetValidationError("size_bytes doit être un entier.")
    if size_bytes < 0:
        raise DatasetValidationError(
            "size_bytes doit être positif ou nul."
        )


def _validate_checksum(checksum_sha256: str) -> None:
    if not isinstance(checksum_sha256, str) or not _CHECKSUM_PATTERN.fullmatch(
        checksum_sha256
    ):
        raise DatasetValidationError(
            "checksum_sha256 doit contenir exactement 64 "
            "caractères hexadécimaux minuscules."
        )


def _validate_status(status: str) -> None:
    if status not in ALLOWED_STATUSES:
        raise DatasetValidationError(
            "status doit valoir 'pending', 'ready' ou 'failed'."
        )
