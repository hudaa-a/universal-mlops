"""Tests unitaires de datasets.repository avec une connexion simulée.

Aucun socket n'est ouvert : ``conn.execute`` est un MagicMock.
Les exceptions documentées sont celles de ``datasets.repository``,
pas celles du service (``datasets.errors``).
"""

from datetime import datetime, timezone
from unittest.mock import MagicMock
from uuid import UUID, uuid4

import pytest
from psycopg.errors import Error as PsycopgError
from psycopg.errors import UniqueViolation

from datasets.models import Dataset
from datasets.repository import (
    DatasetConflictError,
    DatasetRepositoryError,
    DatasetValidationError,
    create,
    get_by_id,
    list_datasets,
    update_status,
)

VALID_CHECKSUM = "a" * 64
CREATED_AT = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
UPDATED_AT = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
LATER_UPDATED_AT = datetime(2026, 1, 2, 8, 30, 0, tzinfo=timezone.utc)


def _valid_create_kwargs(**overrides):
    values = {
        "name": "sample-dataset",
        "format": "csv",
        "bucket": "mlops-tests",
        "object_key": "datasets/11111111-1111-1111-1111-111111111111/sample.csv",
        "original_filename": "sample.csv",
        "content_type": "text/csv",
        "size_bytes": 42,
        "checksum_sha256": VALID_CHECKSUM,
    }
    values.update(overrides)
    return values


def _row(
    *,
    dataset_id: UUID | None = None,
    name: str = "sample-dataset",
    format_name: str = "csv",
    bucket: str = "mlops-tests",
    object_key: str = (
        "datasets/11111111-1111-1111-1111-111111111111/sample.csv"
    ),
    original_filename: str = "sample.csv",
    content_type: str = "text/csv",
    size_bytes: int = 42,
    checksum: str = VALID_CHECKSUM,
    status: str = "pending",
    created_at: datetime = CREATED_AT,
    updated_at: datetime = UPDATED_AT,
) -> tuple:
    return (
        dataset_id or uuid4(),
        name,
        format_name,
        bucket,
        object_key,
        original_filename,
        content_type,
        size_bytes,
        checksum,
        status,
        created_at,
        updated_at,
    )


def _conn_returning(row=None, *, rows=None, side_effect=None) -> MagicMock:
    """Construit une fausse connexion dont execute().fetchone/fetchall est contrôlé."""
    conn = MagicMock(name="connection")
    result = MagicMock(name="result")
    if side_effect is not None:
        conn.execute.side_effect = side_effect
        return conn
    result.fetchone.return_value = row
    result.fetchall.return_value = [] if rows is None else rows
    conn.execute.return_value = result
    return conn


# ---------------------------------------------------------------------------
# create()
# ---------------------------------------------------------------------------


def test_create_maps_returning_row_to_dataset():
    """create() mappe la ligne RETURNING vers un Dataset figé."""
    dataset_id = uuid4()
    row = _row(dataset_id=dataset_id, status="pending")
    conn = _conn_returning(row)

    dataset = create(conn, **_valid_create_kwargs())

    assert isinstance(dataset, Dataset)
    assert dataset.id == dataset_id
    assert dataset.name == "sample-dataset"
    assert dataset.format == "csv"
    assert dataset.bucket == "mlops-tests"
    assert dataset.status == "pending"
    assert dataset.size_bytes == 42
    assert dataset.checksum_sha256 == VALID_CHECKSUM
    assert dataset.created_at == CREATED_AT
    assert dataset.updated_at == UPDATED_AT
    conn.execute.assert_called_once()
    _sql, params = conn.execute.call_args.args
    assert "INSERT INTO datasets" in _sql
    assert params[-1] == "pending"


def test_create_default_status_is_pending():
    """Sans status explicite, le paramètre SQL vaut pending."""
    conn = _conn_returning(_row(status="pending"))
    create(conn, **_valid_create_kwargs())
    params = conn.execute.call_args.args[1]
    assert params[-1] == "pending"


def test_create_rejects_invalid_format():
    """format hors csv/parquet lève DatasetValidationError avant SQL."""
    conn = MagicMock()
    with pytest.raises(DatasetValidationError, match="format"):
        create(conn, **_valid_create_kwargs(format="json"))
    conn.execute.assert_not_called()


def test_create_rejects_invalid_checksum():
    """checksum non hex 64 minuscules lève DatasetValidationError."""
    conn = MagicMock()
    with pytest.raises(DatasetValidationError, match="checksum_sha256"):
        create(conn, **_valid_create_kwargs(checksum_sha256="ABC"))
    conn.execute.assert_not_called()


def test_create_rejects_negative_size():
    """size_bytes négatif lève DatasetValidationError."""
    conn = MagicMock()
    with pytest.raises(DatasetValidationError, match="size_bytes"):
        create(conn, **_valid_create_kwargs(size_bytes=-1))
    conn.execute.assert_not_called()


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("name", "", "name"),
        ("name", "   ", "name"),
        ("bucket", "", "bucket"),
        ("object_key", "", "object_key"),
        ("original_filename", "", "original_filename"),
        ("content_type", "", "content_type"),
    ],
)
def test_create_rejects_invalid_required_text_fields(field, value, match):
    """Les champs texte obligatoires vides ou blancs sont refusés."""
    conn = MagicMock()
    kwargs = _valid_create_kwargs(**{field: value})
    with pytest.raises(DatasetValidationError, match=match):
        create(conn, **kwargs)
    conn.execute.assert_not_called()


def test_create_unique_violation_becomes_conflict():
    """UniqueViolation devient DatasetConflictError avec __cause__."""
    driver_error = UniqueViolation("duplicate key")
    conn = _conn_returning(side_effect=driver_error)

    with pytest.raises(DatasetConflictError) as caught:
        create(conn, **_valid_create_kwargs())

    assert "bucket, object_key" in str(caught.value)
    assert caught.value.__cause__ is driver_error


def test_create_other_sql_error_becomes_repository_error():
    """Autre PsycopgError devient DatasetRepositoryError avec __cause__."""
    driver_error = PsycopgError("sql failure")
    conn = _conn_returning(side_effect=driver_error)

    with pytest.raises(DatasetRepositoryError) as caught:
        create(conn, **_valid_create_kwargs())

    assert str(caught.value) == "Insertion du dataset impossible."
    assert caught.value.__cause__ is driver_error


def test_create_none_returning_row_raises_repository_error():
    """INSERT sans ligne RETURNING lève DatasetRepositoryError."""
    conn = _conn_returning(None)
    with pytest.raises(DatasetRepositoryError, match="sans ligne"):
        create(conn, **_valid_create_kwargs())


# ---------------------------------------------------------------------------
# get_by_id()
# ---------------------------------------------------------------------------


def test_get_by_id_returns_dataset():
    """UUID connu renvoie un Dataset."""
    dataset_id = uuid4()
    conn = _conn_returning(_row(dataset_id=dataset_id, status="ready"))

    dataset = get_by_id(conn, dataset_id)

    assert dataset is not None
    assert dataset.id == dataset_id
    assert dataset.status == "ready"
    params = conn.execute.call_args.args[1]
    assert params == (dataset_id,)


def test_get_by_id_unknown_returns_none():
    """UUID inconnu renvoie None."""
    conn = _conn_returning(None)
    assert get_by_id(conn, uuid4()) is None


def test_get_by_id_rejects_non_uuid():
    """Un identifiant non UUID lève DatasetValidationError avant SQL."""
    conn = MagicMock()
    with pytest.raises(DatasetValidationError, match="UUID"):
        get_by_id(conn, "not-a-uuid")  # type: ignore[arg-type]
    conn.execute.assert_not_called()


def test_get_by_id_sql_error_becomes_repository_error():
    """PsycopgError à la lecture devient DatasetRepositoryError."""
    driver_error = PsycopgError("read failure")
    conn = _conn_returning(side_effect=driver_error)

    with pytest.raises(DatasetRepositoryError) as caught:
        get_by_id(conn, uuid4())

    assert str(caught.value) == "Lecture du dataset impossible."
    assert caught.value.__cause__ is driver_error


# ---------------------------------------------------------------------------
# list_datasets()
# ---------------------------------------------------------------------------


def test_list_datasets_returns_multiple_instances():
    """Plusieurs lignes deviennent une liste de Dataset."""
    rows = [_row(dataset_id=uuid4()), _row(dataset_id=uuid4())]
    conn = _conn_returning(rows=rows)

    datasets = list_datasets(conn)

    assert len(datasets) == 2
    assert all(isinstance(item, Dataset) for item in datasets)
    sql, params = conn.execute.call_args.args
    assert "WHERE status" not in sql
    assert params == (100, 0)


def test_list_datasets_filters_by_status():
    """status fourni ajoute le filtre SQL et le paramètre."""
    conn = _conn_returning(rows=[_row(status="ready")])
    datasets = list_datasets(conn, status="ready", limit=10, offset=5)

    assert len(datasets) == 1
    assert datasets[0].status == "ready"
    sql, params = conn.execute.call_args.args
    assert "WHERE status = %s" in sql
    assert params == ("ready", 10, 5)


def test_list_datasets_limit_and_offset_passed_to_sql():
    """limit et offset sont transmis tels quels à execute."""
    conn = _conn_returning(rows=[])
    list_datasets(conn, limit=3, offset=9)
    assert conn.execute.call_args.args[1] == (3, 9)


def test_list_datasets_rejects_invalid_status():
    """Statut inconnu lève DatasetValidationError avant SQL."""
    conn = MagicMock()
    with pytest.raises(DatasetValidationError, match="status"):
        list_datasets(conn, status="archived")
    conn.execute.assert_not_called()


def test_list_datasets_empty_result():
    """Aucune ligne renvoie une liste vide."""
    conn = _conn_returning(rows=[])
    assert list_datasets(conn) == []


def test_list_datasets_sql_error_becomes_repository_error():
    """PsycopgError à la liste devient DatasetRepositoryError."""
    driver_error = PsycopgError("list failure")
    conn = _conn_returning(side_effect=driver_error)

    with pytest.raises(DatasetRepositoryError) as caught:
        list_datasets(conn)

    assert str(caught.value) == "Liste des datasets impossible."
    assert caught.value.__cause__ is driver_error


# ---------------------------------------------------------------------------
# update_status()
# ---------------------------------------------------------------------------


def test_update_status_success_and_updated_at():
    """Mise à jour réussie : statut et updated_at issus de RETURNING.

    Le repository délègue ``updated_at = now()`` à PostgreSQL. Le test
    vérifie la présence de cette expression dans le SQL et le mapping
    de la valeur retournée.
    """
    dataset_id = uuid4()
    row = _row(
        dataset_id=dataset_id,
        status="ready",
        created_at=CREATED_AT,
        updated_at=LATER_UPDATED_AT,
    )
    conn = _conn_returning(row)

    dataset = update_status(conn, dataset_id, "ready")

    assert dataset is not None
    assert dataset.status == "ready"
    assert dataset.updated_at == LATER_UPDATED_AT
    assert dataset.updated_at > dataset.created_at
    sql, params = conn.execute.call_args.args
    assert "updated_at = now()" in sql
    assert params == ("ready", dataset_id)


def test_update_status_unknown_returns_none():
    """UUID inconnu renvoie None."""
    conn = _conn_returning(None)
    assert update_status(conn, uuid4(), "failed") is None


def test_update_status_rejects_invalid_status():
    """Statut invalide lève DatasetValidationError avant SQL."""
    conn = MagicMock()
    with pytest.raises(DatasetValidationError, match="status"):
        update_status(conn, uuid4(), "archived")
    conn.execute.assert_not_called()


def test_update_status_rejects_non_uuid():
    """Identifiant non UUID lève DatasetValidationError."""
    conn = MagicMock()
    with pytest.raises(DatasetValidationError, match="UUID"):
        update_status(conn, "bad-id", "ready")  # type: ignore[arg-type]
    conn.execute.assert_not_called()


def test_update_status_sql_error_becomes_repository_error():
    """PsycopgError à la mise à jour devient DatasetRepositoryError."""
    driver_error = PsycopgError("update failure")
    conn = _conn_returning(side_effect=driver_error)

    with pytest.raises(DatasetRepositoryError) as caught:
        update_status(conn, uuid4(), "failed")

    assert str(caught.value) == "Mise à jour du statut impossible."
    assert caught.value.__cause__ is driver_error
