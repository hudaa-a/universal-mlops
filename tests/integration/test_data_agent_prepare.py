"""Integration tests for Data Agent prepare_dataset (PostgreSQL + MinIO).

Requires Compose services and both SQL migrations:

  sql/001_datasets.sql
  sql/002_data_agent.sql

Uses TEST_BUCKET only; tracks registered datasets via cleanup_dataset.
"""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import pytest

from contracts.data import CleaningConfig, DataAgentRequest, QualityGates
from data_agent.service import prepare_dataset
from datasets.service import register_dataset
from db.connection import DatabaseConnectionError, connect
from tests.conftest import TEST_BUCKET

pytestmark = pytest.mark.integration


def _fail_if_unavailable(exc: BaseException) -> None:
    pytest.fail(
        "PostgreSQL ou MinIO est indisponible, ou schéma Data Agent absent. "
        "docker compose up -d puis appliquer sql/001_datasets.sql et "
        "sql/002_data_agent.sql. Aucun volume n'a été supprimé. "
        f"Message : {exc}"
    )


@pytest.fixture
def ensure_data_agent_schema(ensure_dataset_schema, integration_settings):
    """Require data_agent_* tables (does not apply migrations)."""
    try:
        with connect(integration_settings) as conn:
            row = conn.execute(
                """
                SELECT COUNT(*) FROM information_schema.tables
                WHERE table_schema = 'public'
                  AND table_name IN (
                    'data_agent_requests',
                    'data_agent_lineage',
                    'data_agent_quality_reports'
                  )
                """
            ).fetchone()
    except DatabaseConnectionError as exc:
        _fail_if_unavailable(exc)

    if row is None or int(row[0]) < 3:
        pytest.fail(
            "Tables Data Agent absentes. Appliquer sql/002_data_agent.sql : "
            "Get-Content .\\sql\\002_data_agent.sql -Raw | "
            "docker compose exec -T postgres psql -U mlops_admin -d mlops"
        )


def test_prepare_dataset_end_to_end(
    sample_csv_file: Path,
    ensure_data_agent_schema,
    cleanup_dataset,
    integration_settings,
    minio_integration_settings,
    tmp_path: Path,
):
    # Enrich sample CSV so drop_rows leaves usable rows.
    csv_path = tmp_path / "agent-source.csv"
    csv_path.write_text(
        "age,city,label\n20,Paris,0\n30,Lyon,1\n40,Nice,0\n",
        encoding="utf-8",
    )
    try:
        source = register_dataset(
            csv_path,
            name="data-agent-source",
            bucket=TEST_BUCKET,
            postgres_settings=integration_settings,
            minio_settings=minio_integration_settings,
        )
    except Exception as exc:
        _fail_if_unavailable(exc)

    cleanup_dataset(source)

    request = DataAgentRequest(
        pipeline_run_id=str(uuid4()),
        request_id=str(uuid4()),
        source_dataset_id=str(source.id),
        name="data-agent-processed",
        cleaning=CleaningConfig(
            drop_duplicates=True,
            null_strategy="drop_rows",
        ),
        quality_gates=QualityGates(
            require_columns=["age", "label"],
            max_null_fraction=0.0,
            max_duplicate_fraction=0.0,
        ),
        bucket=TEST_BUCKET,
        target_format="csv",
    )

    try:
        result = prepare_dataset(
            request,
            postgres_settings=integration_settings,
            minio_settings=minio_integration_settings,
        )
    except Exception as exc:
        _fail_if_unavailable(exc)

    assert result.status == "SUCCEEDED", result.error
    assert result.processed_dataset_id is not None
    assert result.checksum_sha256 is not None
    assert result.lineage is not None

    # Track processed dataset for teardown (metadata + MinIO object).
    from datasets.service import get_dataset

    processed = get_dataset(
        __import__("uuid").UUID(result.processed_dataset_id),
        postgres_settings=integration_settings,
    )
    cleanup_dataset(processed)

    # Idempotent replay
    again = prepare_dataset(
        request,
        postgres_settings=integration_settings,
        minio_settings=minio_integration_settings,
    )
    assert again.status == "SUCCEEDED"
    assert again.processed_dataset_id == result.processed_dataset_id

    with connect(integration_settings) as conn:
        lineage_row = conn.execute(
            """
            SELECT source_dataset_id, processed_dataset_id, transform_hash
            FROM data_agent_lineage
            WHERE request_id = %s
            """,
            (request.request_id,),
        ).fetchone()
        quality_row = conn.execute(
            """
            SELECT passed FROM data_agent_quality_reports
            WHERE request_id = %s
            """,
            (request.request_id,),
        ).fetchone()

    assert lineage_row is not None
    assert str(lineage_row[0]) == str(source.id)
    assert str(lineage_row[1]) == result.processed_dataset_id
    assert quality_row is not None
    assert quality_row[0] is True
