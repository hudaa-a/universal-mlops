-- Data Agent persistence (lineage, quality reports, idempotent requests).
-- Additive only: does not alter the existing ``datasets`` table.
--
-- Application manuelle (services Compose up), depuis la racine du dépôt :
--
--   Get-Content .\sql\002_data_agent.sql -Raw |
--     docker compose exec -T postgres psql -U mlops_admin -d mlops
--
-- Vérification :
--
--   docker compose exec -T postgres psql -U mlops_admin -d mlops -c "\d data_agent_requests"
--   docker compose exec -T postgres psql -U mlops_admin -d mlops -c "\d data_agent_lineage"
--   docker compose exec -T postgres psql -U mlops_admin -d mlops -c "\d data_agent_quality_reports"
--
-- Prérequis : sql/001_datasets.sql déjà appliqué (table ``datasets``).
-- PostgreSQL 16 fournit gen_random_uuid() sans extension.
--
-- Note: ``data_agent_requests.source_dataset_id`` is intentionally NOT a
-- foreign key so ERROR results (source missing) can still be stored for
-- idempotency. Lineage rows keep FKs because they only exist on success.

CREATE TABLE IF NOT EXISTS data_agent_requests (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    request_id TEXT NOT NULL,
    pipeline_run_id TEXT NOT NULL,
    source_dataset_id UUID NOT NULL,
    request_payload_hash CHAR(64) NOT NULL,
    status TEXT NOT NULL,
    result_json JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT data_agent_requests_request_id_key UNIQUE (request_id),
    CONSTRAINT data_agent_requests_status_check
        CHECK (status IN ('processing', 'completed')),
    CONSTRAINT data_agent_requests_payload_hash_check
        CHECK (request_payload_hash ~ '^[0-9a-f]{64}$'),
    CONSTRAINT data_agent_requests_result_check
        CHECK (
            (status = 'processing' AND result_json IS NULL)
            OR (status = 'completed' AND result_json IS NOT NULL)
        )
);

CREATE INDEX IF NOT EXISTS data_agent_requests_source_dataset_id_idx
    ON data_agent_requests (source_dataset_id);

CREATE INDEX IF NOT EXISTS data_agent_requests_pipeline_run_id_idx
    ON data_agent_requests (pipeline_run_id);

CREATE TABLE IF NOT EXISTS data_agent_lineage (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    request_id TEXT NOT NULL REFERENCES data_agent_requests (request_id)
        ON DELETE CASCADE,
    source_dataset_id UUID NOT NULL REFERENCES datasets (id) ON DELETE CASCADE,
    processed_dataset_id UUID NOT NULL REFERENCES datasets (id) ON DELETE CASCADE,
    source_checksum_sha256 CHAR(64) NOT NULL,
    processed_checksum_sha256 CHAR(64) NOT NULL,
    transform_hash CHAR(64) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT data_agent_lineage_request_id_key UNIQUE (request_id),
    CONSTRAINT data_agent_lineage_checksums_check
        CHECK (
            source_checksum_sha256 ~ '^[0-9a-f]{64}$'
            AND processed_checksum_sha256 ~ '^[0-9a-f]{64}$'
            AND transform_hash ~ '^[0-9a-f]{64}$'
        ),
    CONSTRAINT data_agent_lineage_distinct_datasets_check
        CHECK (source_dataset_id <> processed_dataset_id)
);

CREATE INDEX IF NOT EXISTS data_agent_lineage_processed_dataset_id_idx
    ON data_agent_lineage (processed_dataset_id);

CREATE TABLE IF NOT EXISTS data_agent_quality_reports (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    request_id TEXT NOT NULL REFERENCES data_agent_requests (request_id)
        ON DELETE CASCADE,
    source_dataset_id UUID NOT NULL,
    processed_dataset_id UUID,
    passed BOOLEAN NOT NULL,
    report_json JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS data_agent_quality_reports_request_id_idx
    ON data_agent_quality_reports (request_id);
