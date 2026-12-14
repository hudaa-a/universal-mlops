-- Pipeline execution tracking (orchestration status + result snapshot).
-- Additive only: does not alter datasets / data_agent / quality_gate tables.
--
-- Application manuelle (services Compose up), depuis la racine du dépôt :
--
--   Get-Content .\sql\004_pipeline_runs.sql -Raw |
--     docker compose exec -T postgres psql -U mlops_admin -d mlops
--
-- Vérification :
--
--   docker compose exec -T postgres psql -U mlops_admin -d mlops -c "\d pipeline_runs"
--
-- Prérequis : sql/001_datasets.sql (UUID helpers). No FK to agent tables so
-- pipeline rows remain queryable even when agent/gate rows are cleaned in tests.
--
-- Note: Quality Gate decisions remain in quality_gate_decisions (sql/003).
-- This table stores orchestration status and a JSON snapshot of PipelineResult
-- (including nested quality_gate when the graph reached the gate).

CREATE TABLE IF NOT EXISTS pipeline_runs (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    pipeline_run_id TEXT NOT NULL,
    status TEXT NOT NULL,
    stopped_at TEXT,
    started_at TIMESTAMPTZ NOT NULL,
    finished_at TIMESTAMPTZ,
    result_json JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT pipeline_runs_pipeline_run_id_key UNIQUE (pipeline_run_id),
    CONSTRAINT pipeline_runs_status_check
        CHECK (status IN ('RUNNING', 'SUCCEEDED', 'FAILED', 'ERROR')),
    CONSTRAINT pipeline_runs_stopped_at_check
        CHECK (
            stopped_at IS NULL
            OR stopped_at IN ('data', 'training', 'qa', 'apply_gate')
        ),
    CONSTRAINT pipeline_runs_result_check
        CHECK (
            (
                status = 'RUNNING'
                AND finished_at IS NULL
                AND result_json IS NULL
            )
            OR (
                status <> 'RUNNING'
                AND finished_at IS NOT NULL
                AND result_json IS NOT NULL
            )
        )
);

CREATE INDEX IF NOT EXISTS pipeline_runs_status_idx
    ON pipeline_runs (status);

CREATE INDEX IF NOT EXISTS pipeline_runs_created_at_idx
    ON pipeline_runs (created_at DESC);
