-- Quality Gate decisions and Human Approval workflow.
-- Additive only: does not alter datasets / data_agent tables.
--
-- Application manuelle (services Compose up), depuis la racine du dépôt :
--
--   Get-Content .\sql\003_quality_gate_approval.sql -Raw |
--     docker compose exec -T postgres psql -U mlops_admin -d mlops
--
-- Vérification :
--
--   docker compose exec -T postgres psql -U mlops_admin -d mlops -c "\d quality_gate_decisions"
--   docker compose exec -T postgres psql -U mlops_admin -d mlops -c "\d human_approval_requests"
--   docker compose exec -T postgres psql -U mlops_admin -d mlops -c "\d human_approvals"
--
-- Prérequis : sql/001_datasets.sql (UUID helpers). No FK to datasets so
-- gate/approval rows remain valid even if datasets are cleaned in tests.
--
-- Note: PENDING / APPROVED / REJECTED on human_approval_requests.status are
-- persistence-layer values. contracts.HumanApproval only carries approved:bool.

CREATE TABLE IF NOT EXISTS quality_gate_decisions (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    pipeline_run_id TEXT NOT NULL,
    policy_id TEXT NOT NULL,
    qa_decision TEXT NOT NULL,
    release_eligible BOOLEAN NOT NULL,
    run_id TEXT NOT NULL,
    model_uri TEXT NOT NULL,
    processed_dataset_id UUID NOT NULL,
    reasons JSONB NOT NULL DEFAULT '[]'::jsonb,
    decision_json JSONB NOT NULL,
    decided_at TIMESTAMPTZ NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT quality_gate_decisions_pipeline_run_id_key UNIQUE (pipeline_run_id),
    CONSTRAINT quality_gate_decisions_qa_decision_check
        CHECK (qa_decision IN ('PASS', 'FAIL', 'ERROR')),
    CONSTRAINT quality_gate_decisions_eligibility_check
        CHECK (
            (qa_decision = 'PASS')
            OR (release_eligible = FALSE)
        )
);

CREATE INDEX IF NOT EXISTS quality_gate_decisions_release_eligible_idx
    ON quality_gate_decisions (release_eligible);

CREATE TABLE IF NOT EXISTS human_approval_requests (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    pipeline_run_id TEXT NOT NULL,
    quality_gate_decision_id UUID NOT NULL
        REFERENCES quality_gate_decisions (id) ON DELETE CASCADE,
    status TEXT NOT NULL,
    run_id TEXT NOT NULL,
    model_uri TEXT NOT NULL,
    processed_dataset_id UUID NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT human_approval_requests_pipeline_run_id_key UNIQUE (pipeline_run_id),
    CONSTRAINT human_approval_requests_status_check
        CHECK (status IN ('PENDING', 'APPROVED', 'REJECTED'))
);

CREATE INDEX IF NOT EXISTS human_approval_requests_status_idx
    ON human_approval_requests (status);

CREATE TABLE IF NOT EXISTS human_approvals (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    pipeline_run_id TEXT NOT NULL,
    request_id UUID NOT NULL
        REFERENCES human_approval_requests (id) ON DELETE CASCADE,
    approved BOOLEAN NOT NULL,
    approver TEXT NOT NULL,
    comment TEXT,
    decided_at TIMESTAMPTZ NOT NULL,
    approval_json JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT human_approvals_pipeline_run_id_key UNIQUE (pipeline_run_id),
    CONSTRAINT human_approvals_request_id_key UNIQUE (request_id)
);

CREATE INDEX IF NOT EXISTS human_approvals_approved_idx
    ON human_approvals (approved);
