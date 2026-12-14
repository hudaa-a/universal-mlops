"""Map agent outputs to the next agent's existing request contracts."""

from __future__ import annotations

from datetime import datetime, timezone

from contracts.data import DataAgentResult
from contracts.gate import QualityGateDecision
from contracts.qa import QAEvaluationRequest, QAPolicy, QAReport
from contracts.training import TrainingRequest, TrainingResult
from orchestration.errors import OrchestrationValidationError
from orchestration.state import PipelineRunConfig, QualityGateSpec, TrainingSpec


def build_training_request(
    data_result: DataAgentResult,
    *,
    config: PipelineRunConfig,
) -> TrainingRequest:
    """Build ``TrainingRequest`` from a SUCCEEDED ``DataAgentResult``."""
    if data_result.status != "SUCCEEDED":
        raise OrchestrationValidationError(
            "TrainingRequest requires DataAgentResult.status=SUCCEEDED."
        )
    if data_result.processed_dataset_id is None or data_result.checksum_sha256 is None:
        raise OrchestrationValidationError(
            "SUCCEEDED DataAgentResult missing processed_dataset_id/checksum."
        )
    if data_result.dataset_schema is None:
        raise OrchestrationValidationError(
            "SUCCEEDED DataAgentResult missing dataset_schema."
        )

    spec: TrainingSpec = config.training
    return TrainingRequest(
        pipeline_run_id=config.pipeline_run_id,
        request_id=config.training_request_id(),
        processed_dataset_id=data_result.processed_dataset_id,
        dataset_checksum_sha256=data_result.checksum_sha256,
        dataset_schema=data_result.dataset_schema,
        source_dataset_id=data_result.source_dataset_id,
        transform_hash=data_result.transform_hash,
        task_type=spec.task_type,
        target_column=spec.target_column,
        feature_columns=spec.feature_columns,
        model_type=spec.model_type,
        random_seed=spec.random_seed,
        hyperparams=dict(spec.hyperparams),
        experiment_name=spec.experiment_name,
        register_candidate=spec.register_candidate,
        registered_model_name=spec.registered_model_name,
    )


def build_qa_request(
    training_result: TrainingResult,
    *,
    config: PipelineRunConfig,
    policy: QAPolicy | None = None,
) -> QAEvaluationRequest:
    """Build ``QAEvaluationRequest`` from a SUCCEEDED ``TrainingResult``."""
    if training_result.status != "SUCCEEDED":
        raise OrchestrationValidationError(
            "QAEvaluationRequest requires TrainingResult.status=SUCCEEDED."
        )
    if training_result.pipeline_run_id != config.pipeline_run_id:
        raise OrchestrationValidationError(
            "training.pipeline_run_id must match pipeline_run_id."
        )
    return QAEvaluationRequest(
        pipeline_run_id=config.pipeline_run_id,
        request_id=config.resolved_qa_request_id(),
        training=training_result,
        policy=policy if policy is not None else config.qa_policy,
    )


def build_quality_gate_decision(
    qa_report: QAReport,
    *,
    spec: QualityGateSpec,
) -> QualityGateDecision:
    """Map QA report to an explicit Quality Gate decision.

    Eligibility defaults to false. When QA is PASS, ``spec.release_eligible``
    is applied as the explicit gate decision. When QA is FAIL, eligibility
    remains false.
    """
    if qa_report.decision == "ERROR":
        raise OrchestrationValidationError(
            "Quality Gate must not run when QA decision is ERROR."
        )

    release_eligible = False
    if qa_report.decision == "PASS":
        release_eligible = bool(spec.release_eligible)

    reasons: list[str] | None = None
    if qa_report.decision == "PASS" and not release_eligible:
        reasons = [
            "Quality Gate denied release eligibility despite QA PASS "
            f"(policy_id={spec.policy_id})."
        ]

    return QualityGateDecision.from_qa_report(
        qa_report,
        policy_id=spec.policy_id,
        release_eligible=release_eligible,
        reasons=reasons,
        decided_at=datetime.now(timezone.utc),
    )
