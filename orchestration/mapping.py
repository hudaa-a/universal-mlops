"""Map agent outputs to the next agent's existing request contracts."""

from __future__ import annotations

from contracts.data import DataAgentResult
from contracts.gate import QualityGateDecision
from contracts.qa import QAEvaluationRequest, QAPolicy, QAReport
from contracts.training import TrainingRequest, TrainingResult
from db.config import PostgresSettings
from orchestration.errors import OrchestrationValidationError
from orchestration.state import PipelineRunConfig, QualityGateSpec, TrainingSpec
from quality_gate.policy import QualityGatePolicy
from quality_gate.service import evaluate_quality_gate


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


def quality_gate_policy_from_spec(spec: QualityGateSpec) -> QualityGatePolicy:
    """Map orchestrator ``QualityGateSpec`` to the Quality Gate service policy.

    ``spec.release_eligible`` becomes ``grant_on_qa_pass``: eligibility is
    granted only when QA PASS **and** the orchestrator explicitly opts in.
    """
    return QualityGatePolicy(
        policy_id=spec.policy_id,
        grant_on_qa_pass=bool(spec.release_eligible),
    )


def build_quality_gate_decision(
    qa_report: QAReport,
    *,
    spec: QualityGateSpec,
    persist: bool = False,
    postgres_settings: PostgresSettings | None = None,
) -> QualityGateDecision:
    """Evaluate QA via ``quality_gate.evaluate_quality_gate`` (no local logic).

    Persistence is optional so unit tests can run without PostgreSQL.
    """
    if qa_report.decision == "ERROR":
        raise OrchestrationValidationError(
            "Quality Gate must not run when QA decision is ERROR."
        )
    return evaluate_quality_gate(
        qa_report,
        policy=quality_gate_policy_from_spec(spec),
        persist=persist,
        postgres_settings=postgres_settings,
    )
