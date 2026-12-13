"""Unit tests for shared multi-agent pipeline contracts."""

from __future__ import annotations

from datetime import datetime, timezone
from math import inf, nan
from uuid import uuid4

import pytest
from pydantic import ValidationError

from contracts import (
    AgentError,
    ColumnSchema,
    DataAgentResult,
    DatasetLineage,
    DatasetSchema,
    HumanApproval,
    MetricBound,
    PipelineRef,
    QACheckResult,
    QAEvaluationRequest,
    QAPolicy,
    QAReport,
    QualityGateDecision,
    QualityReport,
    ReleaseRequest,
    TrainingRequest,
    TrainingResult,
    json_ready,
)
from contracts.validators import parse_runs_model_uri

SOURCE_ID = str(uuid4())
PROCESSED_ID = str(uuid4())
CHECKSUM = "a" * 64
SOURCE_CHECKSUM = "b" * 64
TRANSFORM_HASH = "c" * 64
PIPELINE_RUN_ID = str(uuid4())
DATA_REQUEST_ID = str(uuid4())
TRAIN_REQUEST_ID = str(uuid4())
QA_REQUEST_ID = str(uuid4())
RUN_ID = "mlflow-run-abc123"
EXPERIMENT_ID = "42"


def _schema() -> DatasetSchema:
    return DatasetSchema(
        columns=[
            ColumnSchema(name="age", dtype="float", nullable=False),
            ColumnSchema(name="income", dtype="float", nullable=True),
            ColumnSchema(name="churn", dtype="int", nullable=False),
        ],
        row_count=100,
    )


def _lineage() -> DatasetLineage:
    return DatasetLineage(
        source_dataset_id=SOURCE_ID,
        processed_dataset_id=PROCESSED_ID,
        source_checksum_sha256=SOURCE_CHECKSUM,
        processed_checksum_sha256=CHECKSUM,
        transform_hash=TRANSFORM_HASH,
    )


def _quality_passed() -> QualityReport:
    return QualityReport(passed=True)


def _v1_skipped_checks() -> list[QACheckResult]:
    return [
        QACheckResult(
            name="robustness",
            status="SKIPPED",
            message="Robustness checks are not implemented in QA v1.",
        ),
        QACheckResult(
            name="fairness",
            status="SKIPPED",
            message="Fairness checks are not implemented in QA v1.",
        ),
        QACheckResult(
            name="champion_comparison",
            status="SKIPPED",
            message="Champion comparison is not implemented in QA v1.",
        ),
    ]


def _succeeded_data_result() -> DataAgentResult:
    return DataAgentResult(
        status="SUCCEEDED",
        pipeline_run_id=PIPELINE_RUN_ID,
        request_id=DATA_REQUEST_ID,
        source_dataset_id=SOURCE_ID,
        processed_dataset_id=PROCESSED_ID,
        checksum_sha256=CHECKSUM,
        format="csv",
        size_bytes=2048,
        dataset_schema=_schema(),
        quality_report=_quality_passed(),
        lineage=_lineage(),
        transform_hash=TRANSFORM_HASH,
    )


def _succeeded_training_result() -> TrainingResult:
    return TrainingResult(
        status="SUCCEEDED",
        pipeline_run_id=PIPELINE_RUN_ID,
        request_id=TRAIN_REQUEST_ID,
        experiment_id=EXPERIMENT_ID,
        run_id=RUN_ID,
        model_uri=f"runs:/{RUN_ID}/model",
        artifact_path="model",
        task_type="classification",
        target_column="churn",
        feature_columns=["age", "income"],
        model_type="RandomForestClassifier",
        random_seed=42,
        params={"n_estimators": "100"},
        metrics={"accuracy": 0.91, "f1": 0.88},
        processed_dataset_id=PROCESSED_ID,
        source_dataset_id=SOURCE_ID,
        dataset_checksum_sha256=CHECKSUM,
        transform_hash=TRANSFORM_HASH,
        lineage=_lineage(),
        registry_outcome="SKIPPED",
    )


def _qa_pass_report() -> QAReport:
    return QAReport(
        decision="PASS",
        pipeline_run_id=PIPELINE_RUN_ID,
        request_id=QA_REQUEST_ID,
        run_id=RUN_ID,
        model_uri=f"runs:/{RUN_ID}/model",
        task_type="classification",
        processed_dataset_id=PROCESSED_ID,
        dataset_checksum_sha256=CHECKSUM,
        checks=_v1_skipped_checks(),
        reasons=[],
        metrics_evaluated={"accuracy": 0.91, "f1": 0.88},
    )


def _eligible_gate() -> QualityGateDecision:
    return QualityGateDecision.from_qa_report(
        _qa_pass_report(),
        policy_id="default-v1",
        release_eligible=True,
    )


def test_pipeline_ref_forbids_extra_fields():
    with pytest.raises(ValidationError):
        PipelineRef(
            pipeline_run_id=PIPELINE_RUN_ID,
            request_id=DATA_REQUEST_ID,
            unexpected=True,
        )


def test_data_agent_result_roundtrip_json():
    result = _succeeded_data_result()
    payload = json_ready(result)
    restored = DataAgentResult.model_validate(payload)
    assert restored.status == "SUCCEEDED"
    assert restored.processed_dataset_id == PROCESSED_ID
    assert restored.checksum_sha256 == CHECKSUM
    assert restored.dataset_schema is not None
    assert restored.dataset_schema.column_names == ["age", "income", "churn"]


def test_data_agent_result_failed_rejects_success_only_fields():
    with pytest.raises(ValidationError, match="success-only"):
        DataAgentResult(
            status="FAILED",
            pipeline_run_id=PIPELINE_RUN_ID,
            request_id=DATA_REQUEST_ID,
            source_dataset_id=SOURCE_ID,
            checksum_sha256=CHECKSUM,
            quality_report=QualityReport(passed=False),
            error=AgentError(code="QUALITY_GATE", message="Too many nulls."),
        )


def test_data_agent_result_failed_keeps_quality_report():
    result = DataAgentResult(
        status="FAILED",
        pipeline_run_id=PIPELINE_RUN_ID,
        request_id=DATA_REQUEST_ID,
        source_dataset_id=SOURCE_ID,
        quality_report=QualityReport(passed=False),
        error=AgentError(code="QUALITY_GATE", message="Too many nulls."),
    )
    assert result.processed_dataset_id is None
    assert result.quality_report.passed is False


def test_dataset_lineage_requires_distinct_ids():
    with pytest.raises(ValidationError, match="must differ"):
        DatasetLineage(
            source_dataset_id=SOURCE_ID,
            processed_dataset_id=SOURCE_ID,
            source_checksum_sha256=SOURCE_CHECKSUM,
            processed_checksum_sha256=CHECKSUM,
            transform_hash=TRANSFORM_HASH,
        )


def test_training_request_rejects_invalid_dataset_uuid():
    with pytest.raises(ValidationError, match="UUID"):
        TrainingRequest(
            pipeline_run_id=PIPELINE_RUN_ID,
            request_id=TRAIN_REQUEST_ID,
            processed_dataset_id="not-a-uuid",
            dataset_checksum_sha256=CHECKSUM,
            dataset_schema=_schema(),
            task_type="classification",
            target_column="churn",
        )


def test_training_request_rejects_invalid_task_type():
    with pytest.raises(ValidationError):
        TrainingRequest(
            pipeline_run_id=PIPELINE_RUN_ID,
            request_id=TRAIN_REQUEST_ID,
            processed_dataset_id=PROCESSED_ID,
            dataset_checksum_sha256=CHECKSUM,
            dataset_schema=_schema(),
            task_type="clustering",
            target_column="churn",
        )


def test_training_request_rejects_target_feature_overlap():
    with pytest.raises(ValidationError, match="target_column"):
        TrainingRequest(
            pipeline_run_id=PIPELINE_RUN_ID,
            request_id=TRAIN_REQUEST_ID,
            processed_dataset_id=PROCESSED_ID,
            dataset_checksum_sha256=CHECKSUM,
            dataset_schema=_schema(),
            task_type="classification",
            target_column="churn",
            feature_columns=["age", "churn"],
        )


def test_training_request_defaults_feature_columns():
    request = TrainingRequest(
        pipeline_run_id=PIPELINE_RUN_ID,
        request_id=TRAIN_REQUEST_ID,
        processed_dataset_id=PROCESSED_ID,
        dataset_checksum_sha256=CHECKSUM,
        dataset_schema=_schema(),
        task_type="classification",
        target_column="churn",
    )
    assert request.feature_columns == ["age", "income"]


def test_training_result_requires_run_model_checksum_on_success():
    base = _succeeded_training_result().model_dump()
    for field in ("run_id", "model_uri", "dataset_checksum_sha256"):
        payload = dict(base)
        payload[field] = None
        with pytest.raises(ValidationError):
            TrainingResult.model_validate(payload)


def test_training_result_allows_registry_failure_with_success():
    payload = _succeeded_training_result().model_dump()
    payload["registry_outcome"] = "FAILED"
    payload["registry_error"] = {
        "code": "REGISTRY_UNAVAILABLE",
        "message": "Model Registry temporarily unavailable.",
        "retryable": True,
        "details": {},
    }
    result = TrainingResult.model_validate(payload)
    assert result.status == "SUCCEEDED"
    assert result.registry_outcome == "FAILED"
    assert result.registry_error is not None
    assert result.model_uri == f"runs:/{RUN_ID}/model"


def test_training_result_registered_requires_candidate_alias():
    payload = _succeeded_training_result().model_dump()
    payload["registry_outcome"] = "REGISTERED"
    payload["registered_model_name"] = "churn-classifier"
    payload["model_version"] = "1"
    with pytest.raises(ValidationError, match="candidate_alias"):
        TrainingResult.model_validate(payload)


def test_training_result_rejects_nan_metrics():
    payload = _succeeded_training_result().model_dump()
    payload["metrics"] = {"accuracy": nan}
    with pytest.raises(ValidationError, match="finite"):
        TrainingResult.model_validate(payload)


def test_qa_report_accepts_pass_fail_error():
    assert _qa_pass_report().decision == "PASS"

    fail = QAReport(
        decision="FAIL",
        pipeline_run_id=PIPELINE_RUN_ID,
        request_id=QA_REQUEST_ID,
        run_id=RUN_ID,
        model_uri=f"runs:/{RUN_ID}/model",
        task_type="classification",
        processed_dataset_id=PROCESSED_ID,
        dataset_checksum_sha256=CHECKSUM,
        checks=_v1_skipped_checks(),
        reasons=["accuracy 0.40 below minimum 0.80"],
        metrics_evaluated={"accuracy": 0.40},
    )
    assert fail.decision == "FAIL"

    error = QAReport(
        decision="ERROR",
        pipeline_run_id=PIPELINE_RUN_ID,
        request_id=QA_REQUEST_ID,
        run_id=RUN_ID,
        model_uri=f"runs:/{RUN_ID}/model",
        task_type="classification",
        processed_dataset_id=PROCESSED_ID,
        dataset_checksum_sha256=CHECKSUM,
        checks=_v1_skipped_checks(),
        reasons=["metrics payload missing"],
        error=AgentError(code="QA_INPUT", message="Missing metrics."),
    )
    assert error.decision == "ERROR"


def test_qa_report_fail_requires_reasons():
    with pytest.raises(ValidationError, match="reasons"):
        QAReport(
            decision="FAIL",
            pipeline_run_id=PIPELINE_RUN_ID,
            request_id=QA_REQUEST_ID,
            run_id=RUN_ID,
            model_uri=f"runs:/{RUN_ID}/model",
            task_type="classification",
            processed_dataset_id=PROCESSED_ID,
            dataset_checksum_sha256=CHECKSUM,
            checks=_v1_skipped_checks(),
            reasons=[],
        )


def test_qa_report_pass_rejects_error_checks():
    checks = _v1_skipped_checks() + [
        QACheckResult(
            name="accuracy",
            status="ERROR",
            message="metric missing",
        )
    ]
    with pytest.raises(ValidationError, match="FAIL or ERROR"):
        QAReport(
            decision="PASS",
            pipeline_run_id=PIPELINE_RUN_ID,
            request_id=QA_REQUEST_ID,
            run_id=RUN_ID,
            model_uri=f"runs:/{RUN_ID}/model",
            task_type="classification",
            processed_dataset_id=PROCESSED_ID,
            dataset_checksum_sha256=CHECKSUM,
            checks=checks,
            metrics_evaluated={"accuracy": 0.91},
        )


def test_qa_report_rejects_nan_and_inf_metrics():
    with pytest.raises(ValidationError, match="finite"):
        QAReport(
            decision="PASS",
            pipeline_run_id=PIPELINE_RUN_ID,
            request_id=QA_REQUEST_ID,
            run_id=RUN_ID,
            model_uri=f"runs:/{RUN_ID}/model",
            task_type="classification",
            processed_dataset_id=PROCESSED_ID,
            dataset_checksum_sha256=CHECKSUM,
            checks=_v1_skipped_checks(),
            metrics_evaluated={"accuracy": nan},
        )
    with pytest.raises(ValidationError, match="finite"):
        QAReport(
            decision="PASS",
            pipeline_run_id=PIPELINE_RUN_ID,
            request_id=QA_REQUEST_ID,
            run_id=RUN_ID,
            model_uri=f"runs:/{RUN_ID}/model",
            task_type="classification",
            processed_dataset_id=PROCESSED_ID,
            dataset_checksum_sha256=CHECKSUM,
            checks=_v1_skipped_checks(),
            metrics_evaluated={"accuracy": inf},
        )


def test_qa_policy_rejects_unsupported_v1_flags():
    with pytest.raises(ValidationError, match="evaluate_robustness"):
        QAPolicy(evaluate_robustness=True)


def test_invalid_model_uri_rejected():
    with pytest.raises(ValueError, match="runs:/"):
        parse_runs_model_uri("s3://bucket/model")
    with pytest.raises(ValueError, match="runs:/"):
        parse_runs_model_uri("runs:/only-run-id")
    bad = _succeeded_training_result().model_dump()
    bad["model_uri"] = "s3://models/x"
    with pytest.raises(ValidationError):
        TrainingResult.model_validate(bad)


def test_quality_gate_cannot_approve_failed_qa():
    fail_report = QAReport(
        decision="FAIL",
        pipeline_run_id=PIPELINE_RUN_ID,
        request_id=QA_REQUEST_ID,
        run_id=RUN_ID,
        model_uri=f"runs:/{RUN_ID}/model",
        task_type="classification",
        processed_dataset_id=PROCESSED_ID,
        dataset_checksum_sha256=CHECKSUM,
        checks=_v1_skipped_checks(),
        reasons=["f1 below threshold"],
    )
    with pytest.raises(ValidationError, match="release_eligible"):
        QualityGateDecision(
            pipeline_run_id=PIPELINE_RUN_ID,
            qa_decision=fail_report.decision,
            release_eligible=True,
            policy_id="default-v1",
            run_id=RUN_ID,
            model_uri=f"runs:/{RUN_ID}/model",
            processed_dataset_id=PROCESSED_ID,
            reasons=["should not approve"],
        )

    denied = QualityGateDecision.from_qa_report(
        fail_report,
        policy_id="default-v1",
    )
    assert denied.release_eligible is False


def test_quality_gate_defaults_ineligible_even_on_qa_pass():
    gate = QualityGateDecision.from_qa_report(
        _qa_pass_report(),
        policy_id="default-v1",
    )
    assert gate.release_eligible is False
    assert gate.reasons


def test_quality_gate_binds_candidate_identity():
    gate = _eligible_gate()
    assert gate.run_id == RUN_ID
    assert gate.model_uri == f"runs:/{RUN_ID}/model"
    assert gate.processed_dataset_id == PROCESSED_ID


def test_release_request_requires_human_approval():
    gate = _eligible_gate()
    unapproved = HumanApproval(
        pipeline_run_id=PIPELINE_RUN_ID,
        approved=False,
        approver="reviewer@example.com",
    )
    with pytest.raises(ValidationError, match="human approval"):
        ReleaseRequest(
            pipeline_run_id=PIPELINE_RUN_ID,
            request_id=str(uuid4()),
            quality_gate=gate,
            human_approval=unapproved,
            run_id=RUN_ID,
            model_uri=f"runs:/{RUN_ID}/model",
            processed_dataset_id=PROCESSED_ID,
        )


def test_release_request_rejects_candidate_mismatch():
    gate = _eligible_gate()
    approval = HumanApproval(
        pipeline_run_id=PIPELINE_RUN_ID,
        approved=True,
        approver="reviewer@example.com",
        approved_at=datetime.now(timezone.utc),
    )
    with pytest.raises(ValidationError, match="run_id"):
        ReleaseRequest(
            pipeline_run_id=PIPELINE_RUN_ID,
            request_id=str(uuid4()),
            quality_gate=gate,
            human_approval=approval,
            run_id="other-run",
            model_uri="runs:/other-run/model",
            processed_dataset_id=PROCESSED_ID,
        )


def test_release_request_succeeds_with_gate_and_approval():
    gate = _eligible_gate()
    approval = HumanApproval(
        pipeline_run_id=PIPELINE_RUN_ID,
        approved=True,
        approver="reviewer@example.com",
        approved_at=datetime.now(timezone.utc),
    )
    release = ReleaseRequest(
        pipeline_run_id=PIPELINE_RUN_ID,
        request_id=str(uuid4()),
        quality_gate=gate,
        human_approval=approval,
        run_id=RUN_ID,
        model_uri=f"runs:/{RUN_ID}/model",
        processed_dataset_id=PROCESSED_ID,
    )
    assert release.quality_gate.release_eligible is True
    assert release.human_approval.approved is True
    assert release.processed_dataset_id == gate.processed_dataset_id


def test_human_approval_requires_timestamp_when_approved():
    with pytest.raises(ValidationError, match="approved_at"):
        HumanApproval(
            pipeline_run_id=PIPELINE_RUN_ID,
            approved=True,
            approver="reviewer@example.com",
        )


def test_data_training_qa_handoff_with_shared_fixtures():
    data_result = _succeeded_data_result()
    data_json = json_ready(data_result)
    data = DataAgentResult.model_validate(data_json)

    training_request = TrainingRequest(
        pipeline_run_id=data.pipeline_run_id,
        request_id=TRAIN_REQUEST_ID,
        processed_dataset_id=data.processed_dataset_id,
        dataset_checksum_sha256=data.checksum_sha256,
        dataset_schema=data.dataset_schema,
        source_dataset_id=data.source_dataset_id,
        transform_hash=data.transform_hash,
        task_type="classification",
        target_column="churn",
    )
    assert training_request.feature_columns == ["age", "income"]

    training_result = _succeeded_training_result()
    training_json = json_ready(training_result)
    training = TrainingResult.model_validate(training_json)
    assert training.dataset_checksum_sha256 == data.checksum_sha256
    assert training.processed_dataset_id == data.processed_dataset_id
    assert training.task_type == "classification"
    assert training.target_column == "churn"
    assert training.feature_columns == ["age", "income"]
    assert training.random_seed == 42
    assert training.params["n_estimators"] == "100"
    assert training.metrics["accuracy"] == 0.91
    assert training.model_uri.startswith(f"runs:/{training.run_id}/")

    qa_request = QAEvaluationRequest(
        pipeline_run_id=training.pipeline_run_id,
        request_id=QA_REQUEST_ID,
        training=training,
        policy=QAPolicy(
            metric_bounds=[
                MetricBound(metric_name="accuracy", minimum=0.8),
                MetricBound(metric_name="f1", minimum=0.7),
            ],
            compare_to_champion=False,
            evaluate_robustness=False,
            evaluate_fairness=False,
        ),
    )
    assert qa_request.policy.compare_to_champion is False

    qa_report = _qa_pass_report()
    qa_json = json_ready(qa_report)
    qa = QAReport.model_validate(qa_json)
    assert qa.decision == "PASS"
    assert qa.dataset_checksum_sha256 == training.dataset_checksum_sha256
    assert qa.model_uri == training.model_uri

    gate = QualityGateDecision.from_qa_report(
        qa,
        policy_id="default-v1",
        release_eligible=True,
    )
    assert gate.release_eligible is True
    assert gate.run_id == training.run_id
