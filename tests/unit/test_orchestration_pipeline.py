"""Unit tests for LangGraph orchestration (injected agent callables)."""

from __future__ import annotations

from uuid import uuid4

from contracts.common import AgentError, ColumnSchema, DatasetSchema
from contracts.data import (
    DataAgentRequest,
    DataAgentResult,
    DatasetLineage,
    QualityReport,
)
from contracts.qa import MetricBound, QACheckResult, QAPolicy, QAReport
from contracts.training import TrainingResult
from orchestration import PipelineRunConfig, QualityGateSpec, TrainingSpec, run_pipeline
from quality_gate import evaluate_quality_gate
from quality_gate.policy import QualityGatePolicy

PIPELINE = str(uuid4())
DATA_REQ = str(uuid4())
RUN_ID = "f" * 32
CHECKSUM = "a" * 64
SOURCE_ID = str(uuid4())
PROCESSED_ID = str(uuid4())
TRANSFORM = "b" * 64


def _schema() -> DatasetSchema:
    return DatasetSchema(
        columns=[
            ColumnSchema(name="age", dtype="int64", nullable=False),
            ColumnSchema(name="income", dtype="int64", nullable=False),
            ColumnSchema(name="churn", dtype="int64", nullable=False),
        ],
        row_count=10,
    )


def _skipped() -> list[QACheckResult]:
    return [
        QACheckResult(name="robustness", status="SKIPPED", message="n/a"),
        QACheckResult(name="fairness", status="SKIPPED", message="n/a"),
        QACheckResult(
            name="champion_comparison", status="SKIPPED", message="n/a"
        ),
    ]


def _data_ok() -> DataAgentResult:
    return DataAgentResult(
        status="SUCCEEDED",
        pipeline_run_id=PIPELINE,
        request_id=DATA_REQ,
        source_dataset_id=SOURCE_ID,
        processed_dataset_id=PROCESSED_ID,
        checksum_sha256=CHECKSUM,
        format="csv",
        size_bytes=100,
        dataset_schema=_schema(),
        quality_report=QualityReport(passed=True),
        lineage=_lineage(),
        transform_hash=TRANSFORM,
    )


def _lineage() -> DatasetLineage:
    return DatasetLineage(
        source_dataset_id=SOURCE_ID,
        processed_dataset_id=PROCESSED_ID,
        source_checksum_sha256=CHECKSUM,
        processed_checksum_sha256=CHECKSUM,
        transform_hash=TRANSFORM,
    )


def _training_ok() -> TrainingResult:
    return TrainingResult(
        status="SUCCEEDED",
        pipeline_run_id=PIPELINE,
        request_id=f"{PIPELINE}:training",
        processed_dataset_id=PROCESSED_ID,
        dataset_checksum_sha256=CHECKSUM,
        source_dataset_id=SOURCE_ID,
        transform_hash=TRANSFORM,
        task_type="classification",
        target_column="churn",
        feature_columns=["age", "income"],
        model_type="RandomForestClassifier",
        random_seed=42,
        params={"n_estimators": "10"},
        metrics={"accuracy": 0.9, "f1": 0.88},
        run_id=RUN_ID,
        experiment_id="1",
        model_uri=f"runs:/{RUN_ID}/model",
        artifact_path="model",
        lineage=_lineage(),
        registry_outcome="SKIPPED",
    )


def _qa_report(decision: str = "PASS") -> QAReport:
    payload = {
        "decision": decision,
        "pipeline_run_id": PIPELINE,
        "request_id": f"{PIPELINE}:qa",
        "run_id": RUN_ID,
        "model_uri": f"runs:/{RUN_ID}/model",
        "task_type": "classification",
        "processed_dataset_id": PROCESSED_ID,
        "dataset_checksum_sha256": CHECKSUM,
        "checks": _skipped(),
        "reasons": [] if decision == "PASS" else ["metric fail"],
        "metrics_evaluated": {"accuracy": 0.9, "f1": 0.88},
    }
    if decision == "ERROR":
        payload["error"] = {
            "code": "QA_ERROR",
            "message": "tracking down",
            "retryable": True,
        }
    return QAReport.model_validate(payload)


def _config(*, release_eligible: bool = True) -> PipelineRunConfig:
    return PipelineRunConfig(
        pipeline_run_id=PIPELINE,
        data=DataAgentRequest(
            pipeline_run_id=PIPELINE,
            request_id=DATA_REQ,
            source_dataset_id=SOURCE_ID,
        ),
        training=TrainingSpec(
            task_type="classification",
            target_column="churn",
            feature_columns=["age", "income"],
            random_seed=42,
        ),
        qa_policy=QAPolicy(
            metric_bounds=[MetricBound(metric_name="accuracy", minimum=0.8)]
        ),
        quality_gate=QualityGateSpec(
            policy_id="default-v1",
            release_eligible=release_eligible,
        ),
    )


def test_successful_pipeline_uses_quality_gate_service():
    gate_calls: list[dict] = []

    def prepare(_req, **_kw):
        return _data_ok()

    def train(req, **_kw):
        assert req.pipeline_run_id == PIPELINE
        assert req.processed_dataset_id == PROCESSED_ID
        assert req.dataset_checksum_sha256 == CHECKSUM
        return _training_ok()

    def qa(req, **_kw):
        assert req.pipeline_run_id == PIPELINE
        assert req.training.run_id == RUN_ID
        return _qa_report("PASS")

    def gate(report, *, spec, persist, postgres_settings=None):
        gate_calls.append(
            {
                "decision": report.decision,
                "persist": persist,
                "release_eligible": spec.release_eligible,
                "policy_id": spec.policy_id,
            }
        )
        # Real service path without DB persistence.
        return evaluate_quality_gate(
            report,
            policy=QualityGatePolicy(
                policy_id=spec.policy_id,
                grant_on_qa_pass=bool(spec.release_eligible),
            ),
            persist=False,
        )

    result = run_pipeline(
        _config(release_eligible=True),
        prepare_dataset_fn=prepare,
        train_model_fn=train,
        evaluate_qa_fn=qa,
        evaluate_quality_gate_fn=gate,
        persist_quality_gate=True,
    )
    assert result.status == "SUCCEEDED"
    assert result.quality_gate is not None
    assert result.quality_gate.release_eligible is True
    assert result.quality_gate.run_id == RUN_ID
    assert result.pipeline_run_id == PIPELINE
    assert gate_calls and gate_calls[0]["persist"] is True
    assert {m.node for m in result.node_meta} >= {
        "data",
        "training",
        "qa",
        "apply_gate",
    }


def test_data_failure_stops_before_training():
    def prepare(_req, **_kw):
        return DataAgentResult(
            status="FAILED",
            pipeline_run_id=PIPELINE,
            request_id=DATA_REQ,
            source_dataset_id=SOURCE_ID,
            quality_report=QualityReport(passed=False),
            error=AgentError(code="QUALITY_FAILED", message="nulls"),
        )

    train_calls = []

    def train(*_a, **_k):
        train_calls.append(1)
        raise AssertionError("training must not run")

    result = run_pipeline(
        _config(),
        prepare_dataset_fn=prepare,
        train_model_fn=train,
        evaluate_qa_fn=lambda *_a, **_k: _qa_report(),
        persist_quality_gate=False,
    )
    assert result.status == "FAILED"
    assert result.stopped_at == "data"
    assert result.training_result is None
    assert train_calls == []


def test_training_failure_stops_before_qa():
    def prepare(_req, **_kw):
        return _data_ok()

    def train(_req, **_kw):
        return TrainingResult(
            status="FAILED",
            pipeline_run_id=PIPELINE,
            request_id=f"{PIPELINE}:training",
            processed_dataset_id=PROCESSED_ID,
            dataset_checksum_sha256=CHECKSUM,
            task_type="classification",
            target_column="churn",
            feature_columns=["age", "income"],
            error=AgentError(code="TRAIN_FAIL", message="bad data"),
        )

    qa_calls = []

    def qa(*_a, **_k):
        qa_calls.append(1)
        raise AssertionError("qa must not run")

    result = run_pipeline(
        _config(),
        prepare_dataset_fn=prepare,
        train_model_fn=train,
        evaluate_qa_fn=qa,
        persist_quality_gate=False,
    )
    assert result.status == "FAILED"
    assert result.stopped_at == "training"
    assert qa_calls == []


def test_qa_error_stops_before_gate():
    def prepare(_req, **_kw):
        return _data_ok()

    def train(_req, **_kw):
        return _training_ok()

    def qa(_req, **_kw):
        return _qa_report("ERROR")

    gate_calls = []

    def gate(*_a, **_k):
        gate_calls.append(1)
        raise AssertionError("gate must not run on QA ERROR")

    result = run_pipeline(
        _config(),
        prepare_dataset_fn=prepare,
        train_model_fn=train,
        evaluate_qa_fn=qa,
        evaluate_quality_gate_fn=gate,
        persist_quality_gate=False,
    )
    assert result.status == "ERROR"
    assert result.stopped_at == "qa"
    assert gate_calls == []


def test_qa_fail_reaches_gate_ineligible():
    def prepare(_req, **_kw):
        return _data_ok()

    def train(_req, **_kw):
        return _training_ok()

    def qa(_req, **_kw):
        return _qa_report("FAIL")

    result = run_pipeline(
        _config(release_eligible=True),
        prepare_dataset_fn=prepare,
        train_model_fn=train,
        evaluate_qa_fn=qa,
        persist_quality_gate=False,
    )
    assert result.status == "FAILED"
    assert result.quality_gate is not None
    assert result.quality_gate.release_eligible is False
    assert result.quality_gate.qa_decision == "FAIL"


def test_pass_with_grant_disabled_is_ineligible():
    def prepare(_req, **_kw):
        return _data_ok()

    def train(_req, **_kw):
        return _training_ok()

    def qa(_req, **_kw):
        return _qa_report("PASS")

    result = run_pipeline(
        _config(release_eligible=False),
        prepare_dataset_fn=prepare,
        train_model_fn=train,
        evaluate_qa_fn=qa,
        persist_quality_gate=False,
    )
    assert result.status == "SUCCEEDED"
    assert result.quality_gate is not None
    assert result.quality_gate.release_eligible is False
