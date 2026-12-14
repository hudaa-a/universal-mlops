"""Unit tests for QA Agent orchestration (mocked Tracking / datasets)."""

from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import patch
from uuid import UUID, uuid4

import pytest
from pydantic import ValidationError

from contracts import json_ready
from contracts.data import DatasetLineage
from contracts.qa import (
    MetricBound,
    QAEvaluationRequest,
    QAPolicy,
    QAReport,
)
from contracts.training import TrainingResult
from datasets.models import Dataset
from qa_agent import evaluate_qa
from qa_agent.errors import QAValidationError
from tracking.errors import RunNotFoundError, TrackingUnavailableError

SOURCE_ID = str(uuid4())
PROCESSED_ID = str(uuid4())
CHECKSUM = "a" * 64
TRANSFORM = "c" * 64
PIPELINE = str(uuid4())
REQUEST_ID = str(uuid4())
RUN_ID = "runqa0001abcdef"
EXPERIMENT_ID = "42"


def _lineage() -> DatasetLineage:
    return DatasetLineage(
        source_dataset_id=SOURCE_ID,
        processed_dataset_id=PROCESSED_ID,
        source_checksum_sha256="b" * 64,
        processed_checksum_sha256=CHECKSUM,
        transform_hash=TRANSFORM,
    )


def _training(**overrides) -> TrainingResult:
    values = {
        "status": "SUCCEEDED",
        "pipeline_run_id": PIPELINE,
        "request_id": str(uuid4()),
        "experiment_id": EXPERIMENT_ID,
        "run_id": RUN_ID,
        "model_uri": f"runs:/{RUN_ID}/model",
        "artifact_path": "model",
        "task_type": "classification",
        "target_column": "churn",
        "feature_columns": ["age", "income"],
        "model_type": "RandomForestClassifier",
        "random_seed": 42,
        "params": {"n_estimators": "100"},
        "metrics": {"accuracy": 0.91, "f1": 0.88, "precision": 0.9, "recall": 0.85},
        "processed_dataset_id": PROCESSED_ID,
        "source_dataset_id": SOURCE_ID,
        "dataset_checksum_sha256": CHECKSUM,
        "transform_hash": TRANSFORM,
        "lineage": _lineage(),
        "registry_outcome": "SKIPPED",
    }
    values.update(overrides)
    return TrainingResult(**values)


def _request(
    training: TrainingResult | None = None,
    **policy_overrides,
) -> QAEvaluationRequest:
    bounds = policy_overrides.pop(
        "metric_bounds",
        [
            MetricBound(metric_name="accuracy", minimum=0.8),
            MetricBound(metric_name="f1", minimum=0.7),
        ],
    )
    policy = QAPolicy(metric_bounds=bounds, **policy_overrides)
    return QAEvaluationRequest(
        pipeline_run_id=PIPELINE,
        request_id=REQUEST_ID,
        training=training or _training(),
        policy=policy,
    )


def _finished_run():
    return SimpleNamespace(
        info=SimpleNamespace(
            run_id=RUN_ID,
            experiment_id=EXPERIMENT_ID,
            status="FINISHED",
        )
    )


def _dataset() -> Dataset:
    return Dataset(
        id=UUID(PROCESSED_ID),
        name="processed",
        format="csv",
        bucket="mlops",
        object_key="datasets/p/out.csv",
        original_filename="out.csv",
        content_type="text/csv",
        size_bytes=100,
        checksum_sha256=CHECKSUM,
        status="ready",
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )


def _skipped_names(report: QAReport) -> set[str]:
    return {
        check.name
        for check in report.checks
        if check.status == "SKIPPED"
    }


@patch("qa_agent.lineage.get_dataset")
@patch("qa_agent.lineage.get_run")
def test_evaluate_qa_pass(mock_get_run, mock_get_dataset):
    mock_get_run.return_value = _finished_run()
    mock_get_dataset.return_value = _dataset()

    report = evaluate_qa(_request())
    assert isinstance(report, QAReport)
    assert report.decision == "PASS"
    assert report.error is None
    assert report.reasons == []
    assert report.metrics_evaluated["accuracy"] == 0.91
    assert _skipped_names(report) >= {
        "robustness",
        "fairness",
        "champion_comparison",
    }
    QAReport.model_validate(json_ready(report))


@patch("qa_agent.lineage.get_dataset")
@patch("qa_agent.lineage.get_run")
def test_evaluate_qa_fail_threshold(mock_get_run, mock_get_dataset):
    mock_get_run.return_value = _finished_run()
    mock_get_dataset.return_value = _dataset()
    training = _training(metrics={"accuracy": 0.5, "f1": 0.4})
    report = evaluate_qa(
        _request(
            training,
            metric_bounds=[MetricBound(metric_name="accuracy", minimum=0.9)],
        )
    )
    assert report.decision == "FAIL"
    assert report.error is None
    assert report.reasons
    assert any(check.status == "FAIL" for check in report.checks)
    assert "champion_comparison" in _skipped_names(report)


@patch("qa_agent.lineage.get_dataset")
@patch("qa_agent.lineage.get_run")
def test_evaluate_qa_regression_metrics(mock_get_run, mock_get_dataset):
    mock_get_run.return_value = _finished_run()
    mock_get_dataset.return_value = _dataset()
    training = _training(
        task_type="regression",
        target_column="y",
        feature_columns=["x1", "x2"],
        model_type="LinearRegression",
        metrics={"rmse": 0.2, "mae": 0.1, "r2": 0.95, "mse": 0.04},
    )
    report = evaluate_qa(
        _request(
            training,
            metric_bounds=[
                MetricBound(metric_name="rmse", maximum=0.5),
                MetricBound(metric_name="r2", minimum=0.8),
            ],
        )
    )
    assert report.decision == "PASS"
    assert report.task_type == "regression"


def test_invalid_request_raises_validation_error():
    with pytest.raises(QAValidationError):
        evaluate_qa(
            {
                "pipeline_run_id": PIPELINE,
                "request_id": REQUEST_ID,
                "training": {"status": "FAILED"},
            }
        )


def test_policy_rejects_enabled_champion_flag():
    with pytest.raises(ValidationError):
        QAPolicy(compare_to_champion=True)


def test_disabled_unsupported_checks_are_skipped_in_report():
    with (
        patch("qa_agent.lineage.get_run", return_value=_finished_run()),
        patch("qa_agent.lineage.get_dataset", return_value=_dataset()),
    ):
        report = evaluate_qa(
            _request(
                compare_to_champion=False,
                evaluate_robustness=False,
                evaluate_fairness=False,
            )
        )
    by_name = {check.name: check for check in report.checks}
    assert by_name["champion_comparison"].status == "SKIPPED"
    assert by_name["robustness"].status == "SKIPPED"
    assert by_name["fairness"].status == "SKIPPED"


@patch("qa_agent.lineage.get_dataset")
@patch("qa_agent.lineage.get_run")
def test_mlflow_unavailable_returns_error(mock_get_run, mock_get_dataset):
    mock_get_run.side_effect = TrackingUnavailableError("tracking down")
    report = evaluate_qa(_request())
    assert report.decision == "ERROR"
    assert report.error is not None
    assert report.error.code == "TRACKING_UNAVAILABLE"
    assert report.reasons
    assert _skipped_names(report) >= {
        "robustness",
        "fairness",
        "champion_comparison",
    }


@patch("qa_agent.lineage.get_dataset")
@patch("qa_agent.lineage.get_run")
def test_missing_run_fails(mock_get_run, mock_get_dataset):
    mock_get_run.side_effect = RunNotFoundError("missing")
    mock_get_dataset.return_value = _dataset()
    report = evaluate_qa(_request())
    assert report.decision == "FAIL"
    assert any(
        check.name == "training_run" and check.status == "FAIL"
        for check in report.checks
    )


@patch("qa_agent.lineage.get_dataset")
@patch("qa_agent.lineage.get_run")
def test_checksum_mismatch_fails(mock_get_run, mock_get_dataset):
    from dataclasses import replace

    mock_get_run.return_value = _finished_run()
    mock_get_dataset.return_value = replace(_dataset(), checksum_sha256="f" * 64)
    report = evaluate_qa(_request())
    assert report.decision == "FAIL"
    assert any(
        check.name == "dataset_lineage" and check.status == "FAIL"
        for check in report.checks
    )


@patch("qa_agent.lineage.get_dataset")
@patch("qa_agent.lineage.get_run")
def test_can_skip_infra_verification(mock_get_run, mock_get_dataset):
    report = evaluate_qa(
        _request(),
        verify_mlflow_run=False,
        verify_dataset=False,
    )
    assert report.decision == "PASS"
    mock_get_run.assert_not_called()
    mock_get_dataset.assert_not_called()
