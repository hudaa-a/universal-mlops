"""Unit tests for Quality Gate evaluation (no PostgreSQL)."""

from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4

import pytest
from pydantic import ValidationError

from contracts.qa import QACheckResult, QAReport
from quality_gate import (
    QualityGatePolicy,
    QualityGateValidationError,
    evaluate_quality_gate,
)

PIPELINE = str(uuid4())
REQUEST = str(uuid4())
RUN_ID = "a" * 32
CHECKSUM = "b" * 64
DATASET_ID = str(uuid4())


def _skipped() -> list[QACheckResult]:
    return [
        QACheckResult(name="robustness", status="SKIPPED", message="n/a"),
        QACheckResult(name="fairness", status="SKIPPED", message="n/a"),
        QACheckResult(
            name="champion_comparison", status="SKIPPED", message="n/a"
        ),
    ]


def _report(decision: str = "PASS", **overrides) -> QAReport:
    values = {
        "decision": decision,
        "pipeline_run_id": PIPELINE,
        "request_id": REQUEST,
        "run_id": RUN_ID,
        "model_uri": f"runs:/{RUN_ID}/model",
        "task_type": "classification",
        "processed_dataset_id": DATASET_ID,
        "dataset_checksum_sha256": CHECKSUM,
        "checks": _skipped(),
        "reasons": [] if decision == "PASS" else ["metric failed"],
        "metrics_evaluated": {"accuracy": 0.9},
        "error": None
        if decision != "ERROR"
        else {
            "code": "QA_ERROR",
            "message": "tracking down",
            "retryable": True,
        },
    }
    values.update(overrides)
    return QAReport.model_validate(values)


def test_pass_grants_eligibility_explicitly():
    when = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
    decision = evaluate_quality_gate(_report("PASS"), decided_at=when)
    assert decision.release_eligible is True
    assert decision.qa_decision == "PASS"
    assert decision.policy_id == "default-v1"
    assert decision.reasons == []
    assert decision.decided_at == when
    assert decision.run_id == RUN_ID


def test_fail_rejects_progression():
    decision = evaluate_quality_gate(_report("FAIL"))
    assert decision.release_eligible is False
    assert decision.qa_decision == "FAIL"
    assert decision.reasons
    assert any("rejected" in r.lower() or "fail" in r.lower() for r in decision.reasons)


def test_error_rejects_progression():
    decision = evaluate_quality_gate(_report("ERROR"))
    assert decision.release_eligible is False
    assert decision.qa_decision == "ERROR"
    assert decision.reasons


def test_policy_can_deny_even_on_pass():
    policy = QualityGatePolicy(policy_id="strict-v1", grant_on_qa_pass=False)
    decision = evaluate_quality_gate(_report("PASS"), policy=policy)
    assert decision.release_eligible is False
    assert decision.policy_id == "strict-v1"
    assert decision.reasons


def test_cannot_set_eligible_on_fail_via_contract():
    with pytest.raises(ValidationError):
        from contracts.gate import QualityGateDecision

        QualityGateDecision(
            pipeline_run_id=PIPELINE,
            qa_decision="FAIL",
            release_eligible=True,
            policy_id="default-v1",
            run_id=RUN_ID,
            model_uri=f"runs:/{RUN_ID}/model",
            processed_dataset_id=DATASET_ID,
            reasons=["x"],
        )


def test_invalid_report_raises_validation_error():
    with pytest.raises(QualityGateValidationError):
        evaluate_quality_gate({"decision": "PASS"})


def test_policy_id_must_be_non_empty():
    with pytest.raises(ValueError, match="policy_id"):
        QualityGatePolicy(policy_id="   ")


def test_mapping_input_accepted():
    payload = _report("PASS").model_dump(mode="json")
    decision = evaluate_quality_gate(payload)
    assert decision.release_eligible is True
