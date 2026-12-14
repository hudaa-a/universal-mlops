"""Unit tests for QA metric-bound evaluation helpers."""

from __future__ import annotations

from contracts.qa import MetricBound, QAPolicy
from qa_agent.checks import (
    aggregate_decision,
    evaluate_metric_bounds,
    v1_skipped_checks,
)


def test_v1_skipped_checks_include_required_names():
    checks = v1_skipped_checks()
    names = {check.name for check in checks}
    assert names == {"robustness", "fairness", "champion_comparison"}
    assert all(check.status == "SKIPPED" for check in checks)


def test_metric_bounds_pass():
    policy = QAPolicy(
        metric_bounds=[
            MetricBound(metric_name="accuracy", minimum=0.8),
            MetricBound(metric_name="f1", minimum=0.7),
        ]
    )
    results = evaluate_metric_bounds(
        {"accuracy": 0.91, "f1": 0.88},
        policy,
    )
    assert all(item.status == "PASS" for item in results)
    decision, reasons = aggregate_decision(results + v1_skipped_checks())
    assert decision == "PASS"
    assert reasons == []


def test_metric_bounds_fail_below_minimum():
    policy = QAPolicy(
        metric_bounds=[MetricBound(metric_name="accuracy", minimum=0.95)]
    )
    results = evaluate_metric_bounds({"accuracy": 0.91}, policy)
    assert results[0].status == "FAIL"
    assert results[0].observed_value == 0.91
    decision, reasons = aggregate_decision(results + v1_skipped_checks())
    assert decision == "FAIL"
    assert reasons


def test_metric_bounds_fail_above_maximum():
    policy = QAPolicy(
        metric_bounds=[MetricBound(metric_name="rmse", maximum=0.5)]
    )
    results = evaluate_metric_bounds({"rmse": 1.2}, policy)
    assert results[0].status == "FAIL"


def test_missing_metric_fails_when_required():
    policy = QAPolicy(
        metric_bounds=[MetricBound(metric_name="f1", minimum=0.5)],
        require_all_metrics_present=True,
    )
    results = evaluate_metric_bounds({"accuracy": 0.9}, policy)
    assert results[0].status == "FAIL"


def test_missing_metric_skipped_when_not_required():
    policy = QAPolicy(
        metric_bounds=[MetricBound(metric_name="f1", minimum=0.5)],
        require_all_metrics_present=False,
    )
    results = evaluate_metric_bounds({"accuracy": 0.9}, policy)
    assert results[0].status == "SKIPPED"
    decision, _ = aggregate_decision(results + v1_skipped_checks())
    assert decision == "PASS"
