"""QA check builders: thresholds and explicit v1 SKIPPED checks."""

from __future__ import annotations

from contracts.enums import QADecision
from contracts.qa import MetricBound, QACheckResult, QAPolicy


_V1_SKIPPED: tuple[tuple[str, str], ...] = (
    (
        "robustness",
        "Robustness checks are not implemented in QA v1.",
    ),
    (
        "fairness",
        "Fairness checks are not implemented in QA v1.",
    ),
    (
        "champion_comparison",
        "Champion comparison is not implemented in QA v1.",
    ),
)


def v1_skipped_checks() -> list[QACheckResult]:
    """Always-emitted SKIPPED checks required by ``QAReport`` v1 invariants."""
    return [
        QACheckResult(name=name, status="SKIPPED", message=message)
        for name, message in _V1_SKIPPED
    ]


def evaluate_metric_bounds(
    metrics: dict[str, float],
    policy: QAPolicy,
) -> list[QACheckResult]:
    """Evaluate ``policy.metric_bounds`` against Training metrics.

    Missing metrics yield FAIL when ``require_all_metrics_present`` is true
    (default), otherwise SKIPPED for that bound.
    """
    results: list[QACheckResult] = []
    for bound in policy.metric_bounds:
        results.append(_evaluate_one_bound(metrics, bound, policy))
    return results


def _evaluate_one_bound(
    metrics: dict[str, float],
    bound: MetricBound,
    policy: QAPolicy,
) -> QACheckResult:
    name = f"metric_bound:{bound.metric_name}"
    if bound.metric_name not in metrics:
        if policy.require_all_metrics_present:
            return QACheckResult(
                name=name,
                status="FAIL",
                message=(
                    f"Required metric {bound.metric_name!r} is missing "
                    "from TrainingResult.metrics."
                ),
                metric_name=bound.metric_name,
            )
        return QACheckResult(
            name=name,
            status="SKIPPED",
            message=(
                f"Metric {bound.metric_name!r} is absent and "
                "require_all_metrics_present=false."
            ),
            metric_name=bound.metric_name,
        )

    observed = float(metrics[bound.metric_name])
    if bound.minimum is not None and observed < bound.minimum:
        return QACheckResult(
            name=name,
            status="FAIL",
            message=(
                f"Metric {bound.metric_name!r}={observed} is below "
                f"minimum {bound.minimum}."
            ),
            metric_name=bound.metric_name,
            observed_value=observed,
        )
    if bound.maximum is not None and observed > bound.maximum:
        return QACheckResult(
            name=name,
            status="FAIL",
            message=(
                f"Metric {bound.metric_name!r}={observed} is above "
                f"maximum {bound.maximum}."
            ),
            metric_name=bound.metric_name,
            observed_value=observed,
        )
    return QACheckResult(
        name=name,
        status="PASS",
        message=f"Metric {bound.metric_name!r}={observed} satisfies bounds.",
        metric_name=bound.metric_name,
        observed_value=observed,
    )


def aggregate_decision(
    checks: list[QACheckResult],
) -> tuple[QADecision, list[str]]:
    """Derive PASS/FAIL/ERROR from check statuses (excluding SKIPPED).

    SKIPPED checks never force FAIL. ERROR checks dominate FAIL.
    """
    reasons: list[str] = []
    has_error = False
    has_fail = False
    for check in checks:
        if check.status == "SKIPPED":
            continue
        if check.status == "ERROR":
            has_error = True
            reasons.append(f"{check.name}: {check.message}")
        elif check.status == "FAIL":
            has_fail = True
            reasons.append(f"{check.name}: {check.message}")

    if has_error:
        return "ERROR", reasons
    if has_fail:
        return "FAIL", reasons
    return "PASS", reasons
