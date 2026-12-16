"""Status and decision enums shared across agent contracts."""

from __future__ import annotations

from typing import Literal

AgentStatus = Literal["SUCCEEDED", "FAILED", "ERROR"]
QADecision = Literal["PASS", "FAIL", "ERROR"]
QACheckStatus = Literal["PASS", "FAIL", "ERROR", "SKIPPED"]
TaskType = Literal["classification", "regression"]
# ``impute_median`` is additive: numeric columns use the median, other
# columns use the mode (or an explicit missing token when no mode exists).
# Existing strategies keep their previous behavior.
NullStrategy = Literal[
    "drop_rows",
    "impute_mean",
    "impute_mode",
    "impute_median",
    "keep",
]
InvalidValueStrategy = Literal["coerce", "null", "reject"]
# Optional Model Registry attempt outcome (orthogonal to Training status).
RegistryOutcome = Literal["SKIPPED", "REGISTERED", "FAILED"]
