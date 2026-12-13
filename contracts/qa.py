"""QA Agent policy and report contracts."""

from __future__ import annotations

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from contracts.common import AgentError
from contracts.enums import QACheckStatus, QADecision, TaskType
from contracts.training import TrainingResult
from contracts.validators import (
    parse_checksum_sha256,
    parse_dataset_uuid,
    parse_runs_model_uri,
    require_finite_metrics,
    require_finite_number,
)

# v1 does not implement these checks. Enabling them is rejected at the
# contract boundary so they cannot be silently treated as successful.
_V1_UNSUPPORTED_POLICY_FLAGS = (
    ("compare_to_champion", "champion_comparison"),
    ("evaluate_robustness", "robustness"),
    ("evaluate_fairness", "fairness"),
)
class MetricBound(BaseModel):
    """Threshold on a single Training metric key."""

    model_config = ConfigDict(extra="forbid")

    metric_name: str = Field(..., min_length=1)
    minimum: float | None = None
    maximum: float | None = None

    @field_validator("metric_name")
    @classmethod
    def _name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("metric_name must be non-empty.")
        return cleaned

    @field_validator("minimum", "maximum")
    @classmethod
    def _finite_bounds(cls, value: float | None) -> float | None:
        if value is None:
            return None
        return require_finite_number(value, field_name="metric bound")

    @model_validator(mode="after")
    def _bounds(self) -> MetricBound:
        if self.minimum is None and self.maximum is None:
            raise ValueError("MetricBound requires minimum and/or maximum.")
        if (
            self.minimum is not None
            and self.maximum is not None
            and self.minimum > self.maximum
        ):
            raise ValueError("minimum cannot exceed maximum.")
        return self


class QAPolicy(BaseModel):
    """QA evaluation policy for v1 (Training metrics primary).

    Robustness, fairness and champion comparison remain SKIPPED in v1.
    Enabling them is rejected until an implementation exists.
    """

    model_config = ConfigDict(extra="forbid")

    metric_bounds: list[MetricBound] = Field(default_factory=list)
    require_all_metrics_present: bool = True
    compare_to_champion: bool = Field(
        default=False,
        description="v1 unsupported; must stay false (explicitly SKIPPED).",
    )
    champion_alias: str = "champion"
    evaluate_robustness: bool = Field(
        default=False,
        description="v1 unsupported; must stay false (explicitly SKIPPED).",
    )
    evaluate_fairness: bool = Field(
        default=False,
        description="v1 unsupported; must stay false (explicitly SKIPPED).",
    )

    @model_validator(mode="after")
    def _reject_unsupported_v1_flags(self) -> QAPolicy:
        enabled = [
            flag
            for flag, _check in _V1_UNSUPPORTED_POLICY_FLAGS
            if getattr(self, flag)
        ]
        if enabled:
            raise ValueError(
                "QA v1 does not implement "
                + ", ".join(enabled)
                + "; leave them false so checks stay explicitly SKIPPED."
            )
        return self


class QACheckResult(BaseModel):
    """One named check inside a QA report."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1)
    status: QACheckStatus
    message: str = Field(..., min_length=1)
    metric_name: str | None = None
    observed_value: float | None = None

    @field_validator("name", "message")
    @classmethod
    def _strip(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("must be non-empty.")
        return cleaned

    @field_validator("observed_value")
    @classmethod
    def _finite_observed(cls, value: float | None) -> float | None:
        if value is None:
            return None
        return require_finite_number(value, field_name="observed_value")


class QAEvaluationRequest(BaseModel):
    """Input contract for the QA Agent.

    Consumes a TrainingResult. QA must not promote models or touch
    Kubernetes; those belong to Quality Gate / Human Approval / Release.
    """

    model_config = ConfigDict(extra="forbid")

    pipeline_run_id: str = Field(..., min_length=1)
    request_id: str = Field(..., min_length=1)
    training: TrainingResult
    policy: QAPolicy = Field(default_factory=QAPolicy)

    @field_validator("pipeline_run_id", "request_id")
    @classmethod
    def _ids(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("must be non-empty.")
        return cleaned

    @model_validator(mode="after")
    def _training_ready(self) -> QAEvaluationRequest:
        if self.training.status != "SUCCEEDED":
            raise ValueError(
                "QAEvaluationRequest requires training.status=SUCCEEDED."
            )
        if self.pipeline_run_id != self.training.pipeline_run_id:
            raise ValueError(
                "pipeline_run_id must match training.pipeline_run_id."
            )
        return self


class QAReport(BaseModel):
    """QA Agent output. Decisions: PASS | FAIL | ERROR."""

    model_config = ConfigDict(extra="forbid")

    decision: QADecision
    pipeline_run_id: str = Field(..., min_length=1)
    request_id: str = Field(..., min_length=1)
    run_id: str
    model_uri: str
    task_type: TaskType
    processed_dataset_id: str
    dataset_checksum_sha256: str
    checks: list[QACheckResult] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)
    metrics_evaluated: dict[str, float] = Field(default_factory=dict)
    error: AgentError | None = None

    @field_validator("pipeline_run_id", "request_id", "run_id")
    @classmethod
    def _ids(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("must be non-empty.")
        return cleaned

    @field_validator("processed_dataset_id")
    @classmethod
    def _dataset_id(cls, value: str) -> str:
        return parse_dataset_uuid(value)

    @field_validator("dataset_checksum_sha256")
    @classmethod
    def _checksum(cls, value: str) -> str:
        return parse_checksum_sha256(value)

    @field_validator("model_uri")
    @classmethod
    def _model_uri(cls, value: str) -> str:
        return parse_runs_model_uri(value)

    @field_validator("metrics_evaluated")
    @classmethod
    def _finite_metrics(cls, value: dict[str, float]) -> dict[str, float]:
        return require_finite_metrics(value)

    @model_validator(mode="after")
    def _decision_invariants(self) -> QAReport:
        expected_prefix = f"runs:/{self.run_id}/"
        if not self.model_uri.startswith(expected_prefix):
            raise ValueError("model_uri run_id segment must match run_id.")

        check_names = {check.name for check in self.checks}
        for required in ("robustness", "fairness", "champion_comparison"):
            if required not in check_names:
                raise ValueError(
                    f"QAReport must include an explicit {required!r} check "
                    "(SKIPPED in v1)."
                )
            check = next(c for c in self.checks if c.name == required)
            if check.status != "SKIPPED":
                raise ValueError(
                    f"v1 {required} check must have status=SKIPPED."
                )

        if self.decision == "PASS":
            if self.error is not None:
                raise ValueError("PASS QAReport must not set error.")
            bad_checks = [
                check
                for check in self.checks
                if check.status in {"FAIL", "ERROR"}
            ]
            if bad_checks:
                raise ValueError(
                    "PASS QAReport cannot include FAIL or ERROR checks."
                )
            return self

        if self.decision == "FAIL":
            if not self.reasons:
                raise ValueError("FAIL QAReport requires non-empty reasons.")
            if self.error is not None:
                raise ValueError(
                    "FAIL is a policy decision; use ERROR with error payload "
                    "for agent failures."
                )
            return self

        # ERROR
        if self.error is None:
            raise ValueError("ERROR QAReport requires error.")
        if not self.reasons:
            raise ValueError("ERROR QAReport requires non-empty reasons.")
        return self
