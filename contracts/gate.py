"""Quality Gate, human approval and release request contracts."""

from __future__ import annotations

from datetime import datetime

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from contracts.enums import QADecision
from contracts.qa import QAReport
from contracts.validators import parse_dataset_uuid, parse_runs_model_uri


class QualityGateDecision(BaseModel):
    """Release-eligibility decision owned by the Quality Gate.

    QA evaluates the model; the Quality Gate alone decides whether the
    candidate is eligible for human approval / release. Eligibility is
    never inferred solely from QA PASS — it must be set explicitly and
    defaults to false.
    """

    model_config = ConfigDict(extra="forbid")

    pipeline_run_id: str = Field(..., min_length=1)
    qa_decision: QADecision
    release_eligible: bool = False
    policy_id: str = Field(..., min_length=1)
    run_id: str = Field(..., min_length=1)
    model_uri: str = Field(..., min_length=1)
    processed_dataset_id: str
    reasons: list[str] = Field(default_factory=list)
    decided_at: datetime | None = None

    @field_validator("pipeline_run_id", "policy_id", "run_id")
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

    @field_validator("model_uri")
    @classmethod
    def _model_uri(cls, value: str) -> str:
        return parse_runs_model_uri(value)

    @model_validator(mode="after")
    def _eligibility_rules(self) -> QualityGateDecision:
        expected_prefix = f"runs:/{self.run_id}/"
        if not self.model_uri.startswith(expected_prefix):
            raise ValueError("model_uri run_id segment must match run_id.")

        if self.qa_decision != "PASS" and self.release_eligible:
            raise ValueError(
                "Quality Gate cannot set release_eligible=true when "
                f"qa_decision={self.qa_decision}."
            )
        if self.qa_decision == "PASS" and not self.release_eligible and not self.reasons:
            raise ValueError(
                "Denying a PASS QA result requires non-empty reasons."
            )
        if self.qa_decision != "PASS" and not self.reasons:
            raise ValueError(
                "Non-PASS Quality Gate decisions require non-empty reasons."
            )
        return self

    @classmethod
    def from_qa_report(
        cls,
        report: QAReport,
        *,
        policy_id: str,
        release_eligible: bool = False,
        reasons: list[str] | None = None,
        decided_at: datetime | None = None,
    ) -> QualityGateDecision:
        """Build a gate decision bound to the QA candidate.

        ``release_eligible`` defaults to ``False`` and must be set
        explicitly by the Quality Gate — never auto-derived from QA PASS.
        """
        if reasons is None:
            if report.decision == "PASS" and release_eligible:
                reasons = []
            else:
                reasons = list(report.reasons) or [
                    f"QA decision is {report.decision}."
                ]
        return cls(
            pipeline_run_id=report.pipeline_run_id,
            qa_decision=report.decision,
            release_eligible=release_eligible,
            policy_id=policy_id,
            run_id=report.run_id,
            model_uri=report.model_uri,
            processed_dataset_id=report.processed_dataset_id,
            reasons=reasons,
            decided_at=decided_at,
        )


class HumanApproval(BaseModel):
    """Explicit human approval required before Release."""

    model_config = ConfigDict(extra="forbid")

    pipeline_run_id: str = Field(..., min_length=1)
    approved: bool
    approver: str = Field(..., min_length=1)
    comment: str | None = None
    approved_at: datetime | None = None

    @field_validator("pipeline_run_id", "approver")
    @classmethod
    def _ids(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("must be non-empty.")
        return cleaned

    @model_validator(mode="after")
    def _approval_timestamp(self) -> HumanApproval:
        if self.approved and self.approved_at is None:
            raise ValueError("approved=true requires approved_at.")
        return self


class ReleaseRequest(BaseModel):
    """Input for the Release Agent (Kubernetes deploy).

    Requires Quality Gate eligibility **and** human approval. The Release
    candidate (``run_id``, ``model_uri``, ``processed_dataset_id``) must
    match the Quality Gate decision exactly.
    """

    model_config = ConfigDict(extra="forbid")

    pipeline_run_id: str = Field(..., min_length=1)
    request_id: str = Field(..., min_length=1)
    quality_gate: QualityGateDecision
    human_approval: HumanApproval
    run_id: str = Field(..., min_length=1)
    model_uri: str = Field(..., min_length=1)
    processed_dataset_id: str
    registered_model_name: str | None = None
    model_version: str | None = None
    deployment_target: str = Field(
        default="kubernetes",
        min_length=1,
        description="Logical target; Release Agent owns cluster details.",
    )

    @field_validator("pipeline_run_id", "request_id", "run_id", "deployment_target")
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

    @field_validator("model_uri")
    @classmethod
    def _model_uri(cls, value: str) -> str:
        return parse_runs_model_uri(value)

    @model_validator(mode="after")
    def _release_preconditions(self) -> ReleaseRequest:
        expected_prefix = f"runs:/{self.run_id}/"
        if not self.model_uri.startswith(expected_prefix):
            raise ValueError("model_uri run_id segment must match run_id.")

        if self.pipeline_run_id != self.quality_gate.pipeline_run_id:
            raise ValueError(
                "pipeline_run_id must match quality_gate.pipeline_run_id."
            )
        if self.pipeline_run_id != self.human_approval.pipeline_run_id:
            raise ValueError(
                "pipeline_run_id must match human_approval.pipeline_run_id."
            )
        if not self.quality_gate.release_eligible:
            raise ValueError(
                "ReleaseRequest requires quality_gate.release_eligible=true."
            )
        if not self.human_approval.approved:
            raise ValueError(
                "ReleaseRequest cannot proceed without approved human approval."
            )
        if self.human_approval.approved_at is None:
            raise ValueError(
                "ReleaseRequest requires human_approval.approved_at."
            )

        if self.run_id != self.quality_gate.run_id:
            raise ValueError("run_id must match quality_gate.run_id.")
        if self.model_uri != self.quality_gate.model_uri:
            raise ValueError("model_uri must match quality_gate.model_uri.")
        if self.processed_dataset_id != self.quality_gate.processed_dataset_id:
            raise ValueError(
                "processed_dataset_id must match "
                "quality_gate.processed_dataset_id."
            )
        return self
