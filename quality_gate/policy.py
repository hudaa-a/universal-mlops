"""Local Quality Gate policy (not a shared contract).

``contracts.gate`` exposes only ``policy_id`` on ``QualityGateDecision``.
There is no ``QualityGatePolicy`` contract yet — this module is the
service-local configuration surface until one is added.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class QualityGatePolicy:
    """v1 gate policy: QA PASS is required for release eligibility.

    Additional rule fields would belong in a shared contract before they
    become part of the cross-agent handoff surface.
    """

    policy_id: str = "default-v1"
    # Explicit switch so callers must opt into granting eligibility on PASS.
    # Never auto-approves humans; only controls QualityGateDecision.release_eligible.
    grant_on_qa_pass: bool = True

    def __post_init__(self) -> None:
        cleaned = self.policy_id.strip()
        if not cleaned:
            raise ValueError("policy_id must be non-empty.")
        object.__setattr__(self, "policy_id", cleaned)
