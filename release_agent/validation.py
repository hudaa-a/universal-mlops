"""Pre-deploy validation: contracts, gate, approval, MLflow metadata."""

from __future__ import annotations

from typing import Any, Mapping

from pydantic import ValidationError

from contracts.gate import HumanApproval, QualityGateDecision, ReleaseRequest
from model_artifacts.errors import (
    ModelArtifactError,
    ModelVersionNotFoundError,
    RegisteredModelNotFoundError,
)
from model_artifacts.registry import get_model_version
from release_agent.errors import (
    ReleaseApprovalError,
    ReleaseGateError,
    ReleaseMetadataError,
    ReleaseValidationError,
)
from tracking import get_run
from tracking.config import MlflowSettings
from tracking.errors import (
    RunNotFoundError,
    TrackingError,
    TrackingUnavailableError,
)


def coerce_release_request(
    request: ReleaseRequest | Mapping[str, Any],
) -> ReleaseRequest:
    """Validate mapping/model into ``ReleaseRequest`` (enforces approval/gate)."""
    if isinstance(request, ReleaseRequest):
        return request
    try:
        return ReleaseRequest.model_validate(request)
    except ValidationError as exc:
        message = "; ".join(
            f"{'.'.join(str(p) for p in err.get('loc', ()))}: {err.get('msg')}"
            for err in exc.errors()
        )
        lowered = message.lower()
        if "human approval" in lowered or "approved" in lowered:
            raise ReleaseApprovalError(message) from exc
        if "release_eligible" in lowered or "quality_gate" in lowered:
            raise ReleaseGateError(message) from exc
        raise ReleaseValidationError(message) from exc


def assert_gate_and_approval(request: ReleaseRequest) -> None:
    """Re-check gate eligibility and explicit approval (defense in depth)."""
    gate: QualityGateDecision = request.quality_gate
    approval: HumanApproval = request.human_approval

    if not gate.release_eligible:
        raise ReleaseGateError(
            "Quality Gate is not release_eligible; deployment refused."
        )
    if gate.qa_decision != "PASS":
        raise ReleaseGateError(
            f"Quality Gate qa_decision={gate.qa_decision!r} blocks release."
        )
    if not approval.approved:
        raise ReleaseApprovalError(
            "Human approval is not approved; deployment refused."
        )
    if approval.approved_at is None:
        raise ReleaseApprovalError(
            "Human approval is missing approved_at; deployment refused."
        )
    if approval.pipeline_run_id != request.pipeline_run_id:
        raise ReleaseApprovalError(
            "Human approval pipeline_run_id does not match the release."
        )
    if gate.pipeline_run_id != request.pipeline_run_id:
        raise ReleaseGateError(
            "Quality Gate pipeline_run_id does not match the release."
        )
    if (
        request.run_id != gate.run_id
        or request.model_uri != gate.model_uri
        or request.processed_dataset_id != gate.processed_dataset_id
    ):
        raise ReleaseValidationError(
            "Release candidate does not match Quality Gate decision."
        )


def verify_candidate_metadata(
    request: ReleaseRequest,
    *,
    mlflow_settings: MlflowSettings | None = None,
    verify_registry: bool = True,
) -> dict[str, str]:
    """Confirm MLflow run exists and optional registry version is consistent."""
    try:
        run = get_run(request.run_id, settings=mlflow_settings)
    except RunNotFoundError as exc:
        raise ReleaseMetadataError(str(exc)) from exc
    except (TrackingUnavailableError, TrackingError) as exc:
        raise ReleaseMetadataError(str(exc)) from exc

    if run.info.run_id != request.run_id:
        raise ReleaseMetadataError("MLflow run_id mismatch.")

    status = (run.info.status or "").upper()
    if status not in {"FINISHED", "RUNNING"}:
        # Prefer FINISHED; RUNNING is unusual for release but not auto-fail
        # if artifacts already logged — still require FINISHED for v1.
        if status != "FINISHED":
            raise ReleaseMetadataError(
                f"MLflow run status must be FINISHED for release (got {status})."
            )

    meta = {
        "mlflow_run_status": status or "UNKNOWN",
        "experiment_id": str(run.info.experiment_id),
    }

    if verify_registry and request.registered_model_name and request.model_version:
        try:
            version = get_model_version(
                request.registered_model_name,
                request.model_version,
                settings=mlflow_settings,
            )
        except (
            RegisteredModelNotFoundError,
            ModelVersionNotFoundError,
            ModelArtifactError,
        ) as exc:
            raise ReleaseMetadataError(str(exc)) from exc

        if version.run_id and version.run_id != request.run_id:
            raise ReleaseMetadataError(
                "Registry model version run_id does not match release run_id."
            )
        source = getattr(version, "source", None) or ""
        if source and request.model_uri not in source and source != request.model_uri:
            # Allow exact match or source containing the runs:/ uri.
            if source != request.model_uri:
                raise ReleaseMetadataError(
                    "Registry model version source does not match model_uri."
                )
        meta["registered_model_name"] = request.registered_model_name
        meta["model_version"] = str(version.version)

    elif verify_registry and (
        bool(request.registered_model_name) ^ bool(request.model_version)
    ):
        raise ReleaseValidationError(
            "registered_model_name and model_version must be provided together."
        )

    return meta
