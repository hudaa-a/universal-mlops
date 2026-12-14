"""Pre-deploy validation: contracts, persisted gate/approval, MLflow metadata."""

from __future__ import annotations

from typing import Any, Mapping

from pydantic import ValidationError

from contracts.gate import HumanApproval, QualityGateDecision, ReleaseRequest
from db.config import PostgresSettings
from db.connection import DatabaseConnectionError, connect
from human_approval.errors import HumanApprovalPersistenceError
from human_approval.repository import get_request_by_pipeline_run_id
from model_artifacts.errors import (
    ModelArtifactError,
    ModelVersionNotFoundError,
    RegisteredModelNotFoundError,
)
from model_artifacts.registry import get_model_version
from quality_gate.errors import QualityGatePersistenceError
from quality_gate.repository import get_by_pipeline_run_id as get_gate_row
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


def assert_gate_and_approval(
    request: ReleaseRequest,
    *,
    postgres_settings: PostgresSettings | None = None,
    require_persisted: bool = True,
) -> None:
    """Refuse deploy unless gate + approval are authorized.

    When ``require_persisted`` is true (default), client-supplied
    ``quality_gate`` / ``human_approval`` payloads are **not** sufficient:
    the persisted Quality Gate decision and APPROVED human approval for
    ``pipeline_run_id`` must match. PENDING, REJECTED, or missing rows block
    release.
    """
    _assert_request_payload_consistency(request)
    if require_persisted:
        _assert_persisted_authorization(
            request, postgres_settings=postgres_settings
        )


def _assert_request_payload_consistency(request: ReleaseRequest) -> None:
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


def _assert_persisted_authorization(
    request: ReleaseRequest,
    *,
    postgres_settings: PostgresSettings | None,
) -> None:
    pipeline_run_id = request.pipeline_run_id
    try:
        with connect(postgres_settings) as conn:
            gate_row = get_gate_row(conn, pipeline_run_id)
            approval_row = get_request_by_pipeline_run_id(conn, pipeline_run_id)
    except DatabaseConnectionError as exc:
        raise ReleaseValidationError(
            f"Cannot verify persisted authorization: {exc}"
        ) from exc
    except (QualityGatePersistenceError, HumanApprovalPersistenceError) as exc:
        raise ReleaseValidationError(
            f"Cannot verify persisted authorization: {exc}"
        ) from exc

    if gate_row is None:
        raise ReleaseGateError(
            "No persisted Quality Gate decision for "
            f"pipeline_run_id={pipeline_run_id!r}; deployment refused."
        )
    stored_gate = gate_row.decision
    if not stored_gate.release_eligible:
        raise ReleaseGateError(
            "Persisted Quality Gate is not release_eligible; deployment refused."
        )
    if stored_gate.qa_decision != "PASS":
        raise ReleaseGateError(
            "Persisted Quality Gate qa_decision="
            f"{stored_gate.qa_decision!r} blocks release."
        )
    if (
        stored_gate.run_id != request.run_id
        or stored_gate.model_uri != request.model_uri
        or stored_gate.processed_dataset_id != request.processed_dataset_id
    ):
        raise ReleaseValidationError(
            "Release candidate does not match the persisted Quality Gate."
        )
    if (
        request.quality_gate.release_eligible != stored_gate.release_eligible
        or request.quality_gate.qa_decision != stored_gate.qa_decision
        or request.quality_gate.run_id != stored_gate.run_id
        or request.quality_gate.model_uri != stored_gate.model_uri
        or request.quality_gate.processed_dataset_id
        != stored_gate.processed_dataset_id
    ):
        raise ReleaseGateError(
            "Client QualityGateDecision does not match the persisted decision."
        )

    if approval_row is None:
        raise ReleaseApprovalError(
            "No persisted human approval request for "
            f"pipeline_run_id={pipeline_run_id!r}; deployment refused."
        )
    if approval_row.status == "PENDING":
        raise ReleaseApprovalError(
            "Human approval is still PENDING; deployment refused."
        )
    if approval_row.status == "REJECTED":
        raise ReleaseApprovalError(
            "Human approval was REJECTED; deployment refused."
        )
    if approval_row.status != "APPROVED":
        raise ReleaseApprovalError(
            f"Human approval status={approval_row.status!r} blocks release."
        )
    if approval_row.decision is None or not approval_row.decision.approved:
        raise ReleaseApprovalError(
            "Persisted human approval is not approved; deployment refused."
        )
    if approval_row.decision.approved_at is None:
        raise ReleaseApprovalError(
            "Persisted human approval is missing approved_at; deployment refused."
        )
    if (
        approval_row.run_id != request.run_id
        or approval_row.model_uri != request.model_uri
        or approval_row.processed_dataset_id != request.processed_dataset_id
    ):
        raise ReleaseValidationError(
            "Release candidate does not match the persisted approval request."
        )
    # Client payload must not invent a stronger approval than persistence.
    if not request.human_approval.approved:
        raise ReleaseApprovalError(
            "Client human_approval.approved is false; deployment refused."
        )
    if request.human_approval.approver != approval_row.decision.approver:
        raise ReleaseApprovalError(
            "Client human_approval.approver does not match the persisted decision."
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
