"""Human Approval via FastAPI ``/api/v1/approvals`` only."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from config import FrontendSettings, get_settings
from services.api_client import ApiClient, ApiError

ApprovalStatus = Literal["PENDING", "APPROVED", "REJECTED"]
_APPROVALS_PATH = "/api/v1/approvals"
_APPROVAL_API_KEY_HEADER = "X-Approval-Api-Key"


@dataclass(frozen=True)
class ApprovalDecision:
    pipeline_run_id: str
    approved: bool
    approver: str
    comment: str | None
    approved_at: str | None


@dataclass(frozen=True)
class ApprovalRequestView:
    id: str
    pipeline_run_id: str
    quality_gate_decision_id: str
    status: str
    run_id: str
    model_uri: str
    processed_dataset_id: str
    created_at: str | None
    updated_at: str | None
    decision: ApprovalDecision | None = None
    release_ready: bool | None = None


@dataclass
class ApprovalListResult:
    items: list[ApprovalRequestView]
    limit: int
    offset: int
    status: str | None


def _decision_from_payload(raw: Any) -> ApprovalDecision | None:
    if not isinstance(raw, dict):
        return None
    return ApprovalDecision(
        pipeline_run_id=str(raw.get("pipeline_run_id") or ""),
        approved=bool(raw.get("approved")),
        approver=str(raw.get("approver") or ""),
        comment=raw.get("comment"),
        approved_at=raw.get("approved_at"),
    )


def approval_from_payload(payload: Any) -> ApprovalRequestView:
    if not isinstance(payload, dict):
        raise ApiError("Invalid approval payload from API.")
    return ApprovalRequestView(
        id=str(payload.get("id") or ""),
        pipeline_run_id=str(payload.get("pipeline_run_id") or ""),
        quality_gate_decision_id=str(
            payload.get("quality_gate_decision_id") or ""
        ),
        status=str(payload.get("status") or ""),
        run_id=str(payload.get("run_id") or ""),
        model_uri=str(payload.get("model_uri") or ""),
        processed_dataset_id=str(payload.get("processed_dataset_id") or ""),
        created_at=payload.get("created_at"),
        updated_at=payload.get("updated_at"),
        decision=_decision_from_payload(payload.get("decision")),
        release_ready=payload.get("release_ready"),
    )


def list_approvals(
    client: ApiClient,
    *,
    status: ApprovalStatus | None = "PENDING",
    limit: int = 50,
    offset: int = 0,
) -> ApprovalListResult:
    params: dict[str, Any] = {"limit": limit, "offset": offset}
    if status is not None:
        params["status"] = status
    payload = client.get(_APPROVALS_PATH, params=params)
    if not isinstance(payload, dict):
        raise ApiError("Invalid approval list payload from API.")
    items_raw = payload.get("items") or []
    if not isinstance(items_raw, list):
        raise ApiError("Invalid approval list items from API.")
    return ApprovalListResult(
        items=[approval_from_payload(item) for item in items_raw],
        limit=int(payload.get("limit") or limit),
        offset=int(payload.get("offset") or offset),
        status=payload.get("status"),
    )


def get_approval(client: ApiClient, pipeline_run_id: str) -> ApprovalRequestView:
    payload = client.get(f"{_APPROVALS_PATH}/{pipeline_run_id}")
    return approval_from_payload(payload)


def create_approval(
    client: ApiClient, pipeline_run_id: str
) -> ApprovalRequestView:
    payload = client.post(
        _APPROVALS_PATH,
        json={"pipeline_run_id": pipeline_run_id},
    )
    return approval_from_payload(payload)


def decide_approval(
    client: ApiClient,
    pipeline_run_id: str,
    *,
    approved: bool,
    approver: str,
    comment: str | None = None,
    api_key: str | None = None,
    settings: FrontendSettings | None = None,
) -> ApprovalRequestView:
    """POST decide. Requires server ``APPROVAL_DECIDE_API_KEY`` via header.

    ``approver`` is audit attribution only — not authentication.
    """
    settings = settings or get_settings()
    key = (api_key if api_key is not None else settings.approval_api_key) or ""
    key = key.strip()
    if not key:
        raise ApiError(
            "FRONTEND_APPROVAL_API_KEY is not set; cannot call decide."
        )

    payload = client.post(
        f"{_APPROVALS_PATH}/{pipeline_run_id}/decide",
        json={
            "approved": approved,
            "approver": approver,
            "comment": comment,
        },
        headers={_APPROVAL_API_KEY_HEADER: key},
    )
    return approval_from_payload(payload)
