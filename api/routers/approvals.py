"""HTTP adapter for Human Approval (no business logic duplication).

Houda owns ``api/main.py``. Register this router with::

    from api.routers.approvals import router as approvals_router
    app.include_router(approvals_router, prefix=API_V1_PREFIX)

OpenAPI tag: ``approvals``.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query, status

from api.dependencies import (
    provide_postgres_settings,
    require_approval_decide_api_key,
)
from api.schemas.approvals import (
    ApprovalListResponse,
    ApprovalRequestResponse,
    ApprovalStatusFilter,
    CreateApprovalRequestBody,
    DecideApprovalBody,
    HumanApprovalDecisionBody,
)
from db.config import PostgresSettings
from human_approval import (
    ApprovalRequest,
    create_approval_request,
    get_approval_request,
    is_release_ready,
    list_approval_requests,
    submit_approval_decision,
)
from quality_gate import get_quality_gate_decision

router = APIRouter(prefix="/approvals", tags=["approvals"])


def _serialize_request(
    request: ApprovalRequest,
    *,
    release_ready: bool | None = None,
) -> ApprovalRequestResponse:
    decision = None
    if request.decision is not None:
        decision = HumanApprovalDecisionBody(
            pipeline_run_id=request.decision.pipeline_run_id,
            approved=request.decision.approved,
            approver=request.decision.approver,
            comment=request.decision.comment,
            approved_at=request.decision.approved_at,
        )
    return ApprovalRequestResponse(
        id=request.id,
        pipeline_run_id=request.pipeline_run_id,
        quality_gate_decision_id=request.quality_gate_decision_id,
        status=request.status,
        run_id=request.run_id,
        model_uri=request.model_uri,
        processed_dataset_id=request.processed_dataset_id,
        created_at=request.created_at,
        updated_at=request.updated_at,
        decision=decision,
        release_ready=release_ready,
    )


@router.get(
    "",
    response_model=ApprovalListResponse,
    summary="List human approval requests",
)
def list_approvals(
    status_filter: ApprovalStatusFilter | None = Query(
        default="PENDING",
        alias="status",
        description="Filter by PENDING, APPROVED, or REJECTED.",
    ),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    postgres_settings: PostgresSettings = Depends(provide_postgres_settings),
) -> ApprovalListResponse:
    """List approvals (default: PENDING)."""
    items = list_approval_requests(
        status=status_filter,
        limit=limit,
        offset=offset,
        postgres_settings=postgres_settings,
    )
    return ApprovalListResponse(
        items=[_serialize_request(item) for item in items],
        limit=limit,
        offset=offset,
        status=status_filter,
    )


@router.get(
    "/{pipeline_run_id}",
    response_model=ApprovalRequestResponse,
    summary="Get approval request by pipeline_run_id",
)
def get_approval(
    pipeline_run_id: str,
    postgres_settings: PostgresSettings = Depends(provide_postgres_settings),
) -> ApprovalRequestResponse:
    request = get_approval_request(
        pipeline_run_id, postgres_settings=postgres_settings
    )
    ready = is_release_ready(
        pipeline_run_id, postgres_settings=postgres_settings
    )
    return _serialize_request(request, release_ready=ready)


@router.post(
    "",
    response_model=ApprovalRequestResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create PENDING approval from persisted Quality Gate",
)
def create_approval(
    body: CreateApprovalRequestBody,
    postgres_settings: PostgresSettings = Depends(provide_postgres_settings),
) -> ApprovalRequestResponse:
    """Load persisted gate by ``pipeline_run_id``, then create PENDING request."""
    gate = get_quality_gate_decision(
        body.pipeline_run_id, postgres_settings=postgres_settings
    )
    created = create_approval_request(
        gate, postgres_settings=postgres_settings
    )
    return _serialize_request(created, release_ready=False)


@router.post(
    "/{pipeline_run_id}/decide",
    response_model=ApprovalRequestResponse,
    summary="Approve or reject a PENDING request",
    dependencies=[Depends(require_approval_decide_api_key)],
)
def decide_approval(
    pipeline_run_id: str,
    body: DecideApprovalBody,
    postgres_settings: PostgresSettings = Depends(provide_postgres_settings),
) -> ApprovalRequestResponse:
    """Record an explicit decision.

    Requires header ``X-Approval-Api-Key`` matching ``APPROVAL_DECIDE_API_KEY``.
    Body ``approver`` is audit attribution only — not authentication.
    """
    submit_approval_decision(
        pipeline_run_id,
        approved=body.approved,
        approver=body.approver,
        comment=body.comment,
        postgres_settings=postgres_settings,
    )
    updated = get_approval_request(
        pipeline_run_id, postgres_settings=postgres_settings
    )
    ready = is_release_ready(
        pipeline_run_id, postgres_settings=postgres_settings
    )
    return _serialize_request(updated, release_ready=ready)
