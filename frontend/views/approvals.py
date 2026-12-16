"""Approvals page — PENDING queue and decide via FastAPI only."""

from __future__ import annotations

import streamlit as st

from components.header import control_header_meta, page_header
from components.states import empty_state, error_state
from config import get_settings
from services.api_client import ApiClient, ApiError
from services.approvals import (
    create_approval,
    decide_approval,
    get_approval,
    list_approvals,
)


def render() -> None:
    settings = get_settings()
    page_header(
        "Approvals",
        "Human approval queue — PENDING requests and explicit decide actions.",
        right_html=control_header_meta(
            preview=settings.preview_mode,
            api_base_url=settings.api_base_url,
        ),
    )
    st.caption(
        "An eligible pipeline (QA PASS and release_eligible) creates a PENDING "
        "request automatically. Create PENDING from pipeline_run_id remains "
        "available if that step did not persist. Decide uses "
        "FRONTEND_APPROVAL_API_KEY → X-Approval-Api-Key; approver is audit-only."
    )

    if settings.preview_mode:
        empty_state(
            title="Preview mode",
            message="Approval actions require a live FastAPI backend.",
        )
        return

    if not settings.approval_api_key:
        st.warning(
            "FRONTEND_APPROVAL_API_KEY is unset. Listing and create still work; "
            "Approve/Reject will fail until the key matches server "
            "APPROVAL_DECIDE_API_KEY."
        )

    client = ApiClient(settings)
    status_filter = st.selectbox(
        "Status",
        options=["PENDING", "APPROVED", "REJECTED"],
        index=0,
        key="approvals_status_filter",
    )

    col_a, col_b = st.columns([1, 1])
    with col_a:
        if st.button("Refresh", type="secondary", key="approvals_refresh"):
            st.rerun()
    with col_b:
        with st.expander("Create PENDING from pipeline_run_id"):
            new_id = st.text_input(
                "pipeline_run_id",
                key="approvals_create_id",
            )
            if st.button("Create approval request", key="approvals_create_btn"):
                cleaned = new_id.strip()
                if not cleaned:
                    st.error("pipeline_run_id is required.")
                else:
                    try:
                        created = create_approval(client, cleaned)
                        st.success(
                            f"Created {created.status} for {created.pipeline_run_id}"
                        )
                        st.session_state.approvals_status_filter = "PENDING"
                        st.session_state.approvals_selected_id = (
                            created.pipeline_run_id
                        )
                        st.rerun()
                    except ApiError as exc:
                        error_state(title="Create failed", message=str(exc))

    try:
        listing = list_approvals(client, status=status_filter)  # type: ignore[arg-type]
    except ApiError as exc:
        error_state(
            title="Approvals API unavailable",
            message=(
                f"{exc} — ensure approvals_router is registered and "
                "sql/003 is applied."
            ),
        )
        return

    if not listing.items:
        empty_state(
            title=f"No {status_filter} approvals",
            message=(
                "Create a request after an eligible Quality Gate decision "
                "(release_eligible=true)."
            ),
        )
        return

    rows = [
        {
            "pipeline_run_id": item.pipeline_run_id,
            "status": item.status,
            "run_id": item.run_id[:12] + "…" if len(item.run_id) > 12 else item.run_id,
            "model_uri": item.model_uri,
            "processed_dataset_id": item.processed_dataset_id,
            "created_at": item.created_at,
        }
        for item in listing.items
    ]
    st.dataframe(rows, use_container_width=True, hide_index=True)

    options = [item.pipeline_run_id for item in listing.items]
    current = st.session_state.get("approvals_selected_id")
    if current not in options:
        st.session_state.approvals_selected_id = options[0]
    selected = st.selectbox(
        "Select pipeline_run_id",
        options=options,
        key="approvals_selected_id",
    )
    try:
        detail = get_approval(client, selected)
    except ApiError as exc:
        error_state(title="Load failed", message=str(exc))
        return

    st.markdown(
        f"**Status:** `{detail.status}` · **release_ready:** "
        f"`{detail.release_ready}`"
    )
    st.code(
        f"run_id={detail.run_id}\n"
        f"model_uri={detail.model_uri}\n"
        f"processed_dataset_id={detail.processed_dataset_id}\n"
        f"quality_gate_decision_id={detail.quality_gate_decision_id}",
        language="text",
    )

    if detail.status != "PENDING":
        if detail.decision is not None:
            st.info(
                f"Decided by {detail.decision.approver} "
                f"(approved={detail.decision.approved})"
                + (
                    f" · {detail.decision.comment}"
                    if detail.decision.comment
                    else ""
                )
            )
        return

    st.subheader("Decide")
    st.caption(
        "Approver is an audit label only. Authentication uses "
        "FRONTEND_APPROVAL_API_KEY → X-Approval-Api-Key."
    )
    approver = st.text_input("Approver (audit)", key="approvals_approver")
    comment = st.text_area("Comment", key="approvals_comment")
    c1, c2 = st.columns(2)
    with c1:
        if st.button("Approve", type="primary", key="approvals_approve"):
            _decide(
                client,
                selected,
                approved=True,
                approver=approver,
                comment=comment or None,
            )
    with c2:
        if st.button("Reject", type="secondary", key="approvals_reject"):
            _decide(
                client,
                selected,
                approved=False,
                approver=approver,
                comment=comment or None,
            )


def _decide(
    client: ApiClient,
    pipeline_run_id: str,
    *,
    approved: bool,
    approver: str,
    comment: str | None,
) -> None:
    if not approver.strip():
        st.error("Approver is required for audit attribution.")
        return
    try:
        result = decide_approval(
            client,
            pipeline_run_id,
            approved=approved,
            approver=approver.strip(),
            comment=comment,
        )
        st.success(f"Recorded {result.status} for {pipeline_run_id}")
        st.rerun()
    except ApiError as exc:
        error_state(title="Decide failed", message=str(exc))
