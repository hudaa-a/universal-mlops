"""Pipelines page — monitor orchestration results via Houda's Pipeline API."""

from __future__ import annotations

import streamlit as st

from components.header import control_header_meta, page_header
from components.sections import section_header
from components.states import empty_state, error_state
from config import get_settings
from services.api_client import ApiClient, ApiError
from services.approvals import get_approval
from services.datasets import list_datasets
from services.pipelines import (
    TASK_TYPES,
    PipelineRunView,
    build_pipeline_run_payload,
    get_pipeline_run,
    list_pipeline_runs,
    start_pipeline_run,
)


def render() -> None:
    settings = get_settings()
    page_header(
        "Pipelines",
        "Multi-agent pipeline monitoring — status, node metadata, QA and gate.",
        right_html=control_header_meta(
            preview=settings.preview_mode,
            api_base_url=settings.api_base_url,
        ),
    )
    st.caption(
        "List returns summaries (status/times). Load a pipeline_run_id for QA, "
        "Quality Gate eligibility, and node_meta. Start runs via "
        "POST /api/v1/pipelines/runs (include quality_gate.release_eligible=true "
        "for an approvable gate)."
    )

    if settings.preview_mode:
        empty_state(
            title="Preview mode",
            message="Pipeline monitoring requires a live Pipeline API.",
        )
        return

    client = ApiClient(settings)
    _render_run_section(client)

    pipeline_id = st.text_input(
        "Lookup pipeline_run_id",
        key="pipelines_lookup_id",
    )
    c1, c2, c3 = st.columns(3)
    with c1:
        lookup = st.button("Load pipeline", type="primary", key="pipelines_load")
    with c2:
        refresh_list = st.button(
            "List recent runs", type="secondary", key="pipelines_list"
        )
        # Set by a successful "Run pipeline": refresh the list once.
        if st.session_state.pop("pipelines_auto_list", False):
            refresh_list = True
    with c3:
        if st.button("Clear", type="secondary", key="pipelines_clear"):
            st.session_state.pop("pipelines_listed_ids", None)
            st.session_state.pop("pipelines_detail_id", None)
            st.rerun()

    if lookup and pipeline_id.strip():
        st.session_state.pipelines_detail_id = pipeline_id.strip()

    if refresh_list:
        try:
            listing = list_pipeline_runs(client)
        except ApiError as exc:
            error_state(
                title="Pipeline list unavailable",
                message=str(exc),
            )
            return
        if not listing.items:
            empty_state(
                title="No pipeline runs",
                message="No runs returned by the Pipeline API.",
            )
            return
        st.session_state.pipelines_listed_ids = [
            item.pipeline_run_id for item in listing.items
        ]
        st.dataframe(
            [
                {
                    "pipeline_run_id": item.pipeline_run_id,
                    "status": item.status,
                    "stopped_at": item.stopped_at,
                    "started_at": item.started_at,
                    "finished_at": item.finished_at,
                }
                for item in listing.items
            ],
            use_container_width=True,
            hide_index=True,
        )
        st.caption("Select a run below to load QA / Quality Gate detail.")

    listed = st.session_state.get("pipelines_listed_ids") or []
    if listed and not (lookup and pipeline_id.strip()):
        pick = st.selectbox(
            "Open detail from last list",
            options=listed,
            key="pipelines_list_pick",
        )
        if st.button("Load selected", type="primary", key="pipelines_load_pick"):
            st.session_state.pipelines_detail_id = pick

    detail_id = st.session_state.get("pipelines_detail_id")
    if detail_id:
        try:
            run = get_pipeline_run(client, str(detail_id))
            _render_pipeline(run)
        except ApiError as exc:
            error_state(
                title="Pipeline API unavailable or not found",
                message=str(exc),
            )
        return

    if not refresh_list and not listed:
        empty_state(
            title="Select a pipeline",
            message=(
                "Enter a pipeline_run_id, or list recent runs from the Pipeline API."
            ),
        )


def _request_run() -> None:
    """Button callback: marks the submission before the script reruns."""
    st.session_state.pipelines_run_pending = True


def _render_run_section(client: ApiClient) -> None:
    """Start a pipeline through the existing POST /api/v1/pipelines/runs."""
    section_header("Run pipeline", "POST /api/v1/pipelines/runs")

    flash = st.session_state.pop("pipelines_run_flash", None)
    if isinstance(flash, tuple) and len(flash) == 2:
        kind, message = flash
        if kind == "success":
            st.success(message)
        elif kind == "warning":
            st.warning(message)
        else:
            st.error(message)

    pending = bool(st.session_state.get("pipelines_run_pending", False))

    try:
        datasets = list_datasets(client, status="ready").items
    except ApiError as exc:
        st.session_state.pipelines_run_pending = False
        error_state(title="Datasets unavailable", message=exc.message)
        return
    if not datasets:
        st.session_state.pipelines_run_pending = False
        empty_state(
            title="No ready dataset",
            message="Upload and verify a dataset on the Datasets page first.",
        )
        return

    by_id = {item.id: item for item in datasets}
    cols = st.columns([3, 1, 2])
    with cols[0]:
        dataset_id = st.selectbox(
            "Source dataset",
            options=list(by_id),
            format_func=lambda key: f"{by_id[key].name} · {key[:8]}",
            key="pipelines_run_dataset",
            disabled=pending,
        )
    with cols[1]:
        task_type = st.selectbox(
            "Task type",
            options=list(TASK_TYPES),
            key="pipelines_run_task_type",
            disabled=pending,
        )
    with cols[2]:
        target_column = st.text_input(
            "Target column",
            key="pipelines_run_target",
            placeholder="e.g. label",
            help="Required. Column of the dataset to predict.",
            disabled=pending,
        )
    release_eligible = st.checkbox(
        "Request release eligibility (applied only if QA passes)",
        value=False,
        key="pipelines_run_release_eligible",
        disabled=pending,
    )
    st.button(
        "Running…" if pending else "Run Pipeline",
        type="primary",
        key="pipelines_run_submit",
        on_click=_request_run,
        disabled=pending,
    )

    if not pending:
        return

    # The controls above were already sent disabled to the browser. Clear the
    # flag now so an unexpected exception can never leave the form locked.
    st.session_state.pipelines_run_pending = False
    payload: dict | None = None
    try:
        payload = build_pipeline_run_payload(
            source_dataset_id=dataset_id,
            task_type=task_type,
            target_column=target_column,
            release_eligible=release_eligible,
        )
        with st.spinner(
            "Pipeline running (Data → Training → QA → Gate). This can take a while…"
        ):
            run = start_pipeline_run(client, payload)
    except ApiError as exc:
        if (
            payload is not None
            and exc.status_code is None
            and "timeout" in exc.message.lower()
        ):
            message = (
                f"{exc.message} The run may still be executing on the server — "
                f"check 'List recent runs' (pipeline_run_id="
                f"{payload['pipeline_run_id']})."
            )
        else:
            message = f"Pipeline request failed: {exc.message}"
        st.session_state.pipelines_run_flash = ("error", message)
        st.rerun()
        return  # unreachable in Streamlit (rerun raises); guards mocked runs

    st.session_state.pipelines_detail_id = run.pipeline_run_id
    st.session_state.pipelines_auto_list = True
    if run.status == "SUCCEEDED":
        message = (
            f"Pipeline run created: {run.pipeline_run_id} (status={run.status})."
        )
        if getattr(run, "gate_release_eligible", None) is True:
            message += _pending_approval_note(client, run.pipeline_run_id)
        st.session_state.pipelines_run_flash = ("success", message)
    else:
        st.session_state.pipelines_run_flash = (
            "warning",
            f"Pipeline run {run.pipeline_run_id} finished with "
            f"status={run.status}, stopped_at={run.stopped_at}. "
            "See the detail below.",
        )
    st.rerun()


def _pending_approval_note(client: ApiClient, pipeline_run_id: str) -> str:
    """Confirm a PENDING row via the existing approvals GET, without a new API."""
    try:
        approval = get_approval(client, pipeline_run_id)
    except ApiError:
        approval = None
    if approval is not None and approval.status == "PENDING":
        return " A PENDING approval request is on the Approvals page."
    return (
        " Release is eligible, but no PENDING approval was confirmed. "
        "Use Approvals → Create PENDING from pipeline_run_id if it is missing."
    )


def _render_pipeline(run: PipelineRunView) -> None:
    st.markdown(f"### `{run.pipeline_run_id}`")
    st.markdown(
        f"**Status:** `{run.status}` · **stopped_at:** `{run.stopped_at}`"
    )
    eligible = run.gate_release_eligible
    eligible_note = (
        "approvable"
        if eligible is True
        else "not eligible for human approval"
        if eligible is False
        else "gate missing in payload"
    )
    st.markdown(
        f"**QA:** `{run.qa_decision}` · **Gate eligible:** "
        f"`{eligible}` ({eligible_note}) · **Gate QA:** `{run.gate_qa_decision}`"
    )
    if run.run_id or run.model_uri:
        st.code(
            f"run_id={run.run_id}\n"
            f"model_uri={run.model_uri}\n"
            f"processed_dataset_id={run.processed_dataset_id}",
            language="text",
        )
    if run.qa_reasons:
        st.write("QA reasons:", run.qa_reasons)
    if run.gate_reasons:
        st.write("Gate reasons:", run.gate_reasons)

    st.subheader("Node metadata")
    if not run.node_meta:
        st.write("No node_meta in payload.")
        return
    st.dataframe(
        [
            {
                "node": n.node,
                "status": n.status,
                "error_code": n.error_code,
                "request_id": n.request_id,
                "started_at": n.started_at,
                "finished_at": n.finished_at,
            }
            for n in run.node_meta
        ],
        use_container_width=True,
        hide_index=True,
    )
