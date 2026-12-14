"""Pipelines page — monitor orchestration results via Houda's Pipeline API."""

from __future__ import annotations

import streamlit as st

from components.header import control_header_meta, page_header
from components.states import empty_state, error_state
from config import get_settings
from services.api_client import ApiClient, ApiError
from services.pipelines import PipelineRunView, get_pipeline_run, list_pipeline_runs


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
