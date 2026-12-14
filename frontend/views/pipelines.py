"""Pipelines page — monitor orchestration results via Houda's Pipeline API."""

from __future__ import annotations

import streamlit as st

from components.header import control_header_meta, page_header
from components.states import empty_state, error_state
from config import get_settings
from services.api_client import ApiClient, ApiError
from services.pipelines import get_pipeline_run, list_pipeline_runs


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
        "GET /api/v1/pipelines/runs (summary) · "
        "GET /api/v1/pipelines/runs/{pipeline_run_id} (full detail)."
    )

    if settings.preview_mode:
        empty_state(
            title="Preview mode",
            message="Pipeline monitoring requires Houda's live Pipeline API.",
        )
        return

    client = ApiClient(settings)
    pipeline_id = st.text_input(
        "Lookup pipeline_run_id",
        key="pipelines_lookup_id",
    )
    c1, c2 = st.columns(2)
    with c1:
        lookup = st.button("Load pipeline", type="primary", key="pipelines_load")
    with c2:
        refresh_list = st.button(
            "List recent runs", type="secondary", key="pipelines_list"
        )

    if lookup and pipeline_id.strip():
        try:
            run = get_pipeline_run(client, pipeline_id.strip())
            _render_pipeline(run)
        except ApiError as exc:
            error_state(
                title="Pipeline API unavailable or not found",
                message=str(exc),
            )
        return

    if refresh_list:
        try:
            listing = list_pipeline_runs(client)
        except ApiError as exc:
            error_state(
                title="Pipeline list unavailable",
                message=(
                    f"{exc} — confirm Houda exposed GET /api/v1/pipelines/runs."
                ),
            )
            return
        if not listing.items:
            empty_state(
                title="No pipeline runs",
                message="No runs returned by the Pipeline API.",
            )
            return
        st.dataframe(
            [
                {
                    "pipeline_run_id": item.pipeline_run_id,
                    "status": item.status,
                    "stopped_at": item.stopped_at,
                    "qa": item.qa_decision,
                    "gate_eligible": item.gate_release_eligible,
                    "finished_at": item.finished_at,
                }
                for item in listing.items
            ],
            use_container_width=True,
            hide_index=True,
        )
        return

    empty_state(
        title="Select a pipeline",
        message="Enter a pipeline_run_id or list recent runs from Houda's API.",
    )


def _render_pipeline(run) -> None:
    st.markdown(f"### `{run.pipeline_run_id}`")
    st.markdown(
        f"**Status:** `{run.status}` · **stopped_at:** `{run.stopped_at}`"
    )
    st.markdown(
        f"**QA:** `{run.qa_decision}` · **Gate eligible:** "
        f"`{run.gate_release_eligible}` · **Gate QA:** `{run.gate_qa_decision}`"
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
