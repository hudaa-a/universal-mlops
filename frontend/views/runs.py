"""Runs page — search, filter and inspect runs via FastAPI."""

from __future__ import annotations

import streamlit as st

from components.badges import badge_html
from components.header import page_header, preview_banner
from components.metrics import metric_cards
from components.sections import section_header
from components.states import empty_state, error_state
from components.tables import data_table
from config import get_settings
from services.api_client import ApiClient, ApiError
from services.experiments import Experiment, list_experiments
from services.runs import (
    KNOWN_RUN_STATUSES,
    Run,
    collect_metric_keys,
    filter_runs_by_query,
    filter_runs_by_status,
    get_run,
    runs_as_table_rows,
    search_runs,
    status_distribution,
)
from utils.formatting import format_timestamp, short_id
from utils.session import get_selected_experiment_id, set_selected_experiment_id


def render() -> None:
    settings = get_settings()
    page_header(
        "Runs",
        "Inspect run status, parameters, metrics, tags and artifact URIs.",
    )

    if "runs_refresh" not in st.session_state:
        st.session_state.runs_refresh = 0
    if "runs_selected_id" not in st.session_state:
        st.session_state.runs_selected_id = None

    if settings.preview_mode:
        preview_banner(
            "Runs require a live API — preview fixtures are not used here."
        )
        empty_state(
            "Preview mode",
            "Disable FRONTEND_PREVIEW_MODE to load runs from FastAPI.",
        )
        return

    client = ApiClient(settings)

    try:
        with st.spinner("Loading experiments for run search…"):
            experiments = list_experiments(client, max_results=1000)
    except ApiError as exc:
        error_state("API unavailable", exc.message)
        empty_state(
            "Cannot load runs",
            "Experiments must be loaded first because run search requires "
            "non-empty experiment_ids.",
        )
        return

    if not experiments:
        empty_state(
            "No experiments available",
            "Create an experiment first, then search runs for it.",
        )
        return

    selected_experiment = _render_filters(experiments)
    set_selected_experiment_id(selected_experiment.experiment_id)

    _ = st.session_state.runs_refresh
    try:
        with st.spinner("Searching runs…"):
            runs = search_runs(
                client,
                experiment_ids=[selected_experiment.experiment_id],
                filter_string="",
                max_results=1000,
                order_by=["start_time DESC"],
            )
    except ApiError as exc:
        error_state("Run search failed", exc.message)
        return

    status_choice = st.session_state.get("runs_status_filter", "ALL")
    query = str(st.session_state.get("runs_search_query", "") or "")
    filtered = filter_runs_by_query(
        filter_runs_by_status(runs, status_choice),
        query,
    )

    _render_charts(filtered)
    _render_runs_table(filtered, selected_experiment)
    if filtered:
        _render_run_detail(filtered, client=client)


def _render_filters(experiments: list[Experiment]) -> Experiment:
    section_header("Run filters", "POST /api/v1/runs/search")

    by_id = {item.experiment_id: item for item in experiments}
    labels = {
        f"{item.name} · {short_id(item.experiment_id, keep=10)}": item.experiment_id
        for item in experiments
    }
    label_list = list(labels.keys())

    preferred = get_selected_experiment_id()
    default_index = 0
    if preferred and preferred in by_id:
        for idx, label in enumerate(label_list):
            if labels[label] == preferred:
                default_index = idx
                break

    controls = st.columns([3, 2, 2, 1])
    with controls[0]:
        exp_label = st.selectbox(
            "Experiment",
            options=label_list,
            index=default_index,
            key="runs_experiment_choice",
            help="Run search always requires at least one experiment_id.",
        )
    with controls[1]:
        st.selectbox(
            "Status",
            options=["ALL", *KNOWN_RUN_STATUSES],
            index=0,
            key="runs_status_filter",
        )
    with controls[2]:
        st.text_input(
            "Search run name or ID",
            placeholder="Filter loaded runs…",
            key="runs_search_query",
        )
    with controls[3]:
        if st.button("Refresh", use_container_width=True, key="runs_refresh_btn"):
            st.session_state.runs_refresh = int(
                st.session_state.get("runs_refresh", 0)
            ) + 1
            st.rerun()

    return by_id[labels[exp_label]]


def _render_charts(runs: list[Run]) -> None:
    section_header("Run analytics", "derived from the current search results")
    if not runs:
        empty_state(
            "No runs to chart",
            "Adjust filters or start runs for this experiment.",
        )
        return

    dist = status_distribution(runs)
    metric_cards(
        [
            ("Runs loaded", len(runs), "after filters"),
            ("Distinct statuses", len(dist), None),
            (
                "With metrics",
                sum(1 for run in runs if run.data.metrics),
                None,
            ),
        ]
    )

    left, right = st.columns(2)
    with left:
        _status_chart(dist)
    with right:
        _metric_comparison_chart(runs)


def _status_chart(dist: dict[str, int]) -> None:
    if not dist:
        empty_state("No statuses", "Status distribution appears when runs load.")
        return
    try:
        import plotly.graph_objects as go
    except ImportError:
        st.dataframe(
            [{"Status": k, "Count": v} for k, v in sorted(dist.items())],
            use_container_width=True,
            hide_index=True,
        )
        return

    labels = list(dist.keys())
    values = [dist[k] for k in labels]
    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.45,
                textinfo="label+value",
            )
        ]
    )
    fig.update_layout(
        title="Status distribution",
        margin=dict(l=10, r=10, t=40, b=10),
        height=320,
        showlegend=True,
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def _metric_comparison_chart(runs: list[Run]) -> None:
    keys = collect_metric_keys(runs)
    if not keys:
        empty_state(
            "No metrics logged",
            "Metric comparison appears when runs include numeric metrics.",
        )
        return

    metric_key = st.selectbox(
        "Metric to compare",
        options=keys,
        key="runs_metric_compare_key",
    )
    labels: list[str] = []
    values: list[float] = []
    for run in runs:
        if metric_key not in run.data.metrics:
            continue
        label = run.info.run_name or short_id(run.info.run_id, keep=10)
        labels.append(label)
        values.append(float(run.data.metrics[metric_key]))

    if not values:
        empty_state(
            "Metric missing on filtered runs",
            f"No run in the current result set has metric « {metric_key} ».",
        )
        return

    try:
        import plotly.graph_objects as go
    except ImportError:
        st.dataframe(
            [{"Run": lab, metric_key: val} for lab, val in zip(labels, values)],
            use_container_width=True,
            hide_index=True,
        )
        return

    fig = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=values,
                marker_color="#4C7DFF",
            )
        ]
    )
    fig.update_layout(
        title=f"Metric comparison · {metric_key}",
        margin=dict(l=10, r=10, t=40, b=80),
        height=320,
        xaxis_tickangle=-30,
        yaxis_title=metric_key,
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def _render_runs_table(runs: list[Run], experiment: Experiment) -> None:
    section_header(
        "Runs inventory",
        f"experiment={experiment.name} ({short_id(experiment.experiment_id, keep=10)})",
    )
    if not runs:
        empty_state(
            "No runs for this experiment",
            "Start a run through the API or clear status/search filters.",
        )
        return

    rows = runs_as_table_rows(runs)
    display_rows = [
        {
            "Name": row["run_name"],
            "Status": row["status"],
            "Run ID": short_id(str(row["run_id"]), keep=14),
            "Experiment": short_id(str(row["experiment_id"]), keep=8),
            "Params": row["params_count"],
            "Metrics": row["metrics_count"],
            "Tags": row["tags_count"],
            "Started": format_timestamp(row["start_time"]),
            "Ended": format_timestamp(row["end_time"]),
        }
        for row in rows
    ]
    data_table(
        display_rows,
        columns=[
            "Name",
            "Status",
            "Run ID",
            "Experiment",
            "Params",
            "Metrics",
            "Tags",
            "Started",
            "Ended",
        ],
        empty_title="No runs",
        empty_message="No runs matched the current filters.",
    )
    st.caption(f"Showing {len(runs)} run(s)")


def _render_run_detail(runs: list[Run], *, client: ApiClient) -> None:
    section_header("Run details", "GET /api/v1/runs/{run_id}")
    options = {
        f"{(run.info.run_name or 'run')} · {short_id(run.info.run_id, keep=12)}": run
        for run in runs
    }
    labels = list(options.keys())
    default_index = 0
    selected_id = st.session_state.get("runs_selected_id")
    if selected_id:
        for idx, run in enumerate(runs):
            if run.info.run_id == selected_id:
                default_index = idx
                break

    choice = st.selectbox(
        "Select run",
        options=labels,
        index=default_index,
        key="runs_detail_choice",
    )
    selected = options[choice]
    st.session_state.runs_selected_id = selected.info.run_id

    detail = selected
    try:
        with st.spinner("Refreshing run…"):
            detail = get_run(client, selected.info.run_id)
    except ApiError as exc:
        st.warning(f"Using search payload (refresh failed): {exc.message}")

    status = detail.info.status or "unknown"
    st.markdown(
        f"""
        <div class="umo-card">
          <div style="display:flex;justify-content:space-between;gap:1rem;align-items:center">
            <div>
              <div style="font-size:1.15rem;font-weight:700">{detail.info.run_name or "Unnamed run"}</div>
              <div style="color:#6B7A99;font-size:0.8rem;margin-top:0.25rem;font-family:JetBrains Mono,monospace">
                {detail.info.run_id}
              </div>
            </div>
            {badge_html(status)}
          </div>
          <div style="margin-top:1rem;display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:0.75rem 1.25rem;color:#9AA8C7;font-size:0.9rem">
            <div><span style="color:#6B7A99">Experiment ID</span><br/>{detail.info.experiment_id}</div>
            <div><span style="color:#6B7A99">Lifecycle</span><br/>{detail.info.lifecycle_stage or "—"}</div>
            <div><span style="color:#6B7A99">Started</span><br/>{format_timestamp(detail.info.start_time)}</div>
            <div><span style="color:#6B7A99">Ended</span><br/>{format_timestamp(detail.info.end_time)}</div>
            <div style="grid-column:1 / -1"><span style="color:#6B7A99">Artifact URI</span><br/>
              <span style="font-family:JetBrains Mono,monospace;font-size:0.8rem;word-break:break-all">{detail.info.artifact_uri or "—"}</span>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    cols = st.columns(3)
    with cols[0]:
        st.markdown("**Parameters**")
        if detail.data.params:
            data_table(
                [{"Key": k, "Value": v} for k, v in sorted(detail.data.params.items())],
                columns=["Key", "Value"],
            )
        else:
            empty_state("No parameters", "This run has no logged params.")
    with cols[1]:
        st.markdown("**Metrics**")
        if detail.data.metrics:
            data_table(
                [
                    {"Metric": k, "Value": f"{v:g}"}
                    for k, v in sorted(detail.data.metrics.items())
                ],
                columns=["Metric", "Value"],
            )
        else:
            empty_state("No metrics", "This run has no logged metrics.")
    with cols[2]:
        st.markdown("**Tags**")
        if detail.data.tags:
            data_table(
                [{"Key": k, "Value": v} for k, v in sorted(detail.data.tags.items())],
                columns=["Key", "Value"],
            )
        else:
            empty_state("No tags", "This run has no tags.")
