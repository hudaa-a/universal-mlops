"""Runs page — technical analytics workspace."""

from __future__ import annotations

import streamlit as st

from components.badges import badge_html
from components.charts import plotly_base_layout
from components.header import control_header_meta, page_header, preview_banner
from components.layout import bordered_panel, html_table, panel_header
from components.states import empty_state, error_state
from config import get_settings
from services.api_client import ApiClient, ApiError
from services.experiments import Experiment, list_experiments
from services.registry import list_registered_models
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
from styles.tokens import COLORS
from utils.formatting import format_timestamp, short_id
from utils.session import get_selected_experiment_id, set_selected_experiment_id


def render() -> None:
    settings = get_settings()
    head, action = st.columns([6.2, 1])
    with head:
        page_header(
            "Runs",
            "Technical analytics workspace — inventory, metrics, and lineage.",
            right_html=control_header_meta(
                preview=settings.preview_mode,
                api_base_url=settings.api_base_url,
            ),
        )
    with action:
        st.write("")
        if st.button("Refresh", type="secondary", key="runs_refresh_btn"):
            st.session_state.runs_refresh = int(
                st.session_state.get("runs_refresh", 0)
            ) + 1
            st.rerun()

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
    inventory, details = st.columns((1.35, 1), gap="medium")
    with inventory:
        _render_runs_table(filtered, selected_experiment)
    with details:
        if filtered:
            _render_run_detail(filtered, client=client)
        else:
            with bordered_panel():
                panel_header("Selected run", None)
                empty_state(
                    "No run selected",
                    "Load runs to inspect parameters, metrics, tags and artifact URI.",
                )
        _render_registry_summary(client)


def _render_filters(experiments: list[Experiment]) -> Experiment:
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

    with bordered_panel():
        panel_header("Filters", "POST /api/v1/runs/search")
        controls = st.columns([3, 2, 2])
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

    return by_id[labels[exp_label]]


def _render_charts(runs: list[Run]) -> None:
    left, right = st.columns(2, gap="medium")
    with left:
        _status_chart(status_distribution(runs) if runs else {})
    with right:
        _metric_comparison_chart(runs)
    _param_performance_chart(runs)


def _status_chart(dist: dict[str, int]) -> None:
    with bordered_panel():
        panel_header("Run status distribution", f"{sum(dist.values())} runs" if dist else None)
        if not dist:
            empty_state("No statuses", "Status distribution appears when runs load.")
            return

        total = sum(dist.values()) or 1
        rows = ['<div class="umo-outcome">']
        for label, count in dist.items():
            pct = count * 100 / total
            color = _status_color(label)
            width = max(pct, 2) if count else 0
            rows.append(
                '<div class="umo-outcome-row">'
                f'<span class="umo-outcome-label">{label.title()}</span>'
                '<div class="umo-outcome-track">'
                f'<div class="umo-outcome-fill" style="width:{width:.1f}%;background:{color}"></div>'
                "</div>"
                f'<span class="umo-outcome-count">{count} ({pct:.0f}%)</span>'
                "</div>"
            )
        rows.append("</div>")
        st.markdown("".join(rows), unsafe_allow_html=True)


def _metric_comparison_chart(runs: list[Run]) -> None:
    keys = collect_metric_keys(runs)
    with bordered_panel():
        panel_header("Metric comparison", "selected experiment")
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

        import plotly.graph_objects as go

        fig = go.Figure(
            data=[
                go.Bar(
                    x=labels,
                    y=values,
                    marker_color=COLORS["chart_1"],
                    hovertemplate="%{x}<br>" + metric_key + "=%{y}<extra></extra>",
                )
            ]
        )
        fig.update_layout(
            **plotly_base_layout(
                height=280,
                margin={"l": 48, "r": 12, "t": 16, "b": 72},
                xaxis_tickangle=-25,
                xaxis_title="Run",
                yaxis_title=metric_key,
            )
        )
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def _numeric_params(runs: list[Run]) -> list[str]:
    keys: set[str] = set()
    for run in runs:
        for key, value in run.data.params.items():
            try:
                float(value)
            except (TypeError, ValueError):
                continue
            keys.add(key)
    return sorted(keys)


def _param_performance_chart(runs: list[Run]) -> None:
    metric_keys = collect_metric_keys(runs)
    param_keys = _numeric_params(runs)
    with bordered_panel():
        panel_header("Hyperparameter vs performance", "numeric params only")
        if not metric_keys or not param_keys:
            empty_state(
                "No numeric parameter–metric pairs",
                "A scatter plot appears when runs log at least one numeric "
                "hyperparameter and one metric.",
            )
            return

        cols = st.columns(2)
        with cols[0]:
            param_key = st.selectbox("Parameter", options=param_keys, key="runs_scatter_param")
        with cols[1]:
            metric_key = st.selectbox("Metric", options=metric_keys, key="runs_scatter_metric")

        xs: list[float] = []
        ys: list[float] = []
        labels: list[str] = []
        for run in runs:
            if param_key not in run.data.params or metric_key not in run.data.metrics:
                continue
            try:
                xs.append(float(run.data.params[param_key]))
            except (TypeError, ValueError):
                continue
            ys.append(float(run.data.metrics[metric_key]))
            labels.append(run.info.run_name or short_id(run.info.run_id, keep=10))

        if len(xs) < 2:
            empty_state(
                "Not enough paired observations",
                f"Need at least two runs that log both « {param_key} » and « {metric_key} ».",
            )
            return

        import plotly.graph_objects as go

        fig = go.Figure(
            data=[
                go.Scatter(
                    x=xs,
                    y=ys,
                    mode="markers",
                    text=labels,
                    marker={
                        "size": 10,
                        "color": COLORS["chart_1"],
                        "line": {"width": 1, "color": COLORS["bg_elevated"]},
                    },
                    hovertemplate="%{text}<br>"
                    + param_key
                    + "=%{x}<br>"
                    + metric_key
                    + "=%{y}<extra></extra>",
                )
            ]
        )
        fig.update_layout(
            **plotly_base_layout(
                height=280,
                margin={"l": 52, "r": 12, "t": 12, "b": 48},
                xaxis_title=param_key,
                yaxis_title=metric_key,
            )
        )
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def _render_runs_table(runs: list[Run], experiment: Experiment) -> None:
    with bordered_panel():
        panel_header(
            "Runs inventory",
            f"{experiment.name} · {short_id(experiment.experiment_id, keep=10)}",
        )
        if not runs:
            empty_state(
                "No runs for this experiment",
                "Start a run through the API or clear status/search filters.",
            )
            return

        rows = []
        for row in runs_as_table_rows(runs):
            rows.append(
                {
                    "Name": row["run_name"],
                    "Status": badge_html(str(row["status"])),
                    "Run ID": short_id(str(row["run_id"]), keep=14),
                    "Params": row["params_count"],
                    "Metrics": row["metrics_count"],
                    "Started": format_timestamp(row["start_time"]),
                }
            )
        html_table(
            rows,
            ["Name", "Status", "Run ID", "Params", "Metrics", "Started"],
            mono_columns=["Run ID", "Started"],
            empty_title="No runs",
            empty_message="No runs matched the current filters.",
        )
        st.caption(f"Showing {len(runs)} run(s)")


def _render_run_detail(runs: list[Run], *, client: ApiClient) -> None:
    with bordered_panel():
        panel_header("Selected run", "GET /api/v1/runs/{run_id}")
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
        artifact = detail.info.artifact_uri or "—"
        st.markdown(
            f"""
            <div class="umo-service-card-row">
              <div>
                <div class="umo-service-card-title">{detail.info.run_name or "Unnamed run"}</div>
                <div class="umo-mono" style="margin-top:0.2rem">{detail.info.run_id}</div>
              </div>
              {badge_html(status)}
            </div>
            <div class="umo-detail-grid">
              <div><div class="umo-detail-label">Experiment ID</div>
                <span class="umo-mono">{detail.info.experiment_id}</span></div>
              <div><div class="umo-detail-label">Lifecycle</div>{detail.info.lifecycle_stage or "—"}</div>
              <div><div class="umo-detail-label">Started</div>
                <span class="umo-mono">{format_timestamp(detail.info.start_time)}</span></div>
              <div><div class="umo-detail-label">Ended</div>
                <span class="umo-mono">{format_timestamp(detail.info.end_time)}</span></div>
              <div style="grid-column:1 / -1"><div class="umo-detail-label">Artifact URI</div>
                <span class="umo-mono">{artifact}</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        tabs = st.tabs(["Parameters", "Metrics", "Tags"])
        with tabs[0]:
            if detail.data.params:
                html_table(
                    [{"Key": k, "Value": v} for k, v in sorted(detail.data.params.items())],
                    ["Key", "Value"],
                    mono_columns=["Value"],
                )
            else:
                empty_state("No parameters", "This run has no logged params.")
        with tabs[1]:
            if detail.data.metrics:
                html_table(
                    [
                        {"Metric": k, "Value": f"{v:g}"}
                        for k, v in sorted(detail.data.metrics.items())
                    ],
                    ["Metric", "Value"],
                    mono_columns=["Value"],
                )
            else:
                empty_state("No metrics", "This run has no logged metrics.")
        with tabs[2]:
            if detail.data.tags:
                html_table(
                    [{"Key": k, "Value": v} for k, v in sorted(detail.data.tags.items())],
                    ["Key", "Value"],
                    mono_columns=["Value"],
                )
            else:
                empty_state("No tags", "This run has no tags.")


def _render_registry_summary(client: ApiClient) -> None:
    with bordered_panel():
        panel_header("Model Registry", "live inventory")
        try:
            models = list_registered_models(client, max_results=50)
        except ApiError as exc:
            empty_state("Registry unavailable", exc.message)
            return
        if not models:
            empty_state(
                "No registered models",
                "Register a model from a run on the Model Registry page.",
            )
            return
        rows = []
        for model in models[:8]:
            aliases = ", ".join(sorted(model.aliases.keys())) or "—"
            rows.append(
                {
                    "Model": model.name,
                    "Aliases": aliases,
                    "Updated": format_timestamp(model.last_updated_timestamp),
                }
            )
        html_table(rows, ["Model", "Aliases", "Updated"], mono_columns=["Updated"])
        st.caption(f"{len(models)} registered model(s)")


def _status_color(label: str) -> str:
    key = label.upper()
    if key in {"FINISHED", "COMPLETED", "OK"}:
        return COLORS["success"]
    if key == "FAILED":
        return COLORS["danger"]
    if key == "RUNNING":
        return COLORS["warning"]
    if key in {"KILLED", "CANCELLED", "CANCELED"}:
        return COLORS["chart_5"]
    return COLORS["info"]
