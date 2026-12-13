"""Overview — premium MLOps control center."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
from html import escape
from typing import Any

import plotly.graph_objects as go
import streamlit as st

from components.badges import badge_html
from components.charts import plotly_base_layout
from components.header import control_header_meta, page_header, preview_banner
from components.layout import bordered_panel, html_table, panel_header
from components.metrics import metric_cards
from components.states import empty_state, error_state
from config import get_settings
from services.health import overall_readiness
from services.overview import OverviewData, load_overview
from styles.tokens import COLORS
from utils.formatting import format_timestamp, short_id

_SESSION_LAST_CHECK = "overview_last_check"
_SESSION_REFRESH = "overview_refresh_counter"

_INFRA_ICONS = {
    "API": (
        '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" '
        'stroke="currentColor" stroke-width="1.8"><circle cx="12" cy="12" r="3"/>'
        '<path d="M12 3v3M12 18v3M3 12h3M18 12h3M5.6 5.6l2.1 2.1M16.3 16.3l2.1 2.1'
        'M5.6 18.4l2.1-2.1M16.3 7.7l2.1-2.1"/></svg>'
    ),
    "PostgreSQL": (
        '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" '
        'stroke="currentColor" stroke-width="1.8"><ellipse cx="12" cy="7" rx="7" ry="3"/>'
        '<path d="M5 7v6c0 1.7 3.1 3 7 3s7-1.3 7-3V7"/><path d="M5 13v4c0 1.7 3.1 3 7 3s7-1.3 7-3v-4"/></svg>'
    ),
    "MinIO": (
        '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" '
        'stroke="currentColor" stroke-width="1.8"><rect x="4" y="7" width="16" height="12" rx="2"/>'
        '<path d="M8 7V6a4 4 0 0 1 8 0v1"/></svg>'
    ),
    "MLflow": (
        '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" '
        'stroke="currentColor" stroke-width="1.8"><path d="M4 18V8l8-4 8 4v10"/>'
        '<path d="M12 10v8"/><path d="M8 14h8"/></svg>'
    ),
}


def render() -> None:
    settings = get_settings()
    if _SESSION_REFRESH not in st.session_state:
        st.session_state[_SESSION_REFRESH] = 0
    if _SESSION_LAST_CHECK not in st.session_state:
        st.session_state[_SESSION_LAST_CHECK] = None

    _ = st.session_state[_SESSION_REFRESH]
    with st.spinner("Loading platform overview…"):
        data = load_overview(settings)
    st.session_state[_SESSION_LAST_CHECK] = datetime.now(timezone.utc).isoformat()

    head, action = st.columns([6.2, 1])
    with head:
        page_header(
            "Overview",
            "Operational inventory, experiment activity, and infrastructure readiness.",
            right_html=control_header_meta(
                preview=settings.preview_mode,
                api_base_url=settings.api_base_url,
                last_check=format_timestamp(st.session_state[_SESSION_LAST_CHECK]),
            ),
        )
    with action:
        st.write("")
        if st.button("Refresh", type="secondary", key="overview_refresh_btn"):
            st.session_state[_SESSION_REFRESH] = int(
                st.session_state.get(_SESSION_REFRESH, 0)
            ) + 1
            st.rerun()

    if data.source == "preview" and data.preview_label:
        preview_banner(data.preview_label)

    metric_cards(
        [
            ("Datasets", data.metrics.get("datasets"), None),
            ("Experiments", data.metrics.get("experiments"), None),
            ("Runs", data.metrics.get("runs"), None),
            ("Registered Models", data.metrics.get("registered_models"), None),
        ]
    )

    if data.error and data.source == "empty":
        error_state("API unreachable", data.error)
        empty_state(
            "Waiting for backend data",
            "Start FastAPI (uvicorn api.main:app) or enable "
            "FRONTEND_PREVIEW_MODE=true for labelled demo fixtures.",
        )
        _render_infra(data)
        return

    if data.partial_errors:
        st.caption("Partial load issues: " + " · ".join(data.partial_errors))

    chart_left, chart_right = st.columns(2, gap="medium")
    with chart_left:
        _render_status_chart(data)
    with chart_right:
        _render_metric_comparison(data)

    scatter_col, table_col = st.columns((1, 1.2), gap="medium")
    with scatter_col:
        _render_model_performance(data)
    with table_col:
        _render_recent_runs(data)

    _render_infra(data)
    st.markdown(
        f'<div class="umo-footer-meta">api {escape(settings.api_base_url)} · source={data.source}</div>',
        unsafe_allow_html=True,
    )


def _render_infra(data: OverviewData) -> None:
    with bordered_panel():
        panel_header(
            "Infrastructure readiness",
            "Liveness and per-dependency readiness from FastAPI.",
        )
        if data.source == "preview":
            empty_state(
                "Preview mode — no live infrastructure probe",
                "Readiness is not shown from fixtures. Disable preview mode to query "
                "/api/v1/health and /api/v1/ready.",
            )
            return

        infra = data.infra
        kind = overall_readiness(infra)
        cells = [
            ("API", infra.api),
            ("PostgreSQL", infra.postgres),
            ("MinIO", infra.minio),
            ("MLflow", infra.mlflow),
        ]
        parts = [
            f'<p class="umo-service-card-desc" style="margin:0 0 0.7rem">Overall {escape(kind)}.</p>',
            '<div class="umo-infra-bar">',
        ]
        for name, status in cells:
            icon = _INFRA_ICONS.get(name, "")
            parts.append(
                '<div class="umo-infra-cell">'
                '<div class="umo-infra-left">'
                f'<span class="umo-infra-icon">{icon}</span>'
                f'<span class="umo-infra-name">{escape(name)}</span>'
                "</div>"
                f"{badge_html(status)}"
                "</div>"
            )
        parts.append("</div>")
        st.markdown("".join(parts), unsafe_allow_html=True)


def _experiment_names(data: OverviewData) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for item in data.recent_experiments:
        exp_id = str(item.get("experiment_id") or "")
        if exp_id:
            mapping[exp_id] = str(item.get("name") or exp_id)
    return mapping


def _runs_with_metrics(data: OverviewData) -> list[dict[str, Any]]:
    rows = []
    for item in data.recent_runs:
        metrics = item.get("metrics")
        if isinstance(metrics, dict) and metrics:
            rows.append(item)
    return rows


def _metric_keys(runs: list[dict[str, Any]]) -> list[str]:
    keys: set[str] = set()
    for run in runs:
        metrics = run.get("metrics")
        if isinstance(metrics, dict):
            keys.update(str(k) for k in metrics)
    return sorted(keys)


def _render_status_chart(data: OverviewData) -> None:
    dist = data.run_status_distribution
    total = sum(dist.values()) if dist else 0
    with bordered_panel():
        panel_header("Run outcomes", f"{total} runs" if total else None)
        if not dist:
            empty_state(
                "No run outcomes",
                "Status breakdown appears when run search returns data.",
            )
            return

        order = ["FINISHED", "COMPLETED", "FAILED", "RUNNING", "KILLED", "SCHEDULED"]
        labels = [key for key in order if key in dist] + [
            key for key in dist if key not in order
        ]
        rows = ['<div class="umo-outcome">']
        for label in labels:
            count = dist[label]
            pct = (count * 100 / total) if total else 0
            color = _status_color(label)
            width = max(pct, 2) if count else 0
            rows.append(
                '<div class="umo-outcome-row">'
                f'<span class="umo-outcome-label">{escape(_pretty_status(label))}</span>'
                '<div class="umo-outcome-track">'
                f'<div class="umo-outcome-fill" style="width:{width:.1f}%;background:{color}"></div>'
                "</div>"
                f'<span class="umo-outcome-count">{count} ({pct:.0f}%)</span>'
                "</div>"
            )
        rows.append("</div>")
        st.markdown("".join(rows), unsafe_allow_html=True)


def _pretty_status(label: str) -> str:
    mapping = {
        "FINISHED": "Completed",
        "COMPLETED": "Completed",
        "FAILED": "Failed",
        "RUNNING": "Running",
        "KILLED": "Canceled",
        "CANCELED": "Canceled",
        "CANCELLED": "Canceled",
    }
    return mapping.get(label.upper(), label.title())


def _render_metric_comparison(data: OverviewData) -> None:
    runs = _runs_with_metrics(data)
    keys = _metric_keys(runs)
    with bordered_panel():
        panel_header("Experiment metric comparison", "scalar metrics per run")
        if not keys:
            empty_state(
                "No comparable metrics",
                "This chart appears when loaded runs include numeric metrics.",
            )
            return

        metric_key = st.selectbox("Metric", options=keys, key="overview_metric_key")
        names = _experiment_names(data)
        grouped: dict[str, list[tuple[int, float]]] = defaultdict(list)
        for run in sorted(runs, key=lambda item: item.get("start_time") or 0):
            metrics = run.get("metrics") or {}
            if metric_key not in metrics:
                continue
            exp_id = str(run.get("experiment_id") or "unknown")
            grouped[exp_id].append((len(grouped[exp_id]) + 1, float(metrics[metric_key])))

        if not grouped:
            empty_state(
                "Metric missing on loaded runs",
                f"No run in the current sample has metric « {metric_key} ».",
            )
            return

        fig = go.Figure()
        palette = [
            COLORS["chart_1"],
            COLORS["chart_2"],
            COLORS["chart_3"],
            COLORS["chart_4"],
            COLORS["chart_5"],
        ]
        for idx, (exp_id, series) in enumerate(grouped.items()):
            xs = [point[0] for point in series]
            ys = [point[1] for point in series]
            fig.add_trace(
                go.Scatter(
                    x=xs,
                    y=ys,
                    mode="lines+markers",
                    name=names.get(exp_id, short_id(exp_id, keep=10)),
                    line={"color": palette[idx % len(palette)], "width": 2},
                    marker={"size": 7},
                    hovertemplate="Run %{x}<br>"
                    + metric_key
                    + "=%{y}<extra>%{fullData.name}</extra>",
                )
            )
        fig.update_layout(
            **plotly_base_layout(
                height=250,
                showlegend=True,
                margin={"l": 48, "r": 12, "t": 28, "b": 40},
                xaxis_title="Run index (oldest → newest in sample)",
                yaxis_title=metric_key,
            )
        )
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        st.caption("Each point is a logged scalar metric from a distinct run — not a training curve.")


def _render_model_performance(data: OverviewData) -> None:
    runs = _runs_with_metrics(data)
    keys = _metric_keys(runs)
    with bordered_panel():
        panel_header("Model performance (latest runs)", None)
        if len(keys) < 2:
            empty_state(
                "Need two metrics",
                "A scatter plot appears when runs expose at least two numeric metrics.",
            )
            return

        preferred = [
            key
            for key in ("precision", "f1", "f1_score", "accuracy", "recall")
            if key in keys
        ]
        x_key = preferred[0] if preferred else keys[0]
        y_candidates = [key for key in preferred if key != x_key] or [
            key for key in keys if key != x_key
        ]
        y_key = y_candidates[0]

        xs: list[float] = []
        ys: list[float] = []
        labels: list[str] = []
        for run in runs:
            metrics = run.get("metrics") or {}
            if x_key not in metrics or y_key not in metrics:
                continue
            xs.append(float(metrics[x_key]))
            ys.append(float(metrics[y_key]))
            labels.append(
                str(run.get("run_name") or short_id(str(run.get("run_id") or ""), keep=10))
            )

        if len(xs) < 2:
            empty_state(
                "Not enough paired points",
                f"Need at least two runs that both log « {x_key} » and « {y_key} ».",
            )
            return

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
                    + x_key
                    + "=%{x}<br>"
                    + y_key
                    + "=%{y}<extra></extra>",
                )
            ]
        )
        fig.update_layout(
            **plotly_base_layout(
                height=280,
                margin={"l": 52, "r": 12, "t": 12, "b": 48},
                xaxis_title=x_key,
                yaxis_title=y_key,
            )
        )
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def _render_recent_runs(data: OverviewData) -> None:
    names = _experiment_names(data)
    with bordered_panel():
        panel_header("Recent runs", "latest activity")
        if not data.recent_runs:
            empty_state(
                "No runs yet",
                "Start runs via the API to see activity here.",
            )
            return

        metric_cols: list[str] = []
        for item in data.recent_runs:
            metrics = item.get("metrics") if isinstance(item.get("metrics"), dict) else {}
            for key in metrics:
                if key not in metric_cols:
                    metric_cols.append(key)
        metric_cols = metric_cols[:2]

        rows = []
        for item in data.recent_runs:
            metrics = item.get("metrics") if isinstance(item.get("metrics"), dict) else {}
            params = item.get("params") if isinstance(item.get("params"), dict) else {}
            exp_id = str(item.get("experiment_id") or "")
            status = str(item.get("status") or "UNKNOWN")
            param_preview = ", ".join(
                f"{k}={v}" for k, v in list(params.items())[:2]
            ) or "—"
            row: dict[str, Any] = {
                "Run ID": short_id(str(item.get("run_id") or ""), keep=12),
                "Experiment": names.get(exp_id, short_id(exp_id, keep=10)),
                "Status": badge_html(status),
                "Params": param_preview,
                "Started": format_timestamp(item.get("start_time")),
            }
            for key in metric_cols:
                value = metrics.get(key)
                row[key] = f"{float(value):.3f}" if isinstance(value, (int, float)) else "—"
            rows.append(row)

        columns = ["Run ID", "Experiment", "Status", *metric_cols, "Params", "Started"]
        html_table(
            rows,
            columns,
            mono_columns=["Run ID", "Params", "Started", *metric_cols],
            empty_title="No runs yet",
            empty_message="Start runs via the API to see activity here.",
        )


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
