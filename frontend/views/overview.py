"""Overview dashboard — foundation visual + API-aware empty states."""

from __future__ import annotations

from typing import Any

import plotly.graph_objects as go
import streamlit as st

from components.badges import badge_html, status_row
from components.header import page_header, preview_banner, welcome_banner
from components.metrics import metric_cards
from components.sections import section_header
from components.states import empty_state, error_state
from components.tables import data_table
from config import get_settings
from services.overview import OverviewData, load_overview
from styles.tokens import COLORS, PLOTLY_LAYOUT
from utils.formatting import format_timestamp, short_id


def render() -> None:
    settings = get_settings()
    page_header(
        "Overview",
        "Platform pulse across datasets, experiments, runs and models.",
        right_html=badge_html(
            "Preview" if settings.preview_mode else "Live",
            variant="warning" if settings.preview_mode else "accent",
        ),
    )

    welcome_banner(
        f"Welcome to {settings.app_name}",
        settings.app_tagline
        + " Use the sidebar to move between platform areas. "
        "This Overview aggregates FastAPI health and inventory signals.",
    )

    with st.spinner("Loading platform overview…"):
        data = load_overview(settings)

    if data.source == "preview" and data.preview_label:
        preview_banner(data.preview_label)

    _render_infra(data)
    _render_metrics(data)

    if data.error and data.source == "empty":
        error_state("API unreachable", data.error)
        empty_state(
            "Waiting for backend data",
            "Start FastAPI (uvicorn api.main:app) or enable "
            "FRONTEND_PREVIEW_MODE=true for labelled demo fixtures.",
        )
        return

    if data.partial_errors:
        st.caption("Partial load issues: " + " · ".join(data.partial_errors))

    left, right = st.columns((1.15, 1), gap="large")
    with left:
        _render_recent_experiments(data)
        _render_recent_runs(data)
    with right:
        _render_status_chart(data)

    st.markdown(
        f'<div class="umo-footer-meta">API · {settings.api_base_url} · '
        f"source={data.source}</div>",
        unsafe_allow_html=True,
    )


def _render_infra(data: OverviewData) -> None:
    section_header("Infrastructure status", "via FastAPI /health & /ready")
    infra = data.infra
    if data.source == "preview":
        status_row(
            [
                ("API", "ok"),
                ("PostgreSQL", "ok"),
                ("MinIO", "ok"),
                ("MLflow", "ok"),
            ]
        )
        st.caption("Preview fixtures — not a live readiness probe.")
        return

    status_row(
        [
            ("API", infra.api),
            ("PostgreSQL", infra.postgres),
            ("MinIO", infra.minio),
            ("MLflow", infra.mlflow),
        ]
    )


def _render_metrics(data: OverviewData) -> None:
    section_header("Platform inventory", "counts from API list endpoints")
    hint = "preview" if data.source == "preview" else "from API"
    metric_cards(
        [
            ("Total datasets", data.metrics.get("datasets"), hint),
            ("Total experiments", data.metrics.get("experiments"), hint),
            ("Total runs", data.metrics.get("runs"), hint),
            ("Registered models", data.metrics.get("registered_models"), hint),
        ]
    )


def _render_recent_experiments(data: OverviewData) -> None:
    section_header("Recent experiment activity", "newest first")
    rows = []
    for item in data.recent_experiments:
        rows.append(
            {
                "Name": item.get("name") or "—",
                "ID": short_id(str(item.get("experiment_id") or ""), keep=10),
                "Stage": item.get("lifecycle_stage") or "—",
                "Updated": format_timestamp(item.get("last_update_time")),
            }
        )
    data_table(
        rows,
        columns=["Name", "ID", "Stage", "Updated"],
        empty_title="No experiments yet",
        empty_message="Create experiments through the API to populate this panel.",
    )


def _render_recent_runs(data: OverviewData) -> None:
    section_header("Recent runs", "latest activity")
    rows = []
    for item in data.recent_runs:
        status = str(item.get("status") or "UNKNOWN")
        rows.append(
            {
                "Run": item.get("run_name") or short_id(str(item.get("run_id") or "")),
                "Run ID": short_id(str(item.get("run_id") or ""), keep=12),
                "Experiment": short_id(str(item.get("experiment_id") or ""), keep=8),
                "Status": status,
                "Started": format_timestamp(item.get("start_time")),
            }
        )
    data_table(
        rows,
        columns=["Run", "Run ID", "Experiment", "Status", "Started"],
        empty_title="No runs yet",
        empty_message="Start runs via the API to see activity here.",
    )


def _render_status_chart(data: OverviewData) -> None:
    section_header("Run status distribution", "share of loaded runs")
    dist = data.run_status_distribution
    if not dist:
        empty_state(
            "No run statuses",
            "Distribution appears once run search returns data.",
        )
        return

    labels = list(dist.keys())
    values = [dist[k] for k in labels]
    colors = [
        COLORS["success"]
        if label.upper() == "FINISHED"
        else COLORS["info"]
        if label.upper() == "RUNNING"
        else COLORS["danger"]
        if label.upper() == "FAILED"
        else COLORS["text_muted"]
        for label in labels
    ]

    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.62,
                marker={"colors": colors, "line": {"color": COLORS["bg_surface"], "width": 2}},
                textinfo="label+percent",
                insidetextorientation="radial",
            )
        ]
    )
    layout: dict[str, Any] = {
        **PLOTLY_LAYOUT,
        "height": 320,
        "showlegend": True,
    }
    fig.update_layout(**layout)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
