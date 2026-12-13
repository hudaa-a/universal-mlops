"""System Status page — API health / readiness foundation."""

from __future__ import annotations

import streamlit as st

from components.badges import badge_html, status_row
from components.header import page_header, preview_banner
from components.sections import section_header
from components.states import empty_state, error_state
from config import get_settings
from services.api_client import ApiClient
from services.health import fetch_infra_status
from services.mock_data import PREVIEW_LABEL


def render() -> None:
    settings = get_settings()
    page_header(
        "System Status",
        "Liveness and readiness of the Universal MLOps control plane.",
    )

    if settings.preview_mode:
        preview_banner(PREVIEW_LABEL)
        section_header("Dependency matrix", "preview fixtures")
        status_row(
            [
                ("API", "ok"),
                ("PostgreSQL", "ok"),
                ("MinIO", "ok"),
                ("MLflow", "ok"),
            ]
        )
        st.markdown(
            f"""
            <div class="umo-card">
              <p style="margin:0;color:#9AA8C7">
                Preview mode is enabled. These statuses are fixtures, not live probes.
                Set <code>FRONTEND_PREVIEW_MODE=false</code> to query
                <code>{settings.api_base_url}/api/v1/health</code> and
                <code>/api/v1/ready</code>.
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    client = ApiClient(settings)
    with st.spinner("Probing API health…"):
        infra = fetch_infra_status(client)

    section_header("API endpoint", settings.api_base_url)
    st.markdown(
        f"""
        <div class="umo-card">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:1rem">
            <div>
              <div style="color:#6B7A99;font-size:0.75rem;text-transform:uppercase;letter-spacing:0.06em">
                Liveness · GET /api/v1/health
              </div>
              <div style="margin-top:0.35rem;font-weight:650">API process</div>
            </div>
            {badge_html(infra.api)}
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    section_header("Readiness · GET /api/v1/ready", "dependency checks")
    if infra.api != "ok":
        error_state(
            "API unreachable",
            infra.error
            or "Cannot probe readiness until the FastAPI process responds.",
        )
        empty_state(
            "Infrastructure offline from UI perspective",
            "Start Docker services and uvicorn, then refresh this page.",
        )
        return

    status_row(
        [
            ("PostgreSQL", infra.postgres),
            ("MinIO", infra.minio),
            ("MLflow", infra.mlflow),
        ]
    )

    st.markdown(
        f"""
        <div class="umo-card">
          <p style="margin:0 0 0.5rem;color:#9AA8C7">
            Overall: {"all dependencies OK" if infra.overall_ok else "one or more dependencies unavailable"}.
          </p>
          <p style="margin:0;color:#6B7A99;font-size:0.8rem;font-family:JetBrains Mono, monospace">
            source={infra.source}
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if infra.error:
        st.caption(infra.error)
