"""System Status page — live API liveness and infrastructure readiness."""

from __future__ import annotations

from datetime import datetime, timezone
from html import escape

import streamlit as st

from components.badges import badge_html
from components.header import control_header_meta, page_header, preview_banner
from components.sections import section_header
from components.states import empty_state, error_state
from config import get_settings
from services.api_client import ApiClient
from services.health import InfraStatus, fetch_infra_status, overall_readiness
from utils.formatting import format_timestamp

_SESSION_REFRESH = "system_status_refresh_counter"
_SESSION_LAST_CHECK = "system_status_last_check"

_DEP_LABELS = (
    ("PostgreSQL", "postgres", "Relational metadata store"),
    ("MinIO", "minio", "Object storage for artifacts and datasets"),
    ("MLflow", "mlflow", "Experiment tracking and model registry backend"),
)

_OVERALL_COPY = {
    "healthy": "All reported dependencies are reachable.",
    "unhealthy": "At least one dependency reported unavailable.",
    "unknown": "Readiness information is missing or cannot be interpreted.",
}

_STATUS_VARIANT = {
    "ok": "ok",
    "unavailable": "unavailable",
    "unknown": "unknown",
    "healthy": "healthy",
    "unhealthy": "unavailable",
}


def render() -> None:
    settings = get_settings()
    _init_session()

    if settings.preview_mode:
        page_header(
            "System Status",
            "Infrastructure monitoring — API liveness and dependency readiness.",
            right_html=control_header_meta(
                preview=True,
                api_base_url=settings.api_base_url,
            ),
        )
        preview_banner(
            "Live infrastructure probes are disabled in preview mode."
        )
        empty_state(
            "Preview mode — no live health data",
            "System Status does not display fabricated operational statuses. "
            "Set FRONTEND_PREVIEW_MODE=false and start FastAPI to query "
            f"{settings.api_base_url}/api/v1/health and /api/v1/ready.",
        )
        return

    # Touch refresh counter so Streamlit re-executes after bumps.
    _ = st.session_state[_SESSION_REFRESH]

    client = ApiClient(settings)
    with st.spinner("Probing API health and readiness…"):
        infra = fetch_infra_status(client)
    st.session_state[_SESSION_LAST_CHECK] = datetime.now(timezone.utc).isoformat()

    page_header(
        "System Status",
        "Infrastructure monitoring — API liveness and dependency readiness.",
        right_html=control_header_meta(
            preview=False,
            api_base_url=settings.api_base_url,
            last_check=format_timestamp(st.session_state[_SESSION_LAST_CHECK]),
        ),
    )
    toolbar = st.columns([1, 3, 2])
    with toolbar[0]:
        if st.button("Refresh", type="secondary", use_container_width=True):
            _bump_refresh()
            st.rerun()
    with toolbar[2]:
        last_check = st.session_state.get(_SESSION_LAST_CHECK)
        if last_check:
            st.caption(f"Last check (UI): {format_timestamp(last_check)}")
        else:
            st.caption("Last check (UI): —")

    _render_api_health(infra, settings.api_base_url)
    _render_overall(infra)
    _render_dependencies(infra)


def _init_session() -> None:
    if _SESSION_REFRESH not in st.session_state:
        st.session_state[_SESSION_REFRESH] = 0
    if _SESSION_LAST_CHECK not in st.session_state:
        st.session_state[_SESSION_LAST_CHECK] = None


def _bump_refresh() -> None:
    st.session_state[_SESSION_REFRESH] = int(
        st.session_state.get(_SESSION_REFRESH, 0)
    ) + 1


def overall_label(kind: str) -> str:
    """Human label for overall readiness kind."""
    mapping = {
        "healthy": "Healthy",
        "unhealthy": "Unhealthy",
        "unknown": "Unknown",
    }
    return mapping.get(kind, "Unknown")


def dependency_display_status(value: str) -> str:
    """Normalize dependency status for badges."""
    if value == "ok":
        return "ok"
    if value == "unavailable":
        return "unavailable"
    return "unknown"


def service_card_html(
    title: str,
    status: str,
    *,
    endpoint: str | None = None,
    description: str,
) -> str:
    """Build a compact HTML card for one monitored service."""
    if status in ("healthy", "unhealthy", "unknown"):
        label = overall_label(status)
        variant = _STATUS_VARIANT.get(status, "unknown")
    else:
        label = dependency_display_status(status)
        variant = _STATUS_VARIANT.get(label, "unknown")
    badge = badge_html(label, variant=variant)
    endpoint_html = (
        f'<div class="umo-service-card-endpoint">{escape(endpoint)}</div>'
        if endpoint
        else ""
    )
    return (
        '<div class="umo-service-card">'
        '<div class="umo-service-card-row">'
        "<div>"
        f'<div class="umo-service-card-title">{escape(title)}</div>'
        f'<div class="umo-service-card-desc">{escape(description)}</div>'
        f"{endpoint_html}"
        "</div>"
        f"<div>{badge}</div>"
        "</div>"
        "</div>"
    )


def _render_api_health(infra: InfraStatus, api_base_url: str) -> None:
    section_header("API health", "liveness")
    st.markdown(
        service_card_html(
            "API process",
            infra.api,
            endpoint=f"GET {api_base_url}/api/v1/health",
            description=(
                "Liveness check only — confirms the FastAPI process responds. "
                "It does not prove PostgreSQL, MinIO or MLflow are ready."
            ),
        ),
        unsafe_allow_html=True,
    )
    if infra.api != "ok":
        error_state(
            "API unavailable",
            infra.error
            or "Cannot reach the health endpoint. Infrastructure readiness "
            "cannot be confirmed until the API responds.",
        )


def _render_overall(infra: InfraStatus) -> None:
    section_header("Overall readiness", "derived from /ready")
    kind = overall_readiness(infra)
    st.markdown(
        service_card_html(
            overall_label(kind),
            kind,
            endpoint="Derived from postgres · minio · mlflow",
            description=_OVERALL_COPY[kind],
        ),
        unsafe_allow_html=True,
    )


def _render_dependencies(infra: InfraStatus) -> None:
    section_header("Infrastructure readiness", "GET /api/v1/ready")

    if infra.api != "ok":
        empty_state(
            "Dependency probes skipped",
            "Readiness is not queried while the API is unreachable. "
            "Start FastAPI (and Docker services), then refresh.",
        )
        return

    cols = st.columns(3)
    for col, (title, attr, description) in zip(cols, _DEP_LABELS):
        value = getattr(infra, attr)
        with col:
            st.markdown(
                service_card_html(
                    title,
                    value,
                    endpoint=attr,
                    description=description,
                ),
                unsafe_allow_html=True,
            )

    if infra.error and infra.api == "ok":
        st.caption(infra.error)

    raw = infra.raw
    if isinstance(raw, dict) and raw:
        with st.expander("Raw readiness payload", expanded=False):
            st.json(raw)


def preview_shows_fabricated_statuses(rendered_markdown: list[str]) -> bool:
    """Test helper: detect fake all-green preview content in rendered HTML."""
    joined = "\n".join(rendered_markdown).lower()
    if "fabricated" in joined or "preview mode — no live health" in joined:
        return False
    # Legacy fake matrix markers that must not appear.
    fake_markers = (
        "these statuses are fixtures",
        "preview fixtures",
        "dependency matrix",
    )
    return any(marker in joined for marker in fake_markers)
