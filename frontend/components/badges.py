"""Status badges."""

from __future__ import annotations

import streamlit as st

_VARIANT = {
    "ok": "success",
    "healthy": "success",
    "ready": "success",
    "finished": "success",
    "completed": "success",
    "success": "success",
    "running": "info",
    "active": "accent",
    "pending": "warning",
    "warning": "warning",
    "degraded": "warning",
    "failed": "danger",
    "unavailable": "danger",
    "error": "danger",
    "killed": "neutral",
    "unknown": "neutral",
}


def badge_html(label: str, *, variant: str | None = None) -> str:
    """Return HTML for a status badge."""
    key = (variant or label).strip().lower()
    css = _VARIANT.get(key, "neutral")
    return (
        f'<span class="umo-badge umo-badge-{css}">'
        f'<span class="umo-badge-dot"></span>{label}</span>'
    )


def status_badge(label: str, *, variant: str | None = None) -> None:
    """Render a status badge inline."""
    st.markdown(badge_html(label, variant=variant), unsafe_allow_html=True)


def status_row(items: list[tuple[str, str]]) -> None:
    """Render a horizontal row of labelled badges.

    Each item is ``(service_name, status_label)``.
    """
    chips = []
    for name, status in items:
        chips.append(
            '<span class="umo-status-item">'
            f'<span class="umo-status-item-label">{name}</span>'
            f"{badge_html(status)}"
            "</span>"
        )
    st.markdown(
        f'<div class="umo-status-row">{"".join(chips)}</div>',
        unsafe_allow_html=True,
    )
