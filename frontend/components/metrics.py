"""KPI indicator row matching the control-center layout."""

from __future__ import annotations

from html import escape
from typing import Sequence

import streamlit as st

from utils.formatting import format_count

_ICONS = {
    "datasets": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.8"><ellipse cx="12" cy="6" rx="7" ry="3"/>'
        '<path d="M5 6v6c0 1.7 3.1 3 7 3s7-1.3 7-3V6"/>'
        '<path d="M5 12v6c0 1.7 3.1 3 7 3s7-1.3 7-3v-6"/></svg>'
    ),
    "experiments": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.8"><path d="M9 3h6"/><path d="M10 3v6L6 17a4 4 0 0 0 3.5 6h5A4 4 0 0 0 18 17l-4-8V3"/>'
        '<path d="M8.5 14h7"/></svg>'
    ),
    "runs": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.8"><polygon points="8,5 19,12 8,19"/></svg>'
    ),
    "registered models": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.8"><rect x="4" y="4" width="16" height="16" rx="2"/>'
        '<path d="M4 10h16M10 4v16"/></svg>'
    ),
    "models": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.8"><rect x="4" y="4" width="16" height="16" rx="2"/>'
        '<path d="M4 10h16M10 4v16"/></svg>'
    ),
}


def metric_cards(
    items: Sequence[tuple[str, int | None, str | None]],
) -> None:
    """Render KPI indicators.

    Each item is ``(label, value, hint)``.
    Trends are omitted unless the caller supplies a historical hint string;
    values themselves are never fabricated.
    """
    cards: list[str] = []
    for label, value, hint in items:
        icon = _ICONS.get(str(label).lower(), "")
        icon_html = f'<span class="umo-metric-icon">{icon}</span>' if icon else ""
        hint_html = (
            f'<div class="umo-metric-hint">{escape(str(hint))}</div>' if hint else ""
        )
        cards.append(
            '<div class="umo-metric-card">'
            '<div class="umo-metric-top">'
            f"{icon_html}"
            f'<div class="umo-metric-label">{escape(str(label))}</div>'
            "</div>"
            f'<div class="umo-metric-value">{escape(format_count(value))}</div>'
            f"{hint_html}"
            "</div>"
        )
    st.markdown(
        f'<div class="umo-metric-grid">{"".join(cards)}</div>',
        unsafe_allow_html=True,
    )
