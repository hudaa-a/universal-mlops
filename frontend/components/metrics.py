"""Metric card grid."""

from __future__ import annotations

from typing import Sequence

import streamlit as st

from utils.formatting import format_count


def metric_cards(
    items: Sequence[tuple[str, int | None, str | None]],
) -> None:
    """Render metric cards.

    Each item is ``(label, value, hint)``.
    """
    # Keep HTML compact: Streamlit markdown can break multi-line HTML blocks.
    cards: list[str] = []
    for label, value, hint in items:
        safe_label = str(label)
        safe_value = format_count(value)
        hint_html = (
            f'<div class="umo-metric-hint">{hint}</div>' if hint else ""
        )
        cards.append(
            '<div class="umo-metric-card">'
            f'<div class="umo-metric-label">{safe_label}</div>'
            f'<div class="umo-metric-value">{safe_value}</div>'
            f"{hint_html}"
            "</div>"
        )
    st.markdown(
        f'<div class="umo-metric-grid">{"".join(cards)}</div>',
        unsafe_allow_html=True,
    )
