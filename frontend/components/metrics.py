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
    cards = []
    for label, value, hint in items:
        hint_html = f'<div class="umo-metric-hint">{hint}</div>' if hint else ""
        cards.append(
            f"""
            <div class="umo-metric-card">
              <div class="umo-metric-label">{label}</div>
              <div class="umo-metric-value">{format_count(value)}</div>
              {hint_html}
            </div>
            """
        )
    st.markdown(
        f'<div class="umo-metric-grid">{"".join(cards)}</div>',
        unsafe_allow_html=True,
    )
