"""Section headers."""

from __future__ import annotations

import streamlit as st


def section_header(title: str, subtitle: str | None = None) -> None:
    """Consistent section title above cards/tables/charts."""
    right = f"<span>{subtitle}</span>" if subtitle else "<span></span>"
    st.markdown(
        f"""
        <div class="umo-section-header">
          <h3>{title}</h3>
          {right}
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_divider() -> None:
    """Subtle horizontal rule between major page blocks."""
    st.markdown('<hr class="umo-section-divider" />', unsafe_allow_html=True)
