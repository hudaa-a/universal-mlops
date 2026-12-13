"""Page header and welcome banner."""

from __future__ import annotations

import streamlit as st


def page_header(title: str, subtitle: str | None = None, *, right_html: str = "") -> None:
    """Render a consistent page title block."""
    subtitle_html = f"<p>{subtitle}</p>" if subtitle else ""
    st.markdown(
        f"""
        <div class="umo-page-header">
          <div class="umo-page-header-main">
            <h1>{title}</h1>
            {subtitle_html}
          </div>
          <div>{right_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def welcome_banner(title: str, body: str) -> None:
    """Hero-style welcome strip for the Overview page."""
    st.markdown(
        f"""
        <div class="umo-welcome">
          <h2>{title}</h2>
          <p>{body}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def preview_banner(label: str) -> None:
    """Explicit warning that displayed numbers are preview fixtures."""
    st.markdown(
        f"""
        <div class="umo-preview-banner">
          <strong>Preview mode</strong> — {label}
        </div>
        """,
        unsafe_allow_html=True,
    )
