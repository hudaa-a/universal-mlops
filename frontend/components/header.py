"""Page header and mode banners."""

from __future__ import annotations

from html import escape

import streamlit as st

from components.badges import badge_html


def page_header(
    title: str,
    subtitle: str | None = None,
    *,
    right_html: str = "",
) -> None:
    """Render a consistent page title block."""
    subtitle_html = f"<p>{subtitle}</p>" if subtitle else ""
    st.markdown(
        f"""
        <div class="umo-page-header">
          <div class="umo-page-header-main">
            <h1>{title}</h1>
            {subtitle_html}
          </div>
          <div class="umo-page-header-meta">{right_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def control_header_meta(
    *,
    preview: bool,
    api_base_url: str,
    last_check: str | None = None,
) -> str:
    """Compact Live/Preview + API host chips for page headers."""
    badge = badge_html(
        "Preview" if preview else "Live",
        variant="warning" if preview else "success",
    )
    host = escape(api_base_url.replace("https://", "").replace("http://", ""))
    last = escape(last_check) if last_check else "—"
    return (
        f"{badge}"
        f'<span class="umo-header-chip">API: <span class="umo-mono">{host}</span></span>'
        f'<span class="umo-header-chip">Last update: <span class="umo-mono">{last}</span></span>'
    )


def welcome_banner(title: str, body: str) -> None:
    """Kept for compatibility; Overview no longer uses a hero banner."""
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
