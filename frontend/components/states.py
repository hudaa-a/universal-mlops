"""Empty, loading and error state blocks."""

from __future__ import annotations

import streamlit as st


def empty_state(
    title: str = "No data yet",
    message: str = "Nothing to display for this view.",
) -> None:
    st.markdown(
        f"""
        <div class="umo-state">
          <h4>{title}</h4>
          <p>{message}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def error_state(
    title: str = "Something went wrong",
    message: str = "Unable to load this section.",
) -> None:
    st.markdown(
        f"""
        <div class="umo-state umo-state-error">
          <h4>{title}</h4>
          <p>{message}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def loading_state(message: str = "Loading…") -> None:
    """Show a lightweight loading placeholder (caller may also use st.spinner)."""
    st.markdown(
        f"""
        <div class="umo-state umo-state-loading">
          <h4>Loading</h4>
          <p>{message}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
