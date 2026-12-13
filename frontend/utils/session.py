"""Session-state helpers for navigation."""

from __future__ import annotations

import streamlit as st

from config import NAV_ITEMS

DEFAULT_PAGE = "overview"
VALID_PAGES = {item["key"] for item in NAV_ITEMS}


def init_session_state() -> None:
    """Ensure required session keys exist."""
    if "current_page" not in st.session_state:
        st.session_state.current_page = DEFAULT_PAGE
    if st.session_state.current_page not in VALID_PAGES:
        st.session_state.current_page = DEFAULT_PAGE


def get_current_page() -> str:
    init_session_state()
    return str(st.session_state.current_page)


def set_current_page(page_key: str) -> None:
    if page_key in VALID_PAGES:
        st.session_state.current_page = page_key
