"""Session-state helpers for navigation."""

from __future__ import annotations

import streamlit as st

from config import NAV_ITEMS

DEFAULT_PAGE = "overview"
VALID_PAGES = {item["key"] for item in NAV_ITEMS}

# Cross-page handoff: Experiments "View runs" → Runs experiment filter.
SELECTED_EXPERIMENT_ID_KEY = "selected_experiment_id"


def init_session_state() -> None:
    """Ensure required session keys exist."""
    if "current_page" not in st.session_state:
        st.session_state.current_page = DEFAULT_PAGE
    if st.session_state.current_page not in VALID_PAGES:
        st.session_state.current_page = DEFAULT_PAGE
    if SELECTED_EXPERIMENT_ID_KEY not in st.session_state:
        st.session_state[SELECTED_EXPERIMENT_ID_KEY] = None


def get_current_page() -> str:
    init_session_state()
    return str(st.session_state.current_page)


def set_current_page(page_key: str) -> None:
    if page_key in VALID_PAGES:
        st.session_state.current_page = page_key


def get_selected_experiment_id() -> str | None:
    init_session_state()
    value = st.session_state.get(SELECTED_EXPERIMENT_ID_KEY)
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def set_selected_experiment_id(experiment_id: str | None) -> None:
    init_session_state()
    if experiment_id is None or not str(experiment_id).strip():
        st.session_state[SELECTED_EXPERIMENT_ID_KEY] = None
    else:
        st.session_state[SELECTED_EXPERIMENT_ID_KEY] = str(experiment_id).strip()


def navigate_to_runs_for_experiment(experiment_id: str) -> None:
    """Store experiment id and switch to the Runs page."""
    set_selected_experiment_id(experiment_id)
    set_current_page("runs")
