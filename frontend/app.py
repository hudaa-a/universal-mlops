"""Universal MLOps — Streamlit frontend entrypoint.

Launch from the ``frontend/`` directory::

    streamlit run app.py

Or from the repo root::

    streamlit run frontend/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# Ensure local packages resolve when launched from repo root or frontend/.
_FRONTEND_ROOT = Path(__file__).resolve().parent
if str(_FRONTEND_ROOT) not in sys.path:
    sys.path.insert(0, str(_FRONTEND_ROOT))

from components.sidebar import render_sidebar
from config import PAGE_TITLES, get_settings
from styles import inject_theme
from utils.session import init_session_state
from views import PAGE_RENDERERS


def main() -> None:
    settings = get_settings()
    st.set_page_config(
        page_title=f"{settings.app_name}",
        page_icon="◇",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_theme()
    init_session_state()

    page_key = render_sidebar()
    renderer = PAGE_RENDERERS.get(page_key)
    if renderer is None:
        st.error(f"Unknown page: {page_key}")
        return

    st.markdown(
        f"<span style='display:none'>{PAGE_TITLES.get(page_key, page_key)}</span>",
        unsafe_allow_html=True,
    )
    renderer()


if __name__ == "__main__":
    main()
