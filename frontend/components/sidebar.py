"""Application sidebar with brand and active navigation."""

from __future__ import annotations

import streamlit as st

from config import NAV_ITEMS, get_settings
from utils.session import get_current_page, set_current_page

_NAV_MARK = {
    "overview": "⌂",
    "datasets": "▤",
    "experiments": "⚗",
    "runs": "▷",
    "registry": "▣",
    "system_status": "⌁",
}


def render_sidebar() -> str:
    """Render sidebar navigation and return the selected page key."""
    settings = get_settings()
    current = get_current_page()

    with st.sidebar:
        st.markdown(
            f"""
            <div class="umo-brand">
              <div class="umo-brand-mark">UM</div>
              <div>
                <div class="umo-brand-title">{settings.app_name}</div>
                <div class="umo-brand-subtitle">MLOps Control Plane</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="umo-nav-hint">Workspace</div>',
            unsafe_allow_html=True,
        )

        for item in NAV_ITEMS:
            key = item["key"]
            label = item["label"]
            mark = _NAV_MARK.get(key, "·")
            is_active = key == current
            clicked = st.button(
                f"{mark}  {label}",
                key=f"nav_{key}",
                use_container_width=True,
                type="primary" if is_active else "secondary",
            )
            if clicked and key != current:
                set_current_page(key)
                st.rerun()

    return get_current_page()
