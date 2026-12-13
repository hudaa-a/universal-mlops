"""Application sidebar with brand and active navigation."""

from __future__ import annotations

import streamlit as st

from config import NAV_ITEMS, get_settings
from utils.session import get_current_page, set_current_page


_ICON_PREFIX = {
    "overview": "▣",
    "datasets": "▦",
    "experiments": "◈",
    "runs": "▶",
    "registry": "⬡",
    "system_status": "◉",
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
              <div class="umo-brand-text">
                <div class="umo-brand-title">{settings.app_name}</div>
                <div class="umo-brand-subtitle">Control Plane</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown('<div class="umo-nav-hint">Navigate</div>', unsafe_allow_html=True)

        for item in NAV_ITEMS:
            key = item["key"]
            label = item["label"]
            icon = _ICON_PREFIX.get(key, "•")
            is_active = key == current
            button_label = f"{icon}  {label}"
            clicked = st.button(
                button_label,
                key=f"nav_{key}",
                use_container_width=True,
                type="primary" if is_active else "secondary",
            )
            if clicked and key != current:
                set_current_page(key)
                st.rerun()

        st.markdown("---")
        api_host = settings.api_base_url.replace("https://", "").replace("http://", "")
        mode = "Preview fixtures" if settings.preview_mode else "Live API"
        st.caption(f"{mode}\n`{api_host}`")

    return get_current_page()
