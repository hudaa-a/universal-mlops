"""Shared placeholder page for features owned by other teammates."""

from __future__ import annotations

from components.header import page_header
from components.states import empty_state


def render_placeholder(
    title: str,
    subtitle: str,
    *,
    feature: str,
) -> None:
    page_header(title, subtitle)
    empty_state(
        title=f"{feature} workspace reserved",
        message=(
            "This navigation target is wired and ready. "
            "Business logic for this area will be implemented by another "
            "team member — the foundation only provides layout, design system "
            "and routing."
        ),
    )
