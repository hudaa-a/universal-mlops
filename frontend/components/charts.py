"""Plotly theme helpers for analytical charts."""

from __future__ import annotations

from typing import Any

from styles.tokens import PLOTLY_LAYOUT


def plotly_base_layout(**overrides: Any) -> dict[str, Any]:
    """Merge shared Plotly layout with page-specific overrides."""
    layout: dict[str, Any] = {
        **PLOTLY_LAYOUT,
        "height": 300,
        "showlegend": False,
    }
    layout.update(overrides)
    return layout