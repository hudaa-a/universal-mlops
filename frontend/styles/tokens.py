"""Design tokens for Universal MLOps UI."""

from __future__ import annotations

COLORS = {
    "bg_base": "#0B1220",
    "bg_surface": "#121A2B",
    "bg_elevated": "#1A2438",
    "bg_hover": "#22304A",
    "border": "#2A3A55",
    "border_subtle": "#1E2A40",
    "text_primary": "#E8EEF9",
    "text_secondary": "#9AA8C7",
    "text_muted": "#6B7A99",
    "accent": "#7C6CFF",
    "accent_soft": "rgba(124, 108, 255, 0.16)",
    "accent_strong": "#9B8CFF",
    "success": "#34D399",
    "success_soft": "rgba(52, 211, 153, 0.14)",
    "warning": "#FBBF24",
    "warning_soft": "rgba(251, 191, 36, 0.14)",
    "danger": "#F87171",
    "danger_soft": "rgba(248, 113, 113, 0.14)",
    "info": "#38BDF8",
    "info_soft": "rgba(56, 189, 248, 0.14)",
    "chart_1": "#7C6CFF",
    "chart_2": "#38BDF8",
    "chart_3": "#34D399",
    "chart_4": "#FBBF24",
    "chart_5": "#F472B6",
}

PLOTLY_LAYOUT = {
    "paper_bgcolor": "rgba(0,0,0,0)",
    "plot_bgcolor": "rgba(0,0,0,0)",
    "font": {
        "family": "Manrope, Segoe UI, sans-serif",
        "color": COLORS["text_secondary"],
        "size": 12,
    },
    "margin": {"l": 40, "r": 16, "t": 24, "b": 40},
    "legend": {
        "orientation": "h",
        "yanchor": "bottom",
        "y": 1.02,
        "xanchor": "left",
        "x": 0,
    },
}
