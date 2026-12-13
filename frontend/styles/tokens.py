"""Design tokens — black / cyan MLOps control center."""

from __future__ import annotations

COLORS = {
    "bg_base": "#050505",
    "bg_deep": "#050505",
    "bg_sidebar": "#080808",
    "bg_surface": "#111111",
    "bg_elevated": "#161616",
    "bg_hover": "#1A1A1A",
    "border": "#262626",
    "border_subtle": "#262626",
    "border_strong": "#3A3A3A",
    "text_primary": "#F5F5F5",
    "text_secondary": "#A3A3A3",
    "text_muted": "#A3A3A3",
    "accent": "#22D3EE",
    "accent_soft": "rgba(34, 211, 238, 0.12)",
    "accent_strong": "#67E8F9",
    "accent_deep": "#0891B2",
    "success": "#22C55E",
    "success_soft": "rgba(34, 197, 94, 0.12)",
    "warning": "#F59E0B",
    "warning_soft": "rgba(245, 158, 11, 0.12)",
    "danger": "#EF4444",
    "danger_soft": "rgba(239, 68, 68, 0.12)",
    "info": "#38BDF8",
    "info_soft": "rgba(56, 189, 248, 0.12)",
    "chart_1": "#22D3EE",
    "chart_2": "#38BDF8",
    "chart_3": "#22C55E",
    "chart_4": "#F59E0B",
    "chart_5": "#737373",
}

SPACING = {
    "xs": "0.25rem",
    "sm": "0.5rem",
    "md": "0.75rem",
    "lg": "1rem",
    "xl": "1.5rem",
}

RADIUS = {
    "sm": "8px",
    "md": "10px",
    "lg": "12px",
    "pill": "999px",
}

SHADOWS = {
    "card": "none",
    "elevated": "none",
    "inset_accent": "inset 2px 0 0 #22D3EE",
}

PLOTLY_LAYOUT = {
    "paper_bgcolor": "#111111",
    "plot_bgcolor": "#111111",
    "font": {
        "family": "Inter, Segoe UI, sans-serif",
        "color": COLORS["text_secondary"],
        "size": 11,
    },
    "margin": {"l": 48, "r": 16, "t": 28, "b": 40},
    "legend": {
        "orientation": "h",
        "yanchor": "bottom",
        "y": 1.02,
        "xanchor": "right",
        "x": 1,
        "font": {"size": 10, "color": COLORS["text_secondary"]},
        "bgcolor": "rgba(0,0,0,0)",
    },
    "hoverlabel": {
        "bgcolor": COLORS["bg_elevated"],
        "bordercolor": COLORS["border"],
        "font": {"family": "Inter, sans-serif", "color": COLORS["text_primary"]},
    },
    "xaxis": {
        "gridcolor": "#1F1F1F",
        "zerolinecolor": COLORS["border"],
        "linecolor": COLORS["border"],
        "tickfont": {"color": COLORS["text_secondary"], "size": 10},
        "title": {"font": {"color": COLORS["text_secondary"], "size": 11}},
    },
    "yaxis": {
        "gridcolor": "#1F1F1F",
        "zerolinecolor": COLORS["border"],
        "linecolor": COLORS["border"],
        "tickfont": {"color": COLORS["text_secondary"], "size": 10},
        "title": {"font": {"color": COLORS["text_secondary"], "size": 11}},
    },
}
