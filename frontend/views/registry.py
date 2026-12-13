"""Model Registry page — foundation placeholder only."""

from __future__ import annotations

from views._placeholders import render_placeholder


def render() -> None:
    render_placeholder(
        "Model Registry",
        "Manage registered models, versions and aliases.",
        feature="Model Registry",
    )
