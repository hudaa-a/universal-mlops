"""Experiments page — foundation placeholder only."""

from __future__ import annotations

from views._placeholders import render_placeholder


def render() -> None:
    render_placeholder(
        "Experiments",
        "Organize tracking workspaces and compare experiment lineages.",
        feature="Experiments",
    )
