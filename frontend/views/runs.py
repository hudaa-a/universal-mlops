"""Runs page — foundation placeholder only."""

from __future__ import annotations

from views._placeholders import render_placeholder


def render() -> None:
    render_placeholder(
        "Runs",
        "Inspect run status, parameters, metrics and tags.",
        feature="Runs",
    )
