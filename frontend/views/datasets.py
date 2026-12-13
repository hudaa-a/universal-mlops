"""Datasets page — foundation placeholder only."""

from __future__ import annotations

from views._placeholders import render_placeholder


def render() -> None:
    render_placeholder(
        "Datasets",
        "Register, verify and browse dataset metadata.",
        feature="Datasets",
    )
