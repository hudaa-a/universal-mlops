"""Layout primitives: bordered panels and compact HTML tables."""

from __future__ import annotations

from html import escape
from typing import Any, Sequence

import streamlit as st

from components.states import empty_state


def panel_header(title: str, meta: str | None = None) -> None:
    """Title row used inside a bordered Streamlit container."""
    right = f"<span>{escape(meta)}</span>" if meta else "<span></span>"
    st.markdown(
        f'<div class="umo-panel-head"><h3>{escape(title)}</h3>{right}</div>',
        unsafe_allow_html=True,
    )


def bordered_panel():
    """Streamlit container restyled as a control-center panel."""
    return st.container(border=True)


def html_table(
    rows: Sequence[dict[str, Any]],
    columns: Sequence[str],
    *,
    mono_columns: Sequence[str] | None = None,
    html_columns: Sequence[str] | None = None,
    empty_title: str = "No rows",
    empty_message: str = "There is nothing to show yet.",
) -> None:
    """Compact HTML table for dense inventory (IDs stay monospace)."""
    if not rows:
        empty_state(empty_title, empty_message)
        return
    mono = {col.lower() for col in (mono_columns or [])}
    raw_html = {col.lower() for col in (html_columns or ["status"])}
    head = "".join(f"<th>{escape(col)}</th>" for col in columns)
    body_parts: list[str] = []
    for row in rows:
        cells: list[str] = []
        for col in columns:
            raw = row.get(col, "—")
            text = "—" if raw is None else str(raw)
            cell = text if col.lower() in raw_html else escape(text)
            klass = ' class="umo-mono"' if col.lower() in mono else ""
            cells.append(f"<td{klass}>{cell}</td>")
        body_parts.append(f"<tr>{''.join(cells)}</tr>")
    st.markdown(
        f'<table class="umo-table"><thead><tr>{head}</tr></thead>'
        f"<tbody>{''.join(body_parts)}</tbody></table>",
        unsafe_allow_html=True,
    )
