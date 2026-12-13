"""Lightweight data table wrapper."""

from __future__ import annotations

from typing import Any, Sequence

import streamlit as st

from components.states import empty_state


def data_table(
    rows: Sequence[dict[str, Any]],
    *,
    columns: Sequence[str] | None = None,
    empty_title: str = "No rows",
    empty_message: str = "There is nothing to show yet.",
) -> None:
    """Render a dataframe-like table or an empty state."""
    if not rows:
        empty_state(empty_title, empty_message)
        return

    if columns:
        cleaned = []
        for row in rows:
            cleaned.append({col: row.get(col, "—") for col in columns})
        st.dataframe(cleaned, use_container_width=True, hide_index=True)
    else:
        st.dataframe(list(rows), use_container_width=True, hide_index=True)
