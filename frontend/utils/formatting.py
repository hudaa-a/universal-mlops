"""Display formatting helpers."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any


def format_count(value: int | None) -> str:
    if value is None:
        return "—"
    return f"{value:,}"


def format_timestamp(value: Any) -> str:
    """Best-effort human timestamp for API / preview values."""
    if value is None or value == "":
        return "—"
    if isinstance(value, (int, float)):
        # MLflow often uses milliseconds.
        ts = float(value)
        if ts > 1e12:
            ts /= 1000.0
        try:
            dt = datetime.fromtimestamp(ts, tz=timezone.utc)
            return dt.strftime("%Y-%m-%d %H:%M UTC")
        except (OverflowError, OSError, ValueError):
            return str(value)
    text = str(value)
    if "T" in text:
        return text.replace("T", " ").replace("+00:00", " UTC")[:19] + " UTC"
    return text


def short_id(value: str | None, keep: int = 8) -> str:
    if not value:
        return "—"
    if len(value) <= keep:
        return value
    return f"{value[:keep]}…"
