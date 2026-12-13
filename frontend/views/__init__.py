"""Page renderers registered by the app shell.

Named ``views`` (not Streamlit's reserved ``pages/``) so custom sidebar
navigation stays the single source of truth.
"""

from __future__ import annotations

from collections.abc import Callable

from views import datasets, experiments, overview, registry, runs, system_status

PAGE_RENDERERS: dict[str, Callable[[], None]] = {
    "overview": overview.render,
    "datasets": datasets.render,
    "experiments": experiments.render,
    "runs": runs.render,
    "registry": registry.render,
    "system_status": system_status.render,
}
