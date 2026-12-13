"""Experiments page — list, search, create and open runs via FastAPI."""

from __future__ import annotations

import streamlit as st

from components.badges import badge_html
from components.header import control_header_meta, page_header, preview_banner
from components.layout import bordered_panel, html_table, panel_header
from components.sections import section_header
from components.states import empty_state, error_state
from config import get_settings
from services.api_client import ApiClient, ApiError
from services.experiments import (
    Experiment,
    create_experiment,
    experiments_as_table_rows,
    filter_experiments_by_name,
    get_experiment,
    list_experiments,
)
from utils.formatting import format_timestamp, short_id
from utils.session import navigate_to_runs_for_experiment


def render() -> None:
    settings = get_settings()
    page_header(
        "Experiments",
        "Experiment tracking — create workspaces, inspect lifecycle, open runs.",
        right_html=control_header_meta(
            preview=settings.preview_mode,
            api_base_url=settings.api_base_url,
        ),
    )

    if "experiments_refresh" not in st.session_state:
        st.session_state.experiments_refresh = 0
    if "experiments_selected_id" not in st.session_state:
        st.session_state.experiments_selected_id = None
    _consume_flash()

    if settings.preview_mode:
        preview_banner(
            "Experiments require a live API — preview fixtures are not used here."
        )
        empty_state(
            "Preview mode",
            "Disable FRONTEND_PREVIEW_MODE to load experiments from FastAPI.",
        )
        return

    client = ApiClient(settings)
    _render_create_section(client)
    _render_inventory_section(client)


def _bump_refresh() -> None:
    st.session_state.experiments_refresh = int(
        st.session_state.get("experiments_refresh", 0)
    ) + 1


def _flash(kind: str, message: str) -> None:
    st.session_state.experiments_flash = (kind, message)


def _consume_flash() -> None:
    flash = st.session_state.pop("experiments_flash", None)
    if not isinstance(flash, tuple) or len(flash) != 2:
        return
    kind, message = flash
    if kind == "success":
        st.success(message)
    elif kind == "error":
        st.error(message)
    else:
        st.info(message)


def _render_create_section(client: ApiClient) -> None:
    section_header("Create experiment", "POST /api/v1/experiments")
    with st.form("experiment_create_form", clear_on_submit=True):
        cols = st.columns(3)
        with cols[0]:
            name = st.text_input(
                "Experiment name",
                placeholder="e.g. e2e_model_registry_demo",
                help="Required. Must be unique in MLflow.",
            )
        with cols[1]:
            artifact_location = st.text_input(
                "Artifact location (optional)",
                placeholder="Leave empty for the Tracking Server default",
            )
        with cols[2]:
            tags_raw = st.text_input(
                "Tags (optional)",
                placeholder="key1=value1, key2=value2",
                help="Comma-separated key=value pairs.",
            )
        submitted = st.form_submit_button("Create experiment", type="primary")

    if not submitted:
        return

    if not name or not name.strip():
        st.error("Experiment name is required.")
        return

    try:
        tags = _parse_tags(tags_raw)
        with st.spinner("Creating experiment…"):
            experiment_id = create_experiment(
                client,
                name=name,
                artifact_location=artifact_location.strip() or None,
                tags=tags or None,
            )
    except ApiError as exc:
        st.error(exc.message)
        return
    except ValueError as exc:
        st.error(str(exc))
        return

    st.session_state.experiments_selected_id = experiment_id
    _flash(
        "success",
        f"Experiment « {name.strip()} » created (id={experiment_id}).",
    )
    _bump_refresh()
    st.rerun()


def _render_inventory_section(client: ApiClient) -> None:
    section_header("Experiments inventory", "GET /api/v1/experiments")

    controls = st.columns([3, 2, 1])
    with controls[0]:
        search = st.text_input(
            "Search name or ID",
            placeholder="Filter loaded experiments…",
            key="experiments_search_query",
        )
    with controls[1]:
        st.caption(
            f"API · {client.base_url} · refresh "
            f"#{st.session_state.experiments_refresh}"
        )
    with controls[2]:
        if st.button("Refresh", use_container_width=True, key="experiments_refresh_btn"):
            _bump_refresh()
            st.rerun()

    _ = st.session_state.experiments_refresh

    try:
        with st.spinner("Loading experiments…"):
            items = list_experiments(client, max_results=1000)
    except ApiError as exc:
        error_state("API unavailable", exc.message)
        empty_state(
            "Cannot load experiments",
            "Start FastAPI and MLflow, then refresh.",
        )
        return

    filtered = filter_experiments_by_name(items, search)
    if not items:
        empty_state(
            "No experiments yet",
            "Create an experiment above to start tracking runs.",
        )
        return

    if not filtered:
        empty_state(
            "No matching experiments",
            "Try a different search query or clear the filter.",
        )
        return

    rows = experiments_as_table_rows(filtered)
    display_rows = [
        {
            "Name": row["name"],
            "Lifecycle": row["lifecycle_stage"],
            "ID": short_id(str(row["experiment_id"]), keep=12),
            "Tags": row["tags_count"],
            "Created": format_timestamp(row["creation_time"]),
            "Updated": format_timestamp(row["last_update_time"]),
        }
        for row in rows
    ]
    inventory, detail = st.columns((1.3, 1), gap="medium")
    with inventory:
        with bordered_panel():
            panel_header("Experiment inventory", f"{len(filtered)} of {len(items)}")
            html_table(
                [
                    {
                        "Name": row["Name"],
                        "Lifecycle": badge_html(str(row["Lifecycle"])),
                        "ID": row["ID"],
                        "Created": row["Created"],
                    }
                    for row in display_rows
                ],
                ["Name", "Lifecycle", "ID", "Created"],
                mono_columns=["ID", "Created"],
                html_columns=["Lifecycle"],
            )

    options = {
        f"{item.name} · {short_id(item.experiment_id, keep=12)}": item
        for item in filtered
    }
    labels = list(options.keys())
    default_index = 0
    selected_id = st.session_state.get("experiments_selected_id")
    if selected_id:
        for idx, item in enumerate(filtered):
            if item.experiment_id == selected_id:
                default_index = idx
                break

    with detail:
        choice = st.selectbox(
            "Experiment details",
            options=labels,
            index=default_index,
            key="experiments_detail_choice",
        )
        selected = options[choice]
        st.session_state.experiments_selected_id = selected.experiment_id
        _render_experiment_detail(selected, client=client)


def _render_experiment_detail(
    experiment: Experiment,
    *,
    client: ApiClient,
) -> None:
    section_header("Experiment details", experiment.experiment_id)
    stage = experiment.lifecycle_stage or "unknown"
    status_html = badge_html(stage)

    # Refresh detail from API when possible.
    detail = experiment
    try:
        detail = get_experiment(client, experiment.experiment_id)
    except ApiError:
        pass

    tags_html = (
        ", ".join(f"{k}={v}" for k, v in sorted(detail.tags.items()))
        if detail.tags
        else "—"
    )
    st.markdown(
        f"""
        <div class="umo-detail-panel">
          <div class="umo-service-card-row">
            <div>
              <div class="umo-service-card-title">{detail.name}</div>
              <div class="umo-mono" style="margin-top:0.2rem">{detail.experiment_id}</div>
            </div>
            {status_html}
          </div>
          <div class="umo-detail-grid">
            <div><div class="umo-detail-label">Lifecycle</div>{detail.lifecycle_stage or "—"}</div>
            <div><div class="umo-detail-label">Artifact location</div><span class="umo-mono">{detail.artifact_location or "—"}</span></div>
            <div><div class="umo-detail-label">Created</div>{format_timestamp(detail.creation_time)}</div>
            <div><div class="umo-detail-label">Updated</div>{format_timestamp(detail.last_update_time)}</div>
            <div style="grid-column:1 / -1"><div class="umo-detail-label">Tags</div>{tags_html}</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.button(
        "View runs for this experiment",
        type="primary",
        use_container_width=True,
        key=f"experiments_view_runs_{detail.experiment_id}",
    ):
        navigate_to_runs_for_experiment(detail.experiment_id)
        st.rerun()


def _parse_tags(raw: str | None) -> dict[str, str]:
    if raw is None or not str(raw).strip():
        return {}
    tags: dict[str, str] = {}
    for part in str(raw).split(","):
        piece = part.strip()
        if not piece:
            continue
        if "=" not in piece:
            raise ValueError(
                f"Invalid tag « {piece} ». Use key=value pairs."
            )
        key, value = piece.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key or not value:
            raise ValueError(
                f"Invalid tag « {piece} ». Both key and value are required."
            )
        tags[key] = value
    return tags
