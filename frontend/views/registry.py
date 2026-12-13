"""Model Registry page — list, details, versions, aliases and register-from-run."""

from __future__ import annotations

from typing import Any

import streamlit as st

from components.badges import badge_html
from components.header import control_header_meta, page_header, preview_banner
from components.layout import panel_header
from components.metrics import metric_cards
from components.sections import section_header
from components.states import empty_state, error_state
from components.tables import data_table
from config import get_settings
from services.api_client import ApiClient, ApiError
from services.registry import (
    ModelVersion,
    RegisteredModel,
    delete_model_alias,
    filter_registered_models_by_name,
    get_model_alias,
    get_model_version,
    get_registered_model,
    list_model_versions,
    list_registered_models,
    register_logged_model,
    registered_models_as_table_rows,
    set_model_alias,
)
from utils.formatting import format_timestamp, short_id

_SESSION_SELECTED_MODEL = "registry_selected_model"
_SESSION_SELECTED_VERSION = "registry_selected_version"
_SESSION_REFRESH = "registry_refresh_counter"
_SESSION_FLASH = "registry_flash"
_CHAMPION_ALIAS = "champion"


def render() -> None:
    settings = get_settings()
    page_header(
        "Model Registry",
        "Model lifecycle — versions, lineage, aliases, and champion assignment.",
        right_html=control_header_meta(
            preview=settings.preview_mode,
            api_base_url=settings.api_base_url,
        ),
    )
    _init_session()
    _consume_flash()

    if settings.preview_mode:
        preview_banner(
            "Model Registry requires a live API — preview fixtures are not used here."
        )
        empty_state(
            "Preview mode",
            "Disable FRONTEND_PREVIEW_MODE to load registered models from FastAPI.",
        )
        return

    client = ApiClient(settings)
    _render_register_from_run(client)
    _render_inventory(client)


def _init_session() -> None:
    if _SESSION_REFRESH not in st.session_state:
        st.session_state[_SESSION_REFRESH] = 0
    if _SESSION_SELECTED_MODEL not in st.session_state:
        st.session_state[_SESSION_SELECTED_MODEL] = None
    if _SESSION_SELECTED_VERSION not in st.session_state:
        st.session_state[_SESSION_SELECTED_VERSION] = None


def _bump_refresh() -> None:
    st.session_state[_SESSION_REFRESH] = int(
        st.session_state.get(_SESSION_REFRESH, 0)
    ) + 1


def _flash(kind: str, message: str) -> None:
    st.session_state[_SESSION_FLASH] = (kind, message)


def _consume_flash() -> None:
    flash = st.session_state.pop(_SESSION_FLASH, None)
    if not isinstance(flash, tuple) or len(flash) != 2:
        return
    kind, message = flash
    if kind == "success":
        st.success(message)
    elif kind == "error":
        st.error(message)
    else:
        st.info(message)


def compute_registry_stats(
    models: list[RegisteredModel],
    *,
    selected_versions: list[ModelVersion] | None = None,
) -> dict[str, int | None]:
    """Derive overview metrics from API payloads only (no hardcoded counts)."""
    champion = sum(
        1
        for model in models
        if any(alias.lower() == _CHAMPION_ALIAS for alias in model.aliases)
    )
    versions: int | None
    if selected_versions is None:
        versions = None
    else:
        versions = len(selected_versions)
    return {
        "total_models": len(models),
        "champion_models": champion,
        "alias_mappings": sum(len(model.aliases) for model in models),
        "selected_versions": versions,
    }


def format_aliases_map(aliases: dict[str, str]) -> str:
    if not aliases:
        return "—"
    return ", ".join(
        f"{alias}→{version}" for alias, version in sorted(aliases.items())
    )


def parse_tags(raw: str | None) -> dict[str, str]:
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


def validate_register_from_run_form(
    *,
    run_id: str | None,
    registered_model_name: str | None,
) -> tuple[str, str] | str:
    """Return cleaned ``(run_id, model_name)`` or an error message string."""
    cleaned_run = (run_id or "").strip()
    cleaned_name = (registered_model_name or "").strip()
    if not cleaned_run:
        return "Run ID is required."
    if not cleaned_name:
        return "Registered model name is required."
    return cleaned_run, cleaned_name


def models_display_rows(models: list[RegisteredModel]) -> list[dict[str, Any]]:
    """Build table rows including alias mappings (from model objects)."""
    base = registered_models_as_table_rows(models)
    by_name = {item.name: item for item in models}
    rows: list[dict[str, Any]] = []
    for row in base:
        model = by_name.get(str(row["name"]))
        aliases = format_aliases_map(model.aliases if model else {})
        rows.append(
            {
                "Name": row["name"],
                "Description": row["description"],
                "Aliases": aliases,
                "Created": format_timestamp(row["creation_timestamp"]),
                "Updated": format_timestamp(row["last_updated_timestamp"]),
            }
        )
    return rows


def versions_display_rows(versions: list[ModelVersion]) -> list[dict[str, Any]]:
    """Display rows with description taken from ModelVersion objects."""
    return [
        {
            "Version": item.version,
            "Status": item.status or "—",
            "Source": item.source or "—",
            "Run ID": short_id(item.run_id, keep=12) if item.run_id else "—",
            "Description": item.description or "—",
            "Aliases": ", ".join(item.aliases) if item.aliases else "—",
            "Created": format_timestamp(item.creation_timestamp),
        }
        for item in versions
    ]


def _render_register_from_run(client: ApiClient) -> None:
    section_header(
        "Register model from run",
        "POST /api/v1/runs/{run_id}/models/register",
    )
    st.caption(
        "Provide an existing MLflow run ID and the registered model name. "
        "No run IDs are invented by the UI."
    )
    with st.form("registry_register_from_run_form", clear_on_submit=False):
        cols = st.columns(2)
        with cols[0]:
            run_id = st.text_input(
                "Run ID",
                placeholder="Paste a real run_id from the Runs page",
                help="Required.",
            )
            model_name = st.text_input(
                "Registered model name",
                placeholder="e.g. churn-classifier",
                help="Required. Created in the registry if needed by the API.",
            )
            artifact_path = st.text_input(
                "Artifact path",
                value="model",
                help="Defaults to « model ».",
            )
        with cols[1]:
            model_uri = st.text_input(
                "Model URI (optional)",
                placeholder="runs:/<run_id>/model",
            )
            description = st.text_input(
                "Description (optional)",
                placeholder="Short description",
            )
            tags_raw = st.text_input(
                "Tags (optional)",
                placeholder="key1=value1, key2=value2",
            )
        submitted = st.form_submit_button(
            "Register from run",
            type="primary",
        )

    if not submitted:
        return

    validated = validate_register_from_run_form(
        run_id=run_id,
        registered_model_name=model_name,
    )
    if isinstance(validated, str):
        st.error(validated)
        return

    cleaned_run, cleaned_name = validated
    try:
        tags = parse_tags(tags_raw)
        with st.spinner("Registering model from run…"):
            version = register_logged_model(
                client,
                cleaned_run,
                registered_model_name=cleaned_name,
                model_uri=model_uri.strip() or None,
                artifact_path=(artifact_path or "model").strip() or "model",
                tags=tags or None,
                description=description.strip() or None,
            )
    except ApiError as exc:
        st.error(exc.message)
        return
    except ValueError as exc:
        st.error(str(exc))
        return

    st.session_state[_SESSION_SELECTED_MODEL] = version.name
    st.session_state[_SESSION_SELECTED_VERSION] = version.version
    _flash(
        "success",
        f"Registered « {version.name} » version {version.version} "
        f"from run {short_id(cleaned_run, keep=12)}.",
    )
    _bump_refresh()
    st.rerun()


def _render_inventory(client: ApiClient) -> None:
    section_header("Registered models", "GET /api/v1/registered-models")

    controls = st.columns([3, 2, 1])
    with controls[0]:
        search = st.text_input(
            "Search model name",
            placeholder="Filter loaded models…",
            key="registry_search_query",
        )
    with controls[1]:
        st.caption(
            f"API · {client.base_url} · refresh "
            f"#{st.session_state[_SESSION_REFRESH]}"
        )
    with controls[2]:
        if st.button(
            "Refresh",
            use_container_width=True,
            key="registry_refresh_btn",
        ):
            _bump_refresh()
            st.rerun()

    _ = st.session_state[_SESSION_REFRESH]

    try:
        with st.spinner("Loading registered models…"):
            models = list_registered_models(client, max_results=1000)
    except ApiError as exc:
        error_state("API unavailable", exc.message)
        empty_state(
            "Cannot load Model Registry",
            "Start FastAPI and MLflow, then refresh this page.",
        )
        return

    filtered = filter_registered_models_by_name(models, search)

    if not models:
        _render_overview_metrics(
            compute_registry_stats(models, selected_versions=None)
        )
        empty_state(
            "Registry is empty",
            "Register a model from a run above, or create models via the API.",
        )
        return

    if not filtered:
        _render_overview_metrics(
            compute_registry_stats(models, selected_versions=None)
        )
        empty_state(
            "No matching models",
            "Try a different search query or clear the filter.",
        )
        return

    options = {item.name: item for item in filtered}
    labels = list(options.keys())
    selected_name = st.session_state.get(_SESSION_SELECTED_MODEL)
    default_index = 0
    if selected_name:
        for idx, name in enumerate(labels):
            if name == selected_name:
                default_index = idx
                break

    choice = st.selectbox(
        "Selected model",
        options=labels,
        index=default_index,
        key="registry_detail_choice",
    )
    selected = options[choice]
    if st.session_state.get(_SESSION_SELECTED_MODEL) != selected.name:
        st.session_state[_SESSION_SELECTED_VERSION] = None
    st.session_state[_SESSION_SELECTED_MODEL] = selected.name

    selected_versions: list[ModelVersion] | None
    try:
        with st.spinner(f"Loading versions for « {selected.name} »…"):
            selected_versions = list_model_versions(
                client,
                selected.name,
                max_results=1000,
            )
    except ApiError:
        selected_versions = None

    _render_overview_metrics(
        compute_registry_stats(
            models,
            selected_versions=selected_versions,
        )
    )

    inventory, detail = st.columns((1.2, 1.1), gap="medium")
    with inventory:
        panel_header(
            "Registered models",
            f"{len(filtered)} of {len(models)}",
        )
        data_table(
            models_display_rows(filtered),
            columns=["Name", "Description", "Aliases", "Created", "Updated"],
            empty_title="Registry is empty",
            empty_message="No registered models to display.",
        )
        st.caption(f"Showing {len(filtered)} of {len(models)} model(s)")

    with detail:
        _render_model_detail(
            client,
            selected,
            versions=selected_versions,
        )


def _render_overview_metrics(stats: dict[str, int | None]) -> None:
    section_header("Registry overview", "derived from API payloads")
    metric_cards(
        [
            ("Total models", stats["total_models"], "from list endpoint"),
            (
                "With champion alias",
                stats["champion_models"],
                "alias key « champion »",
            ),
            (
                "Alias mappings",
                stats["alias_mappings"],
                "alias→version entries",
            ),
            (
                "Versions (selected)",
                stats["selected_versions"],
                "select a model below"
                if stats["selected_versions"] is None
                else "for selected model",
            ),
        ]
    )


def _render_model_detail(
    client: ApiClient,
    listed: RegisteredModel,
    *,
    versions: list[ModelVersion] | None,
) -> None:
    section_header("Model details", listed.name)

    try:
        with st.spinner("Refreshing model details…"):
            detail = get_registered_model(client, listed.name)
    except ApiError as exc:
        error_state("Could not load model details", exc.message)
        detail = listed

    tags_html = (
        ", ".join(f"{k}={v}" for k, v in sorted(detail.tags.items()))
        if detail.tags
        else "—"
    )
    aliases_html = format_aliases_map(detail.aliases)
    champion = badge_html("champion", variant="success") if any(
        alias.lower() == _CHAMPION_ALIAS for alias in detail.aliases
    ) else ""
    st.markdown(
        f"""
        <div class="umo-detail-panel">
          <div class="umo-service-card-row">
            <div>
              <div class="umo-service-card-title">{detail.name}</div>
              <div class="umo-service-card-desc">{detail.description or "No description"}</div>
            </div>
            <div>{badge_html("registered", variant="accent")} {champion}</div>
          </div>
          <div class="umo-detail-grid">
            <div><div class="umo-detail-label">Created</div>
              <span class="umo-mono">{format_timestamp(detail.creation_timestamp)}</span></div>
            <div><div class="umo-detail-label">Updated</div>
              <span class="umo-mono">{format_timestamp(detail.last_updated_timestamp)}</span></div>
            <div style="grid-column:1 / -1"><div class="umo-detail-label">Aliases</div>{aliases_html}</div>
            <div style="grid-column:1 / -1"><div class="umo-detail-label">Tags</div>{tags_html}</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    _render_versions_section(client, detail, versions=versions)
    _render_alias_management(client, detail, versions=versions)


def _render_versions_section(
    client: ApiClient,
    model: RegisteredModel,
    *,
    versions: list[ModelVersion] | None,
) -> None:
    section_header(
        "Model versions",
        f"GET /api/v1/registered-models/{model.name}/versions",
    )
    if versions is None:
        try:
            with st.spinner("Loading versions…"):
                versions = list_model_versions(
                    client,
                    model.name,
                    max_results=1000,
                )
        except ApiError as exc:
            error_state("Could not load versions", exc.message)
            return

    if not versions:
        empty_state(
            "No versions yet",
            "Register a model from a run, or create a version via the API "
            "(source must be a runs:/ URI).",
        )
        return

    data_table(
        versions_display_rows(versions),
        columns=[
            "Version",
            "Status",
            "Source",
            "Run ID",
            "Description",
            "Aliases",
            "Created",
        ],
        empty_title="No versions yet",
        empty_message="No versions to display.",
    )
    st.caption(f"{len(versions)} version(s) for « {model.name} »")

    version_labels = [item.version for item in versions]
    selected_version = st.session_state.get(_SESSION_SELECTED_VERSION)
    default_index = 0
    if selected_version in version_labels:
        default_index = version_labels.index(selected_version)

    choice = st.selectbox(
        "Inspect version",
        options=version_labels,
        index=default_index,
        key=f"registry_version_choice_{model.name}",
    )
    st.session_state[_SESSION_SELECTED_VERSION] = choice

    try:
        with st.spinner(f"Loading version {choice}…"):
            detail = get_model_version(client, model.name, choice)
    except ApiError as exc:
        error_state("Could not load version", exc.message)
        detail = next(item for item in versions if item.version == choice)

    status_html = badge_html(detail.status or "unknown")
    aliases = ", ".join(detail.aliases) if detail.aliases else "—"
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
              <div class="umo-service-card-title">{detail.name} · v{detail.version}</div>
              <div class="umo-mono" style="margin-top:0.2rem">{detail.source or "—"}</div>
            </div>
            {status_html}
          </div>
          <div class="umo-detail-grid">
            <div><div class="umo-detail-label">Run ID</div>
              <span class="umo-mono">{detail.run_id or "—"}</span></div>
            <div><div class="umo-detail-label">User</div>{detail.user_id or "—"}</div>
            <div><div class="umo-detail-label">Created</div>
              <span class="umo-mono">{format_timestamp(detail.creation_timestamp)}</span></div>
            <div><div class="umo-detail-label">Updated</div>
              <span class="umo-mono">{format_timestamp(detail.last_updated_timestamp)}</span></div>
            <div style="grid-column:1 / -1"><div class="umo-detail-label">Description</div>{detail.description or "—"}</div>
            <div style="grid-column:1 / -1"><div class="umo-detail-label">Aliases</div>{aliases}</div>
            <div style="grid-column:1 / -1"><div class="umo-detail-label">Tags</div>{tags_html}</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_alias_management(
    client: ApiClient,
    model: RegisteredModel,
    *,
    versions: list[ModelVersion] | None,
) -> None:
    section_header(
        "Alias management",
        "PUT / GET / DELETE …/aliases/{alias}",
    )
    st.caption(
        "Aliases point to a version number. Legacy MLflow stages "
        "(Production / Staging) are not used — only aliases from the API."
    )

    if versions is None:
        try:
            versions = list_model_versions(client, model.name, max_results=1000)
        except ApiError as exc:
            error_state("Cannot manage aliases without versions", exc.message)
            return

    version_options = [item.version for item in versions]
    if not version_options:
        empty_state(
            "No versions available",
            "Create a model version before assigning aliases.",
        )
        return

    col_set, col_get, col_del = st.columns(3)

    with col_set:
        st.markdown("**Assign / update alias**")
        with st.form(f"registry_set_alias_{model.name}"):
            alias = st.text_input("Alias name", placeholder="champion")
            version = st.selectbox(
                "Target version",
                options=version_options,
                key=f"registry_set_alias_version_{model.name}",
            )
            submitted = st.form_submit_button("Set alias", type="primary")
        if submitted:
            if not (alias or "").strip():
                st.error("Alias name is required.")
            else:
                try:
                    with st.spinner("Setting alias…"):
                        set_model_alias(
                            client,
                            model.name,
                            alias.strip(),
                            version=str(version),
                        )
                    _flash(
                        "success",
                        f"Alias « {alias.strip()} » → version {version} "
                        f"on « {model.name} ».",
                    )
                    _bump_refresh()
                    st.rerun()
                except ApiError as exc:
                    st.error(exc.message)

    with col_get:
        st.markdown("**Resolve alias**")
        with st.form(f"registry_get_alias_{model.name}"):
            alias = st.text_input(
                "Alias to resolve",
                placeholder="champion",
                key=f"registry_get_alias_name_{model.name}",
            )
            submitted = st.form_submit_button("Resolve")
        if submitted:
            if not (alias or "").strip():
                st.error("Alias name is required.")
            else:
                try:
                    with st.spinner("Resolving alias…"):
                        resolved = get_model_alias(
                            client,
                            model.name,
                            alias.strip(),
                        )
                    st.success(
                        f"« {alias.strip()} » → version {resolved.version} "
                        f"(status={resolved.status or '—'})"
                    )
                    st.session_state[_SESSION_SELECTED_VERSION] = resolved.version
                except ApiError as exc:
                    st.error(exc.message)

    with col_del:
        st.markdown("**Remove alias**")
        existing = sorted(model.aliases.keys())
        with st.form(f"registry_delete_alias_{model.name}"):
            if existing:
                alias = st.selectbox(
                    "Alias to delete",
                    options=existing,
                    key=f"registry_delete_alias_name_{model.name}",
                )
            else:
                alias = st.text_input(
                    "Alias to delete",
                    placeholder="champion",
                    key=f"registry_delete_alias_typed_{model.name}",
                )
            confirm = st.checkbox(
                "I confirm deletion of this alias",
                value=False,
                key=f"registry_delete_alias_confirm_{model.name}",
            )
            submitted = st.form_submit_button("Delete alias")
        if submitted:
            cleaned = (alias or "").strip()
            if not cleaned:
                st.error("Alias name is required.")
            elif not confirm:
                st.error("Confirm deletion before removing an alias.")
            else:
                try:
                    with st.spinner("Deleting alias…"):
                        delete_model_alias(client, model.name, cleaned)
                    _flash(
                        "success",
                        f"Alias « {cleaned} » removed from « {model.name} ».",
                    )
                    _bump_refresh()
                    st.rerun()
                except ApiError as exc:
                    st.error(exc.message)
