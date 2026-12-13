"""Datasets page — list, upload, verify and download via FastAPI."""

from __future__ import annotations

import streamlit as st

from components.badges import badge_html
from components.header import control_header_meta, page_header, preview_banner
from components.layout import bordered_panel, html_table, panel_header
from components.sections import section_header
from components.states import empty_state, error_state
from config import get_settings
from services.api_client import ApiClient, ApiError
from services.datasets import (
    Dataset,
    datasets_as_table_rows,
    download_dataset,
    list_datasets,
    list_datasets_preview,
    upload_dataset,
    validate_upload_filename,
    verify_dataset,
)
from utils.formatting import format_timestamp, short_id


def render() -> None:
    settings = get_settings()
    page_header(
        "Datasets",
        "Data management workspace — register, verify, and download datasets.",
        right_html=control_header_meta(
            preview=settings.preview_mode,
            api_base_url=settings.api_base_url,
        ),
    )

    if "datasets_refresh" not in st.session_state:
        st.session_state.datasets_refresh = 0
    if "datasets_selected_id" not in st.session_state:
        st.session_state.datasets_selected_id = None
    if "datasets_download" not in st.session_state:
        st.session_state.datasets_download = None
    _consume_flash()

    if settings.preview_mode:
        preview_banner(
            "Datasets fixtures are labelled preview data, not live API results."
        )
        result = list_datasets_preview()
        _render_inventory(result.items, source_label="preview")
        return

    client = ApiClient(settings)
    _render_upload_section(client)
    _render_inventory_section(client)


def _bump_refresh() -> None:
    st.session_state.datasets_refresh = int(
        st.session_state.get("datasets_refresh", 0)
    ) + 1


def _flash(kind: str, message: str) -> None:
    st.session_state.datasets_flash = (kind, message)


def _consume_flash() -> None:
    flash = st.session_state.pop("datasets_flash", None)
    if not isinstance(flash, tuple) or len(flash) != 2:
        return
    kind, message = flash
    if kind == "success":
        st.success(message)
    elif kind == "error":
        st.error(message)
    else:
        st.info(message)


def _render_upload_section(client: ApiClient) -> None:
    section_header("Upload dataset", "POST /api/v1/datasets")
    with st.form("dataset_upload_form", clear_on_submit=True):
        cols = st.columns(3)
        with cols[0]:
            name = st.text_input(
                "Dataset name",
                placeholder="e.g. customers-raw",
                help="Required. Stored as dataset metadata.",
            )
        with cols[1]:
            bucket = st.text_input(
                "Bucket (optional)",
                placeholder="Leave empty to use the API default bucket",
            )
        with cols[2]:
            uploaded = st.file_uploader(
                "CSV or Parquet file",
                type=["csv", "parquet"],
                help="Only .csv and .parquet are accepted (max 100 MiB on API).",
            )
        submitted = st.form_submit_button("Upload & register", type="primary")

    if not submitted:
        return

    if not name or not name.strip():
        st.error("Dataset name is required.")
        return
    if uploaded is None:
        st.error("Choose a CSV or Parquet file to upload.")
        return

    try:
        validate_upload_filename(uploaded.name)
        content = uploaded.getvalue()
        with st.spinner("Uploading dataset…"):
            created = upload_dataset(
                client,
                name=name,
                filename=uploaded.name,
                content=content,
                content_type=uploaded.type or None,
                bucket=bucket.strip() or None,
            )
    except ApiError as exc:
        st.error(exc.message)
        return

    st.session_state.datasets_selected_id = created.id
    _flash(
        "success",
        f"Dataset « {created.name} » registered "
        f"(id={created.id}, status={created.status}).",
    )
    _bump_refresh()
    st.rerun()


def _render_inventory_section(client: ApiClient) -> None:
    section_header("Registered datasets", "GET /api/v1/datasets")

    controls = st.columns([2, 2, 1])
    with controls[0]:
        status_filter = st.selectbox(
            "Status filter",
            options=["all", "ready", "pending", "failed"],
            index=0,
            key="datasets_status_filter",
        )
    with controls[1]:
        st.text_input(
            "Search name",
            placeholder="Filter loaded datasets…",
            key="datasets_search_query",
        )
    with controls[2]:
        if st.button("Refresh", use_container_width=True):
            st.session_state.datasets_download = None
            _bump_refresh()
            st.rerun()

    # Touch refresh token so Streamlit re-runs after mutations.
    _ = st.session_state.datasets_refresh

    try:
        with st.spinner("Loading datasets…"):
            result = list_datasets(
                client,
                status=None if status_filter == "all" else status_filter,  # type: ignore[arg-type]
                limit=100,
                offset=0,
            )
    except ApiError as exc:
        error_state("API unavailable", exc.message)
        empty_state(
            "Cannot load datasets",
            "Start the FastAPI server and Docker services, then refresh.",
        )
        return

    query = str(st.session_state.get("datasets_search_query", "") or "").strip().lower()
    items = result.items
    if query:
        items = [
            item
            for item in items
            if query in item.name.lower()
            or query in item.id.lower()
            or query in (item.original_filename or "").lower()
        ]
    _render_inventory(items, source_label="api", client=client)


def _render_inventory(
    items: list[Dataset],
    *,
    source_label: str,
    client: ApiClient | None = None,
) -> None:
    if not items:
        empty_state(
            "No datasets yet",
            "Upload a CSV or Parquet file to register the first dataset.",
        )
        return

    rows = datasets_as_table_rows(items)
    html_rows = []
    for row in rows:
        html_rows.append(
            {
                "Name": row["name"],
                "Status": badge_html(str(row["status"])),
                "Format": row["format"],
                "Size": f"{row['size_bytes']:,} B" if row.get("size_bytes") is not None else "—",
                "File": row["original_filename"],
                "ID": short_id(str(row["id"]), keep=12),
                "Created": format_timestamp(row["created_at"]),
            }
        )

    inventory, detail = st.columns((1.35, 1), gap="medium")
    with inventory:
        with bordered_panel():
            panel_header(
                "Dataset inventory",
                f"{len(items)} · source={source_label}",
            )
            html_table(
                html_rows,
                ["Name", "Status", "Format", "Size", "File", "ID", "Created"],
                mono_columns=["ID", "Created", "Size"],
            )

    options = {f"{item.name} · {short_id(item.id, keep=12)}": item for item in items}
    labels = list(options.keys())
    default_index = 0
    selected_id = st.session_state.get("datasets_selected_id")
    if selected_id:
        for idx, item in enumerate(items):
            if item.id == selected_id:
                default_index = idx
                break

    with detail:
        choice = st.selectbox(
            "Dataset details",
            options=labels,
            index=default_index,
            key="datasets_detail_choice",
        )
        selected = options[choice]
        st.session_state.datasets_selected_id = selected.id
        _render_dataset_detail(selected, client=client)


def _render_dataset_detail(
    dataset: Dataset,
    *,
    client: ApiClient | None,
) -> None:
    section_header("Dataset details", dataset.id)
    status_html = badge_html(dataset.status)
    st.markdown(
        f"""
        <div class="umo-detail-panel">
          <div class="umo-service-card-row">
            <div>
              <div class="umo-service-card-title">{dataset.name}</div>
              <div class="umo-mono" style="margin-top:0.2rem">{dataset.id}</div>
            </div>
            {status_html}
          </div>
          <div class="umo-detail-grid">
            <div><div class="umo-detail-label">Format</div>{dataset.format}</div>
            <div><div class="umo-detail-label">Size</div>{dataset.size_bytes:,} bytes</div>
            <div><div class="umo-detail-label">Original file</div>{dataset.original_filename}</div>
            <div><div class="umo-detail-label">Content type</div>{dataset.content_type}</div>
            <div><div class="umo-detail-label">Bucket</div>{dataset.bucket}</div>
            <div><div class="umo-detail-label">Object key</div><span class="umo-mono">{dataset.object_key}</span></div>
            <div style="grid-column:1 / -1"><div class="umo-detail-label">SHA-256</div>
              <span class="umo-mono">{dataset.checksum_sha256}</span></div>
            <div><div class="umo-detail-label">Created</div>{format_timestamp(dataset.created_at)}</div>
            <div><div class="umo-detail-label">Updated</div>{format_timestamp(dataset.updated_at)}</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if client is None:
        st.info("Preview mode: verify and download require a live API.")
        return

    actions = st.columns(2)
    with actions[0]:
        if st.button("Verify integrity", use_container_width=True):
            try:
                with st.spinner("Verifying dataset…"):
                    verified = verify_dataset(client, dataset.id)
                st.session_state.datasets_selected_id = verified.id
                _flash(
                    "success",
                    f"Integrity OK · status={verified.status} · "
                    f"checksum={short_id(verified.checksum_sha256, keep=16)}",
                )
                _bump_refresh()
                st.rerun()
            except ApiError as exc:
                st.error(exc.message)

    with actions[1]:
        if st.button("Prepare download", use_container_width=True):
            try:
                with st.spinner("Downloading from API…"):
                    content, filename, content_type = download_dataset(
                        client, dataset.id
                    )
                st.session_state.datasets_download = {
                    "id": dataset.id,
                    "content": content,
                    "filename": filename,
                    "content_type": content_type
                    or "application/octet-stream",
                }
                st.success(f"Ready to save « {filename} » ({len(content):,} bytes).")
            except ApiError as exc:
                st.session_state.datasets_download = None
                st.error(exc.message)

    pending = st.session_state.get("datasets_download")
    if (
        isinstance(pending, dict)
        and pending.get("id") == dataset.id
        and isinstance(pending.get("content"), (bytes, bytearray))
    ):
        st.download_button(
            label=f"Save {pending.get('filename', 'dataset')}",
            data=bytes(pending["content"]),
            file_name=str(pending.get("filename") or "dataset.bin"),
            mime=str(pending.get("content_type") or "application/octet-stream"),
            use_container_width=True,
            key=f"datasets_save_{dataset.id}",
        )
