"""Datasets page — list, upload, verify and download via FastAPI."""

from __future__ import annotations

import streamlit as st

from components.badges import badge_html
from components.header import page_header, preview_banner
from components.sections import section_header
from components.states import empty_state, error_state
from components.tables import data_table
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
        "Register, verify and browse dataset metadata through the API.",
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
        name = st.text_input(
            "Dataset name",
            placeholder="e.g. customers-raw",
            help="Required. Stored as dataset metadata.",
        )
        bucket = st.text_input(
            "Bucket (optional)",
            placeholder="Leave empty to use the API default bucket",
        )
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
        st.caption(
            f"API · {client.base_url} · refresh "
            f"#{st.session_state.datasets_refresh}"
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

    _render_inventory(result.items, source_label="api", client=client)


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
    display_rows = []
    for row in rows:
        display_rows.append(
            {
                "Name": row["name"],
                "Status": row["status"],
                "Format": row["format"],
                "Size (bytes)": row["size_bytes"],
                "File": row["original_filename"],
                "ID": short_id(str(row["id"]), keep=12),
                "Created": format_timestamp(row["created_at"]),
            }
        )
    data_table(
        display_rows,
        columns=[
            "Name",
            "Status",
            "Format",
            "Size (bytes)",
            "File",
            "ID",
            "Created",
        ],
        empty_title="No datasets yet",
        empty_message="Upload a CSV or Parquet file to get started.",
    )

    st.caption(f"Showing {len(items)} dataset(s) · source={source_label}")

    options = {f"{item.name} · {short_id(item.id, keep=12)}": item for item in items}
    labels = list(options.keys())
    default_index = 0
    selected_id = st.session_state.get("datasets_selected_id")
    if selected_id:
        for idx, item in enumerate(items):
            if item.id == selected_id:
                default_index = idx
                break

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
        <div class="umo-card">
          <div style="display:flex;justify-content:space-between;gap:1rem;align-items:center">
            <div>
              <div style="font-size:1.15rem;font-weight:700">{dataset.name}</div>
              <div style="color:#6B7A99;font-size:0.8rem;margin-top:0.25rem;font-family:JetBrains Mono,monospace">
                {dataset.id}
              </div>
            </div>
            {status_html}
          </div>
          <div style="margin-top:1rem;display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:0.75rem 1.25rem;color:#9AA8C7;font-size:0.9rem">
            <div><span style="color:#6B7A99">Format</span><br/>{dataset.format}</div>
            <div><span style="color:#6B7A99">Size</span><br/>{dataset.size_bytes:,} bytes</div>
            <div><span style="color:#6B7A99">Original file</span><br/>{dataset.original_filename}</div>
            <div><span style="color:#6B7A99">Content type</span><br/>{dataset.content_type}</div>
            <div><span style="color:#6B7A99">Bucket</span><br/>{dataset.bucket}</div>
            <div><span style="color:#6B7A99">Object key</span><br/>{dataset.object_key}</div>
            <div style="grid-column:1 / -1"><span style="color:#6B7A99">SHA-256</span><br/>
              <span style="font-family:JetBrains Mono,monospace;font-size:0.8rem;word-break:break-all">{dataset.checksum_sha256}</span>
            </div>
            <div><span style="color:#6B7A99">Created</span><br/>{format_timestamp(dataset.created_at)}</div>
            <div><span style="color:#6B7A99">Updated</span><br/>{format_timestamp(dataset.updated_at)}</div>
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
