"""Frontend configuration — env-driven, no hardcoded secrets."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

_FRONTEND_ROOT = Path(__file__).resolve().parent
_ENV_PATH = _FRONTEND_ROOT / ".env"

if _ENV_PATH.is_file():
    load_dotenv(_ENV_PATH, override=False)

# Also accept a parent .env without overriding explicit frontend values.
_REPO_ENV = _FRONTEND_ROOT.parent / ".env"
if _REPO_ENV.is_file():
    load_dotenv(_REPO_ENV, override=False)


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        return float(str(raw).strip())
    except ValueError:
        return default


@dataclass(frozen=True)
class FrontendSettings:
    """Runtime settings for the Streamlit UI."""

    api_base_url: str
    preview_mode: bool
    api_timeout_seconds: float
    api_connect_timeout_seconds: float
    api_upload_timeout_seconds: float
    # Same secret as server APPROVAL_DECIDE_API_KEY (local/dev only).
    # Never commit real values. Used only for X-Approval-Api-Key.
    approval_api_key: str | None = None
    app_name: str = "Universal MLOps"
    app_tagline: str = "Enterprise experiment tracking & model operations"


def get_settings() -> FrontendSettings:
    """Load settings from environment variables."""
    base = os.getenv(
        "UNIVERSAL_MLOPS_API_BASE_URL",
        "http://127.0.0.1:8000",
    ).rstrip("/")
    timeout = max(1.0, _env_float("FRONTEND_API_TIMEOUT_SECONDS", 5.0))
    connect = max(
        1.0,
        _env_float("FRONTEND_API_CONNECT_TIMEOUT_SECONDS", min(5.0, timeout)),
    )
    upload = max(
        timeout,
        _env_float("FRONTEND_API_UPLOAD_TIMEOUT_SECONDS", 120.0),
    )
    raw_key = os.getenv("FRONTEND_APPROVAL_API_KEY")
    approval_key = raw_key.strip() if raw_key and raw_key.strip() else None
    return FrontendSettings(
        api_base_url=base,
        preview_mode=_env_bool("FRONTEND_PREVIEW_MODE", default=False),
        api_timeout_seconds=timeout,
        api_connect_timeout_seconds=connect,
        api_upload_timeout_seconds=upload,
        approval_api_key=approval_key,
    )


NAV_ITEMS: tuple[dict[str, str], ...] = (
    {"key": "overview", "label": "Overview", "icon": "dashboard"},
    {"key": "datasets", "label": "Datasets", "icon": "dataset"},
    {"key": "experiments", "label": "Experiments", "icon": "science"},
    {"key": "runs", "label": "Runs", "icon": "play_circle"},
    {"key": "pipelines", "label": "Pipelines", "icon": "account_tree"},
    {"key": "approvals", "label": "Approvals", "icon": "verified"},
    {"key": "registry", "label": "Model Registry", "icon": "inventory_2"},
    {"key": "system_status", "label": "System Status", "icon": "monitor_heart"},
)

PAGE_TITLES: dict[str, str] = {
    "overview": "Overview",
    "datasets": "Datasets",
    "experiments": "Experiments",
    "runs": "Runs",
    "pipelines": "Pipelines",
    "approvals": "Approvals",
    "registry": "Model Registry",
    "system_status": "System Status",
}
