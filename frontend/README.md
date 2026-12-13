# Universal MLOps — Frontend

Streamlit control-plane UI for the Universal MLOps platform.

This package is the **frontend foundation**: design system, shell layout,
navigation, reusable components, Overview dashboard, and System Status.
Dataset / experiment / run / registry **business features** are intentionally
left as wired placeholders for other teammates.

## Requirements

- Python 3.11+ recommended
- Optional: running FastAPI backend on the configured base URL
- Docker services are **not** contacted directly (PostgreSQL, MinIO, MLflow)

## Setup

```powershell
cd frontend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```

Edit `.env`:

| Variable | Purpose |
|----------|---------|
| `UNIVERSAL_MLOPS_API_BASE_URL` | FastAPI origin, no trailing slash (default `http://127.0.0.1:8000`) |
| `FRONTEND_PREVIEW_MODE` | `true` shows **clearly labelled** visual fixtures; never presented as live data |
| `FRONTEND_API_TIMEOUT_SECONDS` | HTTP read/write timeout for JSON API calls |
| `FRONTEND_API_CONNECT_TIMEOUT_SECONDS` | TCP connect timeout |
| `FRONTEND_API_UPLOAD_TIMEOUT_SECONDS` | Timeout for multipart upload / file download |

## Launch

From `frontend/`:

```powershell
streamlit run app.py
```

From repo root:

```powershell
streamlit run frontend/app.py
```

The UI starts independently of the backend. Without API / with preview off,
Overview and System Status show empty / error states.

## Navigation

| Page | Status |
|------|--------|
| Overview | Implemented (API-aware + empty/preview states) |
| Datasets | Implemented (list / upload / verify / download) |
| Experiments | Placeholder shell |
| Runs | Placeholder shell |
| Model Registry | Placeholder shell |
| System Status | Implemented (health / ready probes) |

## Architecture

```
frontend/
  app.py                 # Entrypoint + shell
  config.py              # Env-driven settings + nav registry
  components/            # Reusable UI (sidebar, metrics, badges, states, …)
  views/                 # Page renderers (not Streamlit's reserved pages/)
  services/              # HTTP client + aggregation (no DB/MinIO/MLflow)
  styles/                # Design tokens + CSS theme
  utils/                 # Session + formatting helpers
```

**Rules**

- UI components do not own business logic.
- All backend access goes through FastAPI (`services/api_client.py`).
- No credentials are hardcoded; configure via `.env`.
- Preview fixtures live in `services/mock_data.py` and require an on-screen banner.

## Backend pairing (optional)

```powershell
# repo root, separate terminal
uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Then set `FRONTEND_PREVIEW_MODE=false` so Overview loads live inventory.

## Screenshots

Captured from the running app (`streamlit run app.py`):

| File | Page |
|------|------|
| `docs/screenshots/overview.png` | Overview (preview fixtures labelled) |
| `docs/screenshots/datasets.png` | Datasets placeholder + active nav |
| `docs/screenshots/system-status.png` | System Status |

## Design decisions

- **Custom shell navigation** instead of Streamlit’s reserved `pages/` folder, so active states and IA stay under our control (`views/`).
- **Design tokens + CSS** (`styles/`) for a dark navy / indigo SaaS look without relying on default Streamlit chrome.
- **Service layer** talks only to FastAPI; preview fixtures are opt-in and always banner-labelled.
- Frontend deps live in `frontend/requirements.txt` / `frontend/.venv` — isolated from backend.
