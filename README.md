# Universal MLOps

**An end-to-end pedagogical MLOps control plane** — from dataset ingestion to human-gated Kubernetes serving.

| | |
|---|---|
| **University** | Université Mundiapolis |
| **Module** | Cloud Computing |
| **Academic year** | 2026–2027 |
| **Team** | Houda Erimi · Rania Kettani · Sabrine Essadeq |

Universal MLOps is a teaching-oriented platform that makes the machine-learning lifecycle **inspectable, reproducible and governable**. It connects deterministic Python agents, FastAPI, Streamlit, PostgreSQL, MinIO, MLflow and a local Minikube release path behind a single control plane.

[Download the final academic report (PDF)](report/Universal_MLOps_Rapport_Final.pdf)

---

## Overview and problem statement

Training a model is only one step. Production ML needs:

- versioned **data** and **artifacts**,
- logged **experiments**,
- automated **quality checks**,
- an explicit **human decision** before deployment,
- and a reproducible path to **serving**.

Universal MLOps addresses that gap for a university Cloud Computing setting: it automates preparation → training → QA → quality gate, persists approvals, and only then allows a Release Agent to deploy to Kubernetes. Traceability (pipeline IDs, MLflow run IDs, approval records) is first-class — not an afterthought.

---

## Key features

| Capability | Status |
|---|---|
| Dataset upload / verify / download (PostgreSQL + MinIO) | **Implemented** |
| Data Agent (`prepare_dataset`) | **Implemented** (deterministic) |
| Training Agent (`train_model`, scikit-learn + MLflow) | **Implemented** (deterministic) |
| MLflow Tracking (params, metrics, artifacts) | **Implemented** |
| Model Registry via API / UI | **Implemented** |
| QA Agent (`evaluate_qa`) | **Implemented** (PASS / FAIL / ERROR) |
| Quality Gate (`release_eligible`) | **Implemented** |
| Human Approval (PENDING → APPROVED / REJECTED) | **Implemented** |
| Pipeline run snapshots (LangGraph) | **Implemented** |
| Streamlit control plane (API-only client) | **Implemented** |
| Release Agent → Minikube `model-server` | **Implemented** as a **Python library** (not an HTTP API) |
| Prediction on deployed model (`/predict`) | **Demonstrated** on local Minikube |
| Autonomous LLM agents | **Not used** — agents are deterministic services |
| Managed cloud Kubernetes / auto-deploy from CI | **Not supported** |

> Specialized agents are **deterministic Python services**, not autonomous LLM agents.

---

## Platform screenshots

Authentic captures of the Streamlit **MLOps Control Plane** (dark navy / cyan UI). The UI talks only to FastAPI via `ApiClient` — never directly to PostgreSQL, MinIO or MLflow.

### Overview

![Platform Overview](docs/images/overview.png)

Operational inventory: dataset / experiment / run / registry counts, run activity and infrastructure readiness from `GET /api/v1/health` and `GET /api/v1/ready`.

### Datasets

![Datasets](docs/images/datasets.png)

Upload CSV/Parquet, register metadata in PostgreSQL, store objects in MinIO, verify integrity and download.

### Experiments

![Experiments](docs/images/experiments.png)

Create and list MLflow experiments through the FastAPI tracking proxies.

### Runs

![Runs](docs/images/runs.png)

Search and inspect runs (parameters, metrics, status) produced by the Training Agent.

### Model Registry

![Model Registry](docs/images/model-registry.png)

Register a model from a run (`runs:/…/model`), list versions and manage aliases via the API.

### System Status

![System Status](docs/images/system-status.png)

Liveness and readiness of PostgreSQL, MinIO and MLflow as seen by the API.

The Streamlit app also includes **Pipelines** and **Approvals** pages (pipeline snapshots and human decide flow). Release to Kubernetes remains outside the UI by design.

---

## Architecture

```mermaid
flowchart LR
  UI[Streamlit UI<br/>ApiClient] --> API[FastAPI /api/v1]
  API --> PG[(PostgreSQL)]
  API --> MINIO[(MinIO)]
  API --> MLF[MLflow Tracking]
  API --> ORCH[LangGraph<br/>Data → Train → QA → Gate]
  ORCH --> DA[Data Agent]
  ORCH --> TA[Training Agent]
  ORCH --> QA[QA Agent]
  ORCH --> QG[Quality Gate]
  HA[Human Approval<br/>outside graph] --> API
  RA[Release Agent<br/>library + kubectl] --> K8S[Minikube<br/>model-server]
  RA --> MLF
  RA --> HA
```

| Component | Role |
|---|---|
| **Streamlit** | Operator UI (8 workspace pages); HTTP client only |
| **FastAPI** | Control plane: health, datasets, experiments, runs, artifacts, registry, pipelines, approvals |
| **LangGraph** | Orchestrates Data → Training → QA → `apply_gate` (approval & release stay **outside** the graph) |
| **Data Agent** | Tabular prepare / lineage / quality gates on datasets |
| **Training Agent** | Train sklearn models; log runs & artifacts to MLflow |
| **QA Agent** | Evaluate model quality → PASS / FAIL / ERROR |
| **Quality Gate** | Policy → `release_eligible` (technical eligibility, not human approval) |
| **Human Approval** | Persist PENDING / APPROVED / REJECTED (`X-Approval-Api-Key` on decide) |
| **Release Agent** | Library: assert gate + persisted approval, then `kubectl` Deployment/Service |
| **PostgreSQL 16** | Application metadata (`sql/001`–`004`) + MLflow backend DB |
| **MinIO** | Dataset objects + MLflow artifacts |
| **MLflow 3.18.1** | Experiment tracking & artifact store (Compose service) |
| **Docker Compose** | Runs **postgres**, **minio**, **mlflow** only |
| **Minikube** | Local serving namespace for `model-server` |

**Host vs Compose:** FastAPI and Streamlit run as **host processes** in local development. Compose owns stateful infrastructure.

---

## End-to-end workflow

```text
Dataset upload
    → Data Agent (prepare_dataset)
    → Training Agent (train_model → MLflow run + artifact)
    → QA Agent (evaluate_qa)
    → Quality Gate (release_eligible?)
    → Human Approval (PENDING → APPROVED | REJECTED)
    → Release Agent (kubectl apply, rollout status, optional /ready)
    → Kubernetes model-server (/ready, /predict)
```

**Decision points**

- Data / Training failure → pipeline ends (no gate).
- QA **ERROR** → end (does not treat as a soft fail-to-gate).
- QA **PASS** or **FAIL** → Quality Gate (policy decides eligibility).
- `release_eligible=true` → operator may create an approval request.
- **APPROVED** (persisted) is required before `release_model`; approval alone does **not** deploy.
- CI builds/tests only — **never deploys**.

### Release Agent lifecycle

`release_model` stays a library. There is no release HTTP route and no Streamlit button.

1. Validate the request, the persisted Quality Gate, and the persisted **APPROVED** decision (`require_persisted_authorization=True` by default). PENDING, REJECTED, and a client-only approval stop here.
2. Verify the MLflow run (and the registry version when both name and version are set).
3. Render a Deployment and a ClusterIP Service. The image is `RELEASE_K8S_CONTAINER_IMAGE` (default `mlops-model-server:local`). Manifests do not contain registry credentials or `imagePullSecrets`.
4. `kubectl apply`. Exit code 0 is not treated as a ready release.
5. Unless `RELEASE_K8S_DRY_RUN` is set, `kubectl rollout status deployment/<generated-name> --timeout=<RELEASE_K8S_ROLLOUT_TIMEOUT_SECONDS>` (default 120). The subprocess timeout is that value plus 15 seconds.
6. When health checks are enabled (default) and the deployer is `KubectlDeployer`, `GET /ready` goes through `kubectl get --raw` on the Service proxy. The agent does not call the ClusterIP on localhost. `/predict` runs only when `RELEASE_K8S_PREDICT_PAYLOAD` (or the `predict_payload` argument) supplies `records` or `instances`. No generic payload exists, because signatures differ.
7. The `champion` alias is set only after those checks. A promotion failure rolls the Deployment back.

Rollback is attempted only when a previous revision was recorded, except promotion failure, which keeps the previous undo policy even on a first deployment. The undo result is checked; outside dry-run, the agent also waits for that rollout. A first deployment that fails rollout or health reports the failure and does not claim a rollback. `ReleaseResult.rolled_back` means the rollback command and its confirmation succeeded. `rollback_attempted` records the attempt separately. `container_image` is the image written into the manifest.

`InMemoryDeployer` exercises this control flow without a cluster. Its `rollout_verified=true` value means the test double accepted the wait, not that a Pod is Ready. An in-memory deployer does not set `health_check_passed`.

| Check | Evidence in this repository |
|---|---|
| Authorization, manifests, fake `kubectl`, rollout and health failures | Unit tests |
| Live MLflow plus in-memory deploy | Integration tests (`InMemoryDeployer`) |
| Real Minikube rollout, `/ready`, `/predict` | One local run with `KubectlDeployer` in `mlops-release-test` |

That Minikube run applied the generated Deployment with the real kubectl deployer. Rollout, `GET /ready`, and `POST /predict` succeeded. Cold model loading took about 3.5 minutes, so the default 120-second rollout timeout was not enough for that first start; the successful confirmation used a longer timeout. On that cluster, CoreDNS did not resolve `host.minikube.internal`, so the optional host alias was set for the test only. The code default remains unset. No registered model version existed, so the champion alias was not promoted. A live rollback was not exercised.

Focused tests:

```powershell
python -m pytest tests/unit/test_release_agent.py tests/unit/test_release_agent_authorization.py tests/unit/test_kubectl_deployer.py tests/unit/test_release_rollout_health.py tests/unit/test_model_server_app.py -q --tb=short
```

---

## Technology stack

| Layer | Technologies (verified pins) |
|---|---|
| **Backend** | Python, FastAPI `0.128.4`, Uvicorn `0.34.2`, httpx `0.28.1` |
| **Frontend** | Streamlit `≥1.41,<2`, Plotly |
| **Orchestration** | LangGraph `0.4.8` |
| **ML** | pandas `3.1.2`, scikit-learn `1.10.0` |
| **Storage / DB** | PostgreSQL `16.16` (Compose), MinIO (Silo image), psycopg `3.3.9`, minio SDK `7.2.20` |
| **Experiment tracking** | MLflow `3.18.1` (client + Compose image `universal-mlops-mlflow:3.18.1`) |
| **Containerization** | Docker Compose (`postgres`, `minio`, `mlflow`) |
| **Deployment** | Minikube + `docker/model-server` image; Release Agent + kubectl |
| **Testing / CI** | pytest; GitHub Actions (unit tests + model-server image build; integration opt-in) |

---

## Repository structure

```text
universal-mlops/
├── README.md                 # This landing page
├── report/
│   └── Universal_MLOps_Rapport_Final.pdf
├── docs/
│   └── images/               # README screenshots
├── api/                      # FastAPI app & routers
├── frontend/                 # Streamlit control plane
├── contracts/                # Shared agent contracts
├── data_agent/               # Dataset preparation
├── training_agent/           # Training + MLflow logging
├── qa_agent/                 # Quality evaluation
├── quality_gate/             # Release eligibility policy
├── human_approval/           # Persisted human decisions
├── release_agent/            # kubectl deploy library
├── orchestration/            # LangGraph pipeline
├── pipeline_runs/            # Pipeline run persistence
├── datasets/                 # Dataset service
├── storage/                  # MinIO client
├── tracking/                 # MLflow tracking client
├── model_artifacts/          # Artifacts & registry helpers
├── db/                       # DB access helpers
├── docker/                   # MLflow & model-server images
├── sql/                      # Manual migrations 001–004
├── scripts/                  # MLflow Postgres/MinIO init
├── tests/                    # Unit / integration / persistence
├── docker-compose.yml
├── requirements.txt
└── .env.example
```

---

## Installation and execution

### Prerequisites

- Python **3.12+** (CI uses 3.12)
- Docker Desktop / Docker Compose
- `psql` client (for MLflow DB bootstrap scripts)
- Optional: Minikube + kubectl (for Release Agent demos)

### 1. Clone and configure

```bash
git clone https://github.com/hudaa-a/universal-mlops.git
cd universal-mlops
cp .env.example .env
cp frontend/.env.example frontend/.env
```

Edit `.env` and replace every `replace_me_*` placeholder. **Never commit real secrets.**
Set `APPROVAL_DECIDE_API_KEY` (and the matching frontend key) before using Approve/Reject.

### 2. Start infrastructure (Compose)

```bash
docker compose up -d --build
```

This starts **PostgreSQL**, **MinIO** and **MLflow** on `127.0.0.1` (ports from `.env`).

Bootstrap MLflow’s dedicated DB role/bucket (once):

```powershell
.\scripts\init_mlflow_postgres.ps1
.\scripts\init_mlflow_minio.ps1
```

### 3. Apply SQL migrations (manual)

Compose does **not** auto-apply application DDL. Apply in order:

```powershell
Get-Content .\sql\001_datasets.sql -Raw | docker compose exec -T postgres psql -U mlops_admin -d mlops
Get-Content .\sql\002_data_agent.sql -Raw | docker compose exec -T postgres psql -U mlops_admin -d mlops
Get-Content .\sql\003_quality_gate_approval.sql -Raw | docker compose exec -T postgres psql -U mlops_admin -d mlops
Get-Content .\sql\004_pipeline_runs.sql -Raw | docker compose exec -T postgres psql -U mlops_admin -d mlops
```

### 4. Install Python deps and run host processes

```bash
python -m venv .venv
# Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
pip install -r frontend/requirements.txt

# API (host)
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000

# UI (host, other terminal)
streamlit run frontend/app.py --server.port 8501
```

### 5. Access

| Service | URL |
|---|---|
| Streamlit UI | http://127.0.0.1:8501 |
| FastAPI docs | http://127.0.0.1:8000/docs |
| MLflow UI | http://127.0.0.1:5000 |
| MinIO console | http://127.0.0.1:9001 |

---

## Testing and validation

Default `pytest` runs **unit tests only** (`pytest.ini` excludes `integration` / `persistence`).

```bash
# Unit tests (CI default)
python -m pytest tests/unit -q --tb=short

# Integration (Compose + migrations required; opt-in in CI via workflow_dispatch / label)
python -m pytest -o "addopts=" -m "integration and not persistence" -v

# Persistence suites — run file-by-file, not in parallel
python -m pytest -o "addopts=" tests/integration/test_persistence.py -v
```

**Verified local runs (do not sum across scopes):**

| Suite | Result | Notes |
|---|---|---|
| Unit (`tests/unit`) | **744 passed** | Latest captured local run |
| Integration (`integration and not persistence`) | **39 passed** | Needs live Compose services |
| Persistence | Separate files | e.g. MinIO / datasets / pipeline_runs — not cumulative with unit/integration |

GitHub Actions on `main` / PRs: **unit tests** + **model-server image build** (`push: false`). Integration jobs are **manual / label-gated**. CI never deploys.

---

## Limitations

- Local **Minikube** demonstration — not a managed production cluster.
- **SQL migrations are manual** (`sql/001`–`004`).
- **Release** is a library + kubectl path, **not** exposed as a FastAPI deploy endpoint; the UI does not trigger Kubernetes release.
- Agents are **deterministic**, not autonomous LLMs.
- CI validates code and image build only — **no cloud deploy**.
- Demo metrics (e.g. accuracy = 1.0 on a pedagogical dataset) are **not** industrial benchmarks.
- Some QA checks may be marked **SKIPPED** in v1 by design.

---

## Academic report

The complete group report (architecture, implementation, evidence, limitations, contributions) is available here:

**[Download the final academic report (PDF)](report/Universal_MLOps_Rapport_Final.pdf)**

Path: `report/Universal_MLOps_Rapport_Final.pdf`

---

## Team

| Member | Focus areas (from merged work on `main`) |
|---|---|
| **Houda Erimi** | Data Agent, shared contracts, LangGraph / pipeline orchestration & API, MLflow tracking integration, MinIO persistence hardening |
| **Rania Kettani** | Training Agent, Release Agent (kubectl / DNS fallback), Kubernetes CI, data↔training integration tests |
| **Sabrine Essadeq** | QA Agent, Quality Gate & Human Approval, Streamlit frontend foundation and pipeline/approval UI |

Contributions are described by modules and merged pull requests — not by invented percentages.

---

## License / usage

University project for Université Mundiapolis (Cloud Computing, 2026–2027). Use locally with your own `.env` secrets; do not publish credentials.
