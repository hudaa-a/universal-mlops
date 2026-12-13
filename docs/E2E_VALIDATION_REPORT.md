# Universal MLOps — End-to-End Validation Report

**Project:** Universal MLOps (university pedagogical stack)  
**Report date:** 2026-12-12  
**Scope:** Documentation and verification only (no application/infrastructure code changes)  
**API base:** `http://127.0.0.1:8010/api/v1`  
**MLflow UI:** `http://127.0.0.1:5000`

---

## 1. Project architecture validated

Layers exercised end-to-end through the running stack:

| Layer | Role |
|-------|------|
| FastAPI (`api/`) | HTTP adaptation for health, datasets, experiments, runs, artifacts, registry |
| `datasets/` | Dataset registration, verify, download (PostgreSQL metadata + MinIO objects) |
| `tracking/` | MLflow Tracking client (experiments, runs, params, metrics) |
| `model_artifacts/` | Artifact logging + Model Registry (versions, aliases; `runs:/` sources only) |
| PostgreSQL | Dataset metadata + MLflow backend store |
| MinIO (SILO) | Object storage (`datasets`, `mlflow-artifacts`) |
| MLflow Tracking Server 3.18.1 | Tracking + artifact proxy (`--serve-artifacts`) |

---

## 2. Infrastructure services

Checked during evidence packaging (2026-12-12):

| Service | Container | Status | Host ports |
|---------|-----------|--------|------------|
| PostgreSQL | `universal-mlops-postgres-1` | Up, **healthy** | `127.0.0.1:5434→5432` |
| MinIO | `universal-mlops-minio-1` | Up, **healthy** | `127.0.0.1:9000-9001` |
| MLflow | `universal-mlops-mlflow-1` | Up, **healthy** | `127.0.0.1:5000` |

**Git (evidence packaging check):**

- Branch: `main` @ `d0a6762`
- Working tree: untracked `scripts/e2e_log_sklearn_model.py`, `test_dataset.csv` (no app source modifications for this packaging task)

**Automated tests (executed for this packaging):**

```text
345 passed, 23 deselected, 1 warning in ~33s
(python -m pytest via .venv)
```

---

## 3. Health and readiness

| Check | Result | Evidence |
|-------|--------|----------|
| `GET /api/v1/health` | **200** `{"status":"ok"}` | Live probe during packaging |
| `GET /api/v1/ready` | **200** `postgres=ok`, `minio=ok`, `mlflow=ok` | Live probe during packaging |
| MLflow `/health` | **200** | Live probe |
| Swagger `/docs` | **200** | Screenshot `01-swagger-api.png` |

---

## 4. Dataset upload and integrity verification

Performed during the prior E2E session via FastAPI (not re-executed for packaging).

| Step | Result |
|------|--------|
| Create small CSV + `POST /api/v1/datasets` | **201** |
| Dataset ID | `14c96cb9-2f08-4699-8ff6-4264ad8ec984` |
| Name | `e2e_dataset_e2e_val_20261212_230930` |
| Status | `ready` |
| Size | 77 bytes |
| SHA-256 | `e0ad154c95a4aa8b5357168388b4cb4448cca7c5924d37f126a355454c068307` |
| `GET /datasets/{id}` | **200** |
| `POST /datasets/{id}/verify` | **200**, status remained `ready` |
| `GET /datasets/{id}/download` | **200**, byte-identical + matching SHA-256 |

---

## 5. PostgreSQL and MinIO verification

| Store | Result |
|-------|--------|
| PostgreSQL row | `id|name|csv|datasets|…|77|e0ad154c…|ready` matched API metadata |
| MinIO object | `local/datasets/datasets/98cdc7e4-a478-4dc7-814f-0776494398f2/e2e_dataset_20261212_230930.csv` (77B) via `mc find` |

Screenshot [`02-minio-dataset.png`](e2e-evidence/02-minio-dataset.png): **captured** (SILO/MinIO Object Browser). Visible: bucket `datasets`, prefix `datasets/98cdc7e4-a478-4dc7-814f-0776494398f2/`, object `e2e_dataset_20261212_230930.csv`, size **77.0 B**, access PRIVATE, object count 1.

---

## 6. Experiment and run tracking

| Resource | Value |
|----------|-------|
| Experiment name | `e2e_model_registry_20261212_232340` |
| Experiment ID | `9` |
| Run name | `e2e_rf_breast_cancer_20261212_232340` |
| Run ID | `3145465f29314a7aa263cf798e958a2b` |
| Run status | `FINISHED` |

Earlier API E2E also created experiment `7` / run `39c1b284…` for params/metrics/artifacts API checks (separate from the sklearn model run).

Screenshot: `03-mlflow-experiment.png`

---

## 7. Parameters and actual evaluation metrics

From the logged sklearn training run (and confirmed in MLflow UI):

**Parameters**

| Parameter | Value |
|-----------|-------|
| `n_estimators` | 50 |
| `max_depth` | 5 |
| `random_state` | 42 |
| `test_size` | 0.25 |
| `dataset` | `sklearn.datasets.load_breast_cancer` |
| `model_type` | `RandomForestClassifier` |

**Metrics (test set)**

| Metric | Value |
|--------|-------|
| `accuracy` | 0.951048951048951 |
| `precision` | 0.9560439560439561 |
| `recall` | 0.9666666666666667 |
| `f1` | 0.9613259668508287 |

Screenshot: `04-mlflow-run.png`

---

## 8. Artifact upload and download

API E2E (run `39c1b28400b64df7af56c1b6efed0e07`):

| Step | HTTP | Result |
|------|------|--------|
| `POST /runs/{id}/artifacts` | **204** | Text artifact under `e2e/` |
| `GET /runs/{id}/artifacts?path=e2e` | **200** | Listed file |
| `GET /runs/{id}/artifacts/download` | **200** | Content/SHA-256 match |

Model run artifacts (via `mlflow.sklearn.log_model`): `model/` contains `MLmodel`, `model.skops`, env files, input example, etc.

---

## 9. Real model training and logging

Demo script (not production feature): `scripts/e2e_log_sklearn_model.py`

| Item | Value |
|------|-------|
| Dataset | `load_breast_cancer` |
| Model | `RandomForestClassifier` |
| Logging | `mlflow.sklearn.log_model` (+ signature, input example) |
| Tracking URI | `http://127.0.0.1:5000` |
| Model URI | `runs:/3145465f29314a7aa263cf798e958a2b/model` |
| Reload | `mlflow.sklearn.load_model` — predictions matched in-memory model |

---

## 10. Model Registry registration (FastAPI)

| Item | Value |
|------|-------|
| Endpoint | `POST /api/v1/runs/3145465f29314a7aa263cf798e958a2b/models/register` |
| HTTP | **201** |
| Registered name | `e2e_rf_breast_cancer_20261212_232340` |
| Version | `1` |
| Source | `runs:/3145465f29314a7aa263cf798e958a2b/model` |
| Status | `READY` |

---

## 11. Model version retrieval

| Item | Value |
|------|-------|
| Endpoint | `GET /api/v1/registered-models/e2e_rf_breast_cancer_20261212_232340/versions/1` |
| HTTP | **200** |
| Name / version / run_id / source | Matched registration |

---

## 12. Alias creation and retrieval

| Step | Endpoint | HTTP | Result |
|------|----------|------|--------|
| Set alias | `PUT .../aliases/champion` body `{"version":"1"}` | **204** | Alias set |
| Get alias | `GET .../aliases/champion` | **200** | Resolved to version **1**, `aliases: ["champion"]` |

Screenshot: `05-model-registry.png` (Version 1, `@ champion`)

---

## 13. Final PASS / FAIL table

| Component | Test | Result |
|-----------|------|--------|
| Git / workspace check | Branch + status inspection | **PASS** (informational) |
| Automated unit tests | `pytest` via `.venv` | **PASS** (345 passed) |
| Docker postgres / minio / mlflow | Healthy | **PASS** |
| FastAPI health / ready | HTTP 200 | **PASS** |
| MLflow health | HTTP 200 | **PASS** |
| Swagger UI | Sections present | **PASS** |
| Dataset API upload / verify / download | Prior E2E | **PASS** |
| PostgreSQL metadata | Prior E2E | **PASS** |
| MinIO object presence | Prior E2E (`mc`) | **PASS** |
| MinIO console screenshot | SILO Object Browser listing | **PASS** |
| Experiments / runs API | Prior E2E | **PASS** |
| Artifacts API | Prior E2E | **PASS** |
| Sklearn train + log model | Demo script | **PASS** |
| Model reload + predict | Demo script | **PASS** |
| Registry register (FastAPI) | Prior E2E | **PASS** |
| Version GET (FastAPI) | Prior E2E | **PASS** |
| Alias set + GET (FastAPI) | Prior E2E | **PASS** |

**Overall E2E functional validation: PASS**  
**Evidence package completeness: PASS**

---

## 14. Evidence screenshot references

Folder: [`docs/e2e-evidence/`](e2e-evidence/)

| File | Content | Status |
|------|---------|--------|
| [`01-swagger-api.png`](e2e-evidence/01-swagger-api.png) | FastAPI Swagger (`/docs`) — health, datasets, experiments, runs, artifacts, registry | Captured |
| [`02-minio-dataset.png`](e2e-evidence/02-minio-dataset.png) | MinIO/SILO `datasets` bucket; object `e2e_dataset_20261212_230930.csv` (77.0 B) | Captured |
| [`03-mlflow-experiment.png`](e2e-evidence/03-mlflow-experiment.png) | Experiment `e2e_model_registry_20261212_232340` runs list | Captured |
| [`04-mlflow-run.png`](e2e-evidence/04-mlflow-run.png) | Run params, metrics, logged model | Captured |
| [`05-model-registry.png`](e2e-evidence/05-model-registry.png) | Registered model v1 + alias `champion` | Captured |

---

## Manual actions remaining

None for evidence completeness. Optional: open all five PNGs locally before the defense to confirm display clarity.

---

## Notes

- No `docker compose down -v`, no deletion of datasets/experiments/runs/models/aliases, no commit/push.
- Model Registry registration and alias steps were validated **through FastAPI**, not direct `MlflowClient` registry calls.
- Metrics and model artifacts were produced by a real `scikit-learn` training run, not fabricated files.
