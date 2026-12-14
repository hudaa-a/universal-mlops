"""Factory FastAPI et point d'entrée ASGI.

Usage local ::

    uvicorn api.main:app --host 127.0.0.1 --port 8000

Aucune authentification en v1. Les routeurs métier (datasets, experiments,
runs, artifacts, registry, pipelines, approvals) sont enregistrés via
``create_app()``.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from dotenv import load_dotenv
from fastapi import FastAPI

from api.errors import register_exception_handlers
from api.routers.approvals import router as approvals_router
from api.routers.artifacts import router as artifacts_router
from api.routers.datasets import router as datasets_router
from api.routers.experiments import router as experiments_router
from api.routers.health import router as health_router
from api.routers.pipelines import router as pipelines_router
from api.routers.registry import router as registry_router
from api.routers.runs import router as runs_router

API_V1_PREFIX = "/api/v1"
REPO_ROOT = Path(__file__).resolve().parents[1]


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Charge ``.env`` au démarrage si présent (bord applicatif uniquement)."""
    env_path = REPO_ROOT / ".env"
    if env_path.is_file():
        load_dotenv(env_path, override=False)
    yield


def create_app() -> FastAPI:
    """Construit l'application FastAPI Universal MLOps."""
    app = FastAPI(
        title="Universal MLOps API",
        description=(
            "API HTTP générique pour datasets, tracking MLflow, "
            "model registry, exécution de pipelines et human approval. "
            "Couche d'adaptation : la logique métier reste dans "
            "datasets/, tracking/, model_artifacts/, orchestration/ "
            "et human_approval/."
        ),
        version="0.1.0",
        lifespan=lifespan,
        openapi_tags=[
            {
                "name": "health",
                "description": "Liveness et readiness des dépendances.",
            },
            {
                "name": "datasets",
                "description": "Gestion des datasets (métadonnées et fichiers).",
            },
            {
                "name": "experiments",
                "description": "Expériences MLflow.",
            },
            {
                "name": "runs",
                "description": "Runs et métadonnées (params, métriques, tags).",
            },
            {
                "name": "artifacts",
                "description": "Artefacts et modèles loggés sur un run.",
            },
            {
                "name": "registry",
                "description": "Model Registry, versions et alias.",
            },
            {
                "name": "pipelines",
                "description": (
                    "Exécution synchrone et suivi des pipelines "
                    "Data → Training → QA → Quality Gate."
                ),
            },
            {
                "name": "approvals",
                "description": (
                    "Demandes d'approbation humaine après Quality Gate "
                    "(éligibilité release)."
                ),
            },
        ],
    )
    register_exception_handlers(app)
    app.include_router(health_router, prefix=API_V1_PREFIX)
    app.include_router(datasets_router, prefix=API_V1_PREFIX)
    app.include_router(experiments_router, prefix=API_V1_PREFIX)
    app.include_router(runs_router, prefix=API_V1_PREFIX)
    app.include_router(artifacts_router, prefix=API_V1_PREFIX)
    app.include_router(registry_router, prefix=API_V1_PREFIX)
    app.include_router(pipelines_router, prefix=API_V1_PREFIX)
    app.include_router(approvals_router, prefix=API_V1_PREFIX)
    return app


app = create_app()
