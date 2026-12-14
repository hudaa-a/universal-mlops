"""Routeurs FastAPI."""

from api.routers.approvals import router as approvals_router
from api.routers.artifacts import router as artifacts_router
from api.routers.datasets import router as datasets_router
from api.routers.experiments import router as experiments_router
from api.routers.health import router as health_router
from api.routers.pipelines import router as pipelines_router
from api.routers.registry import router as registry_router
from api.routers.runs import router as runs_router

__all__ = [
    "approvals_router",
    "artifacts_router",
    "datasets_router",
    "experiments_router",
    "health_router",
    "pipelines_router",
    "registry_router",
    "runs_router",
]
