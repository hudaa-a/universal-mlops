"""Routeurs FastAPI."""

from api.routers.datasets import router as datasets_router
from api.routers.experiments import router as experiments_router
from api.routers.health import router as health_router
from api.routers.runs import router as runs_router

__all__ = [
    "datasets_router",
    "experiments_router",
    "health_router",
    "runs_router",
]
