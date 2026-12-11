"""Routeurs FastAPI. PR 0 : health uniquement."""

from api.routers.health import router as health_router

__all__ = ["health_router"]
