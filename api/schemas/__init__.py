"""Schémas Pydantic partagés et par domaine (PR ultérieures)."""

from api.schemas.common import ErrorBody, HealthResponse, ReadyResponse

__all__ = [
    "ErrorBody",
    "HealthResponse",
    "ReadyResponse",
]
