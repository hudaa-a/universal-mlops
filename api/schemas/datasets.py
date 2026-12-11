"""Schémas Pydantic pour l'API datasets."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class DatasetResponse(BaseModel):
    """Métadonnées d'un dataset sérialisées."""

    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    format: str
    bucket: str
    object_key: str
    original_filename: str
    content_type: str
    size_bytes: int
    checksum_sha256: str
    status: str
    created_at: str | None = None
    updated_at: str | None = None


class DatasetListResponse(BaseModel):
    """Liste paginée de datasets."""

    model_config = ConfigDict(extra="forbid")

    items: list[DatasetResponse]
    limit: int = Field(..., ge=1)
    offset: int = Field(..., ge=0)


DatasetStatusFilter = Literal["pending", "ready", "failed"]
