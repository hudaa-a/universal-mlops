"""Schémas Pydantic pour les expériences MLflow."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class CreateExperimentRequest(BaseModel):
    """Corps de création d'expérience."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1)
    artifact_location: str | None = None
    tags: dict[str, str] | None = None


class EnsureExperimentRequest(BaseModel):
    """Corps d'ensure (idempotent) d'expérience."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1)
    tags: dict[str, str] | None = None


class ExperimentIdResponse(BaseModel):
    """Identifiant d'expérience."""

    model_config = ConfigDict(extra="forbid")

    experiment_id: str


class ExperimentResponse(BaseModel):
    """Expérience sérialisée."""

    model_config = ConfigDict(extra="forbid")

    experiment_id: str
    name: str
    artifact_location: str | None = None
    lifecycle_stage: str | None = None
    tags: dict[str, str] = Field(default_factory=dict)
    creation_time: int | None = None
    last_update_time: int | None = None
