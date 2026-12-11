"""Schemas Pydantic pour le Model Registry."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class CreateRegisteredModelRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1)
    tags: dict[str, str] | None = None
    description: str | None = None


class EnsureRegisteredModelRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1)
    tags: dict[str, str] | None = None
    description: str | None = None


class CreateModelVersionRequest(BaseModel):
    """source doit etre une URI runs:/ (validee par le service)."""

    model_config = ConfigDict(extra="forbid")

    source: str = Field(..., min_length=1)
    run_id: str | None = None
    tags: dict[str, str] | None = None
    description: str | None = None
    await_creation_for: int = Field(default=300, ge=0)


class SetModelAliasRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: str = Field(..., min_length=1)


class RegisteredModelResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    creation_timestamp: int | None = None
    last_updated_timestamp: int | None = None
    description: str | None = None
    tags: dict[str, str] = Field(default_factory=dict)
    aliases: dict[str, str] = Field(default_factory=dict)


class RegisteredModelListResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    items: list[RegisteredModelResponse]


class ModelVersionResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    version: str
    creation_timestamp: int | None = None
    last_updated_timestamp: int | None = None
    description: str | None = None
    user_id: str | None = None
    source: str | None = None
    run_id: str | None = None
    status: str | None = None
    tags: dict[str, str] = Field(default_factory=dict)
    aliases: list[str] = Field(default_factory=list)


class ModelVersionListResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    items: list[ModelVersionResponse]
