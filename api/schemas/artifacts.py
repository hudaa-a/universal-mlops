"""Schemas Pydantic pour les artefacts et le logging de modeles MLflow."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class FileInfoResponse(BaseModel):
    """Entree retournee par list_artifacts."""

    model_config = ConfigDict(extra="forbid")

    path: str
    is_dir: bool
    file_size: int | None = None


class ArtifactListResponse(BaseModel):
    """Liste d'artefacts d'un run."""

    model_config = ConfigDict(extra="forbid")

    items: list[FileInfoResponse]


class LogModelDirectoryResponse(BaseModel):
    """URI runs:/ produite par log_model_directory."""

    model_config = ConfigDict(extra="forbid")

    model_uri: str = Field(
        ...,
        description="URI runs:/<run_id>/<artifact_path> pour le Model Registry.",
    )


class RegisterLoggedModelRequest(BaseModel):
    """Enregistrement Registry d'un modele deja logge sur un run."""

    model_config = ConfigDict(extra="forbid")

    registered_model_name: str = Field(..., min_length=1)
    model_uri: str | None = None
    artifact_path: str = "model"
    await_creation_for: int = Field(default=300, ge=0)
    tags: dict[str, str] | None = None
    description: str | None = None
