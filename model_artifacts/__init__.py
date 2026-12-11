"""Model & Artifact Management via MlflowClient (proxy Tracking Server).

Ce package gère le logging d'artefacts et de modèles MLflow, ainsi que
le Model Registry (versions et alias). Il réutilise la configuration
et le client de ``tracking`` sans modifier ses exports publics.

Hors périmètre : API Fluent, accès direct PostgreSQL / MinIO, stages
legacy du Model Registry.
"""

from model_artifacts.artifacts import (
    download_artifacts,
    list_artifacts,
    log_artifact,
    log_artifacts,
)
from model_artifacts.errors import (
    ArtifactNotFoundError,
    ModelArtifactError,
    ModelArtifactValidationError,
    ModelVersionNotFoundError,
    RegisteredModelNotFoundError,
)
from model_artifacts.models import log_model_directory, register_logged_model
from model_artifacts.registry import (
    create_model_version,
    create_registered_model,
    delete_model_alias,
    ensure_registered_model,
    get_model_version,
    get_model_version_by_alias,
    get_registered_model,
    search_model_versions,
    search_registered_models,
    set_model_alias,
    validate_runs_artifact_uri,
)

__all__ = [
    "ArtifactNotFoundError",
    "ModelArtifactError",
    "ModelArtifactValidationError",
    "ModelVersionNotFoundError",
    "RegisteredModelNotFoundError",
    "create_model_version",
    "create_registered_model",
    "delete_model_alias",
    "download_artifacts",
    "ensure_registered_model",
    "get_model_version",
    "get_model_version_by_alias",
    "get_registered_model",
    "list_artifacts",
    "log_artifact",
    "log_artifacts",
    "log_model_directory",
    "register_logged_model",
    "search_model_versions",
    "search_registered_models",
    "set_model_alias",
    "validate_runs_artifact_uri",
]
