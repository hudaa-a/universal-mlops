"""Correspondance exceptions métier → réponses HTTP.

Les messages d'origine des packages existants sont réutilisés lorsqu'ils
sont sûrs (pas de secrets). Aucune URI complète ni credential n'est
ajouté ici.
"""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from api.schemas.common import ErrorBody
from db.config import DatabaseConfigurationError
from db.connection import DatabaseConnectionError
from datasets.errors import (
    DatasetIntegrityError,
    DatasetNotFoundError,
    DatasetRegistrationError,
    DatasetServiceError,
)
from datasets.repository import (
    DatasetConflictError,
    DatasetRepositoryError,
    DatasetValidationError,
)
from human_approval.errors import (
    HumanApprovalConflictError,
    HumanApprovalNotEligibleError,
    HumanApprovalNotFoundError,
    HumanApprovalPersistenceError,
    HumanApprovalValidationError,
)
from model_artifacts.errors import (
    ArtifactNotFoundError,
    ModelArtifactError,
    ModelArtifactValidationError,
    ModelVersionNotFoundError,
    RegisteredModelNotFoundError,
)
from orchestration.errors import OrchestrationError, OrchestrationValidationError
from pipeline_runs.errors import (
    PipelineRunConflictError,
    PipelineRunError,
    PipelineRunNotFoundError,
    PipelineRunPersistenceError,
    PipelineRunValidationError,
)
from quality_gate.errors import (
    QualityGateConflictError,
    QualityGateError,
    QualityGateNotFoundError,
    QualityGatePersistenceError,
    QualityGateValidationError,
)
from storage.client import StorageError
from storage.config import StorageConfigurationError
from tracking.errors import (
    ExperimentNotFoundError,
    RunNotFoundError,
    TrackingConfigurationError,
    TrackingError,
    TrackingUnavailableError,
    TrackingValidationError,
)

# Ordre : types les plus spécifiques d'abord pour ``map_domain_exception``.
# Includes Pipeline API (Houda) and Human Approval / Quality Gate (Sabrine).
_DOMAIN_MAP: tuple[tuple[type[BaseException], int, str], ...] = (
    (DatasetNotFoundError, 404, "not_found"),
    (ExperimentNotFoundError, 404, "not_found"),
    (RunNotFoundError, 404, "not_found"),
    (ArtifactNotFoundError, 404, "not_found"),
    (RegisteredModelNotFoundError, 404, "not_found"),
    (ModelVersionNotFoundError, 404, "not_found"),
    (HumanApprovalNotFoundError, 404, "not_found"),
    (PipelineRunNotFoundError, 404, "not_found"),
    (QualityGateNotFoundError, 404, "not_found"),
    (DatasetConflictError, 409, "conflict"),
    (DatasetIntegrityError, 409, "integrity_error"),
    (HumanApprovalConflictError, 409, "conflict"),
    (PipelineRunConflictError, 409, "conflict"),
    (QualityGateConflictError, 409, "conflict"),
    (HumanApprovalNotEligibleError, 409, "not_eligible"),
    (DatasetValidationError, 422, "validation_error"),
    (TrackingValidationError, 422, "validation_error"),
    (ModelArtifactValidationError, 422, "validation_error"),
    (HumanApprovalValidationError, 422, "validation_error"),
    (PipelineRunValidationError, 422, "validation_error"),
    (OrchestrationValidationError, 422, "validation_error"),
    (QualityGateValidationError, 422, "validation_error"),
    (DatasetRegistrationError, 500, "registration_failed"),
    (DatabaseConfigurationError, 503, "configuration_error"),
    (StorageConfigurationError, 503, "configuration_error"),
    (TrackingConfigurationError, 503, "configuration_error"),
    (DatabaseConnectionError, 503, "dependency_unavailable"),
    (StorageError, 503, "dependency_unavailable"),
    (TrackingUnavailableError, 503, "dependency_unavailable"),
    (HumanApprovalPersistenceError, 503, "dependency_unavailable"),
    (DatasetRepositoryError, 500, "internal_error"),
    (DatasetServiceError, 500, "internal_error"),
    (TrackingError, 500, "internal_error"),
    (ModelArtifactError, 500, "internal_error"),
    (PipelineRunPersistenceError, 500, "internal_error"),
    (QualityGatePersistenceError, 500, "internal_error"),
    (PipelineRunError, 500, "internal_error"),
    (OrchestrationError, 500, "internal_error"),
    (QualityGateError, 500, "internal_error"),
)


def map_domain_exception(exc: BaseException) -> tuple[int, ErrorBody] | None:
    """Retourne ``(status, body)`` si ``exc`` est une erreur métier connue."""
    for exc_type, status, code in _DOMAIN_MAP:
        if isinstance(exc, exc_type):
            message = str(exc).strip() or exc_type.__name__
            return status, ErrorBody(error=code, message=message)
    return None


async def domain_exception_handler(
    _request: Request,
    exc: Exception,
) -> JSONResponse:
    """Handler FastAPI pour toutes les exceptions métier enregistrées."""
    mapped = map_domain_exception(exc)
    if mapped is None:
        body = ErrorBody(
            error="internal_error",
            message="Erreur interne inattendue.",
        )
        return JSONResponse(status_code=500, content=body.model_dump())
    status_code, body = mapped
    return JSONResponse(status_code=status_code, content=body.model_dump())


def register_exception_handlers(app: FastAPI) -> None:
    """Enregistre un handler par type d'exception métier."""
    seen: set[type[BaseException]] = set()
    for exc_type, _, _ in _DOMAIN_MAP:
        if exc_type in seen:
            continue
        seen.add(exc_type)
        app.add_exception_handler(exc_type, domain_exception_handler)
