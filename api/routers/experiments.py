"""Routeur HTTP des expériences MLflow."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query, status

from api.dependencies import provide_mlflow_settings
from api.schemas.experiments import (
    CreateExperimentRequest,
    EnsureExperimentRequest,
    ExperimentIdResponse,
    ExperimentResponse,
)
from api.serializers import serialize_experiment
from tracking import (
    create_experiment,
    ensure_experiment,
    get_experiment,
    get_experiment_by_name,
    search_experiments,
)
from tracking.config import MlflowSettings
from tracking.errors import ExperimentNotFoundError

router = APIRouter(prefix="/experiments", tags=["experiments"])


@router.post(
    "",
    response_model=ExperimentIdResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Créer une expérience",
)
def post_experiment(
    body: CreateExperimentRequest,
    settings: MlflowSettings = Depends(provide_mlflow_settings),
) -> ExperimentIdResponse:
    experiment_id = create_experiment(
        body.name,
        artifact_location=body.artifact_location,
        tags=body.tags,
        settings=settings,
    )
    return ExperimentIdResponse(experiment_id=experiment_id)


@router.post(
    "/ensure",
    response_model=ExperimentIdResponse,
    summary="Assurer l'existence d'une expérience",
)
def post_ensure_experiment(
    body: EnsureExperimentRequest,
    settings: MlflowSettings = Depends(provide_mlflow_settings),
) -> ExperimentIdResponse:
    experiment_id = ensure_experiment(
        body.name,
        tags=body.tags,
        settings=settings,
    )
    return ExperimentIdResponse(experiment_id=experiment_id)


@router.get(
    "",
    response_model=list[ExperimentResponse],
    summary="Rechercher des expériences",
)
def list_experiments(
    filter_string: str = Query(default=""),
    max_results: int = Query(default=1000, ge=1),
    settings: MlflowSettings = Depends(provide_mlflow_settings),
) -> list[ExperimentResponse]:
    experiments = search_experiments(
        filter_string=filter_string,
        max_results=max_results,
        settings=settings,
    )
    return [
        ExperimentResponse.model_validate(serialize_experiment(item))
        for item in experiments
    ]


@router.get(
    "/by-name/{name}",
    response_model=ExperimentResponse,
    summary="Lire une expérience par nom",
)
def get_experiment_named(
    name: str,
    settings: MlflowSettings = Depends(provide_mlflow_settings),
) -> ExperimentResponse:
    experiment = get_experiment_by_name(name, settings=settings)
    if experiment is None:
        raise ExperimentNotFoundError(
            f"Aucune expérience pour le nom {name!r}."
        )
    return ExperimentResponse.model_validate(serialize_experiment(experiment))


@router.get(
    "/{experiment_id}",
    response_model=ExperimentResponse,
    summary="Lire une expérience par identifiant",
)
def get_experiment_by_id(
    experiment_id: str,
    settings: MlflowSettings = Depends(provide_mlflow_settings),
) -> ExperimentResponse:
    experiment = get_experiment(experiment_id, settings=settings)
    return ExperimentResponse.model_validate(serialize_experiment(experiment))
