"""Routeur HTTP des runs MLflow et du logging de métadonnées."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Response, status

from api.dependencies import provide_mlflow_settings
from api.schemas.runs import (
    EndRunRequest,
    LogMetricsRequest,
    LogParamsRequest,
    LogTagsRequest,
    RunResponse,
    SearchRunsRequest,
    StartRunRequest,
)
from api.serializers import serialize_run
from tracking import (
    end_run,
    get_run,
    log_metric,
    log_metrics,
    log_param,
    log_params,
    search_runs,
    set_tag,
    set_tags,
    start_run,
)
from tracking.config import MlflowSettings

router = APIRouter(prefix="/runs", tags=["runs"])


@router.post(
    "",
    response_model=RunResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Démarrer un run",
)
def post_run(
    body: StartRunRequest,
    settings: MlflowSettings = Depends(provide_mlflow_settings),
) -> RunResponse:
    run = start_run(
        experiment_id=body.experiment_id,
        experiment_name=body.experiment_name,
        run_name=body.run_name,
        tags=body.tags,
        settings=settings,
    )
    return RunResponse.model_validate(serialize_run(run))


@router.post(
    "/search",
    response_model=list[RunResponse],
    summary="Rechercher des runs",
)
def post_search_runs(
    body: SearchRunsRequest,
    settings: MlflowSettings = Depends(provide_mlflow_settings),
) -> list[RunResponse]:
    runs = search_runs(
        body.experiment_ids,
        filter_string=body.filter_string,
        max_results=body.max_results,
        order_by=body.order_by,
        settings=settings,
    )
    return [RunResponse.model_validate(serialize_run(run)) for run in runs]


@router.get(
    "/{run_id}",
    response_model=RunResponse,
    summary="Lire un run",
)
def get_run_by_id(
    run_id: str,
    settings: MlflowSettings = Depends(provide_mlflow_settings),
) -> RunResponse:
    run = get_run(run_id, settings=settings)
    return RunResponse.model_validate(serialize_run(run))


@router.post(
    "/{run_id}/end",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Terminer un run",
    response_class=Response,
)
def post_end_run(
    run_id: str,
    body: EndRunRequest,
    settings: MlflowSettings = Depends(provide_mlflow_settings),
) -> Response:
    end_run(run_id, status=body.status, settings=settings)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post(
    "/{run_id}/params",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Enregistrer un ou plusieurs paramètres",
    response_class=Response,
)
def post_run_params(
    run_id: str,
    body: LogParamsRequest,
    settings: MlflowSettings = Depends(provide_mlflow_settings),
) -> Response:
    if body.params is not None:
        log_params(run_id, body.params, settings=settings)
    else:
        assert body.key is not None and body.value is not None
        log_param(run_id, body.key, body.value, settings=settings)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post(
    "/{run_id}/metrics",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Enregistrer une ou plusieurs métriques",
    response_class=Response,
)
def post_run_metrics(
    run_id: str,
    body: LogMetricsRequest,
    settings: MlflowSettings = Depends(provide_mlflow_settings),
) -> Response:
    if body.metrics is not None:
        log_metrics(
            run_id,
            body.metrics,
            step=body.step,
            settings=settings,
        )
    else:
        assert body.key is not None and body.value is not None
        log_metric(
            run_id,
            body.key,
            body.value,
            timestamp=body.timestamp,
            step=body.step,
            settings=settings,
        )
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post(
    "/{run_id}/tags",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Enregistrer un ou plusieurs tags",
    response_class=Response,
)
def post_run_tags(
    run_id: str,
    body: LogTagsRequest,
    settings: MlflowSettings = Depends(provide_mlflow_settings),
) -> Response:
    if body.tags is not None:
        set_tags(run_id, body.tags, settings=settings)
    else:
        assert body.key is not None and body.value is not None
        set_tag(run_id, body.key, body.value, settings=settings)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
