"""Endpoints HTTP pour l'exécution et le suivi des pipelines."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query, status

from api.dependencies import (
    provide_minio_settings,
    provide_mlflow_settings,
    provide_postgres_settings,
)
from api.schemas.pipelines import (
    PipelineRunCreateRequest,
    PipelineRunListResponse,
    PipelineRunResponse,
    PipelineRunSummary,
)
from db.config import PostgresSettings
from orchestration.state import PipelineResult
from pipeline_runs import (
    StoredPipelineRun,
    execute_pipeline_run,
    get_pipeline_run,
    list_pipeline_runs,
)
from storage.config import MinioSettings
from tracking.config import MlflowSettings

router = APIRouter(prefix="/pipelines/runs", tags=["pipelines"])


def _result_to_response(
    result: PipelineResult,
    *,
    created_at=None,
    updated_at=None,
) -> PipelineRunResponse:
    return PipelineRunResponse(
        pipeline_run_id=result.pipeline_run_id,
        status=result.status,
        stopped_at=result.stopped_at,
        data_result=result.data_result,
        training_result=result.training_result,
        qa_report=result.qa_report,
        quality_gate=result.quality_gate,
        node_meta=list(result.node_meta),
        started_at=result.started_at,
        finished_at=result.finished_at,
        created_at=created_at,
        updated_at=updated_at,
    )


def _stored_to_response(stored: StoredPipelineRun) -> PipelineRunResponse:
    if stored.result is not None:
        return _result_to_response(
            stored.result,
            created_at=stored.created_at,
            updated_at=stored.updated_at,
        )
    return PipelineRunResponse(
        pipeline_run_id=stored.pipeline_run_id,
        status=stored.status,  # type: ignore[arg-type]
        stopped_at=stored.stopped_at,  # type: ignore[arg-type]
        started_at=stored.started_at,
        finished_at=stored.finished_at,
        created_at=stored.created_at,
        updated_at=stored.updated_at,
    )


def _stored_to_summary(stored: StoredPipelineRun) -> PipelineRunSummary:
    return PipelineRunSummary(
        pipeline_run_id=stored.pipeline_run_id,
        status=stored.status,  # type: ignore[arg-type]
        stopped_at=stored.stopped_at,  # type: ignore[arg-type]
        started_at=stored.started_at,
        finished_at=stored.finished_at,
        created_at=stored.created_at,
        updated_at=stored.updated_at,
    )


@router.post(
    "",
    response_model=PipelineRunResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Exécuter un pipeline (synchrone)",
)
def post_pipeline_run(
    body: PipelineRunCreateRequest,
    postgres_settings: PostgresSettings = Depends(provide_postgres_settings),
    minio_settings: MinioSettings = Depends(provide_minio_settings),
    mlflow_settings: MlflowSettings = Depends(provide_mlflow_settings),
) -> PipelineRunResponse:
    result = execute_pipeline_run(
        body,
        postgres_settings=postgres_settings,
        minio_settings=minio_settings,
        mlflow_settings=mlflow_settings,
    )
    stored = get_pipeline_run(
        result.pipeline_run_id,
        postgres_settings=postgres_settings,
    )
    return _stored_to_response(stored)


@router.get(
    "",
    response_model=PipelineRunListResponse,
    summary="Lister les exécutions récentes",
)
def get_pipeline_runs(
    limit: int = Query(default=50, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    postgres_settings: PostgresSettings = Depends(provide_postgres_settings),
) -> PipelineRunListResponse:
    rows = list_pipeline_runs(
        limit=limit,
        offset=offset,
        postgres_settings=postgres_settings,
    )
    return PipelineRunListResponse(
        items=[_stored_to_summary(row) for row in rows],
        limit=limit,
        offset=offset,
    )


@router.get(
    "/{pipeline_run_id}",
    response_model=PipelineRunResponse,
    summary="Lire une exécution de pipeline",
)
def get_pipeline_run_by_id(
    pipeline_run_id: str,
    postgres_settings: PostgresSettings = Depends(provide_postgres_settings),
) -> PipelineRunResponse:
    stored = get_pipeline_run(
        pipeline_run_id,
        postgres_settings=postgres_settings,
    )
    return _stored_to_response(stored)
