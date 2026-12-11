"""Routeur HTTP du Model Registry MLflow (modèles, versions, alias).

Couche d'adaptation uniquement : appelle ``model_artifacts.registry`` /
``register_logged_model`` n'est pas dupliqué ici (voir routeur artifacts).
Aucun ``MlflowClient`` ni accès MinIO/PostgreSQL.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query, Response, status

from api.dependencies import provide_mlflow_settings
from api.schemas.registry import (
    CreateModelVersionRequest,
    CreateRegisteredModelRequest,
    EnsureRegisteredModelRequest,
    ModelVersionListResponse,
    ModelVersionResponse,
    RegisteredModelListResponse,
    RegisteredModelResponse,
    SetModelAliasRequest,
)
from api.serializers import (
    serialize_model_version,
    serialize_registered_model,
)
from model_artifacts import (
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
)
from tracking.config import MlflowSettings

router = APIRouter(prefix="/registered-models", tags=["registry"])


@router.post(
    "",
    response_model=RegisteredModelResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Créer un modèle enregistré",
)
def post_registered_model(
    body: CreateRegisteredModelRequest,
    settings: MlflowSettings = Depends(provide_mlflow_settings),
) -> RegisteredModelResponse:
    model = create_registered_model(
        body.name,
        tags=body.tags,
        description=body.description,
        settings=settings,
    )
    return RegisteredModelResponse.model_validate(
        serialize_registered_model(model)
    )


@router.post(
    "/ensure",
    response_model=RegisteredModelResponse,
    summary="Assurer l'existence d'un modèle enregistré",
)
def post_ensure_registered_model(
    body: EnsureRegisteredModelRequest,
    settings: MlflowSettings = Depends(provide_mlflow_settings),
) -> RegisteredModelResponse:
    model = ensure_registered_model(
        body.name,
        tags=body.tags,
        description=body.description,
        settings=settings,
    )
    return RegisteredModelResponse.model_validate(
        serialize_registered_model(model)
    )


@router.get(
    "",
    response_model=RegisteredModelListResponse,
    summary="Rechercher des modèles enregistrés",
)
def get_registered_models(
    filter_string: str = Query(default=""),
    max_results: int = Query(default=100, ge=1, le=10000),
    settings: MlflowSettings = Depends(provide_mlflow_settings),
) -> RegisteredModelListResponse:
    models = search_registered_models(
        filter_string=filter_string,
        max_results=max_results,
        settings=settings,
    )
    return RegisteredModelListResponse(
        items=[
            RegisteredModelResponse.model_validate(
                serialize_registered_model(model)
            )
            for model in models
        ]
    )


@router.get(
    "/{name}",
    response_model=RegisteredModelResponse,
    summary="Lire un modèle enregistré",
)
def get_registered_model_by_name(
    name: str,
    settings: MlflowSettings = Depends(provide_mlflow_settings),
) -> RegisteredModelResponse:
    model = get_registered_model(name, settings=settings)
    return RegisteredModelResponse.model_validate(
        serialize_registered_model(model)
    )


@router.post(
    "/{name}/versions",
    response_model=ModelVersionResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Créer une version (source runs:/ uniquement)",
)
def post_model_version(
    name: str,
    body: CreateModelVersionRequest,
    settings: MlflowSettings = Depends(provide_mlflow_settings),
) -> ModelVersionResponse:
    version = create_model_version(
        name,
        body.source,
        run_id=body.run_id,
        tags=body.tags,
        description=body.description,
        await_creation_for=body.await_creation_for,
        settings=settings,
    )
    return ModelVersionResponse.model_validate(
        serialize_model_version(version)
    )


@router.get(
    "/{name}/versions",
    response_model=ModelVersionListResponse,
    summary="Lister / rechercher les versions d'un modèle",
)
def get_model_versions(
    name: str,
    filter_string: str | None = Query(
        default=None,
        description=(
            "Filtre MLflow optionnel. Par défaut : name='<name>' "
            "pour restreindre au modèle de l'URL."
        ),
    ),
    max_results: int = Query(default=100, ge=1, le=10000),
    order_by: list[str] | None = Query(default=None),
    settings: MlflowSettings = Depends(provide_mlflow_settings),
) -> ModelVersionListResponse:
    resolved_filter = (
        filter_string
        if filter_string is not None
        else f"name='{name}'"
    )
    versions = search_model_versions(
        filter_string=resolved_filter,
        max_results=max_results,
        order_by=order_by,
        settings=settings,
    )
    return ModelVersionListResponse(
        items=[
            ModelVersionResponse.model_validate(
                serialize_model_version(version)
            )
            for version in versions
        ]
    )


@router.get(
    "/{name}/versions/{version}",
    response_model=ModelVersionResponse,
    summary="Lire une version de modèle",
)
def get_model_version_by_name_and_number(
    name: str,
    version: str,
    settings: MlflowSettings = Depends(provide_mlflow_settings),
) -> ModelVersionResponse:
    mv = get_model_version(name, version, settings=settings)
    return ModelVersionResponse.model_validate(serialize_model_version(mv))


@router.put(
    "/{name}/aliases/{alias}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Associer un alias à une version",
    response_class=Response,
)
def put_model_alias(
    name: str,
    alias: str,
    body: SetModelAliasRequest,
    settings: MlflowSettings = Depends(provide_mlflow_settings),
) -> Response:
    set_model_alias(
        name,
        alias,
        body.version,
        settings=settings,
    )
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get(
    "/{name}/aliases/{alias}",
    response_model=ModelVersionResponse,
    summary="Résoudre un alias vers une version",
)
def get_model_alias(
    name: str,
    alias: str,
    settings: MlflowSettings = Depends(provide_mlflow_settings),
) -> ModelVersionResponse:
    mv = get_model_version_by_alias(name, alias, settings=settings)
    return ModelVersionResponse.model_validate(serialize_model_version(mv))


@router.delete(
    "/{name}/aliases/{alias}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Supprimer un alias",
    response_class=Response,
)
def delete_model_alias_endpoint(
    name: str,
    alias: str,
    settings: MlflowSettings = Depends(provide_mlflow_settings),
) -> Response:
    delete_model_alias(name, alias, settings=settings)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
