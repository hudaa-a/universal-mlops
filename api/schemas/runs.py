"""Schémas Pydantic pour les runs et le logging de métadonnées."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class StartRunRequest(BaseModel):
    """Création de run : exactement un sélecteur d'expérience (validé côté tracking)."""

    model_config = ConfigDict(extra="forbid")

    experiment_id: str | None = None
    experiment_name: str | None = None
    run_name: str | None = None
    tags: dict[str, str] | None = None


class SearchRunsRequest(BaseModel):
    """Recherche de runs dans une ou plusieurs expériences."""

    model_config = ConfigDict(extra="forbid")

    experiment_ids: list[str] = Field(..., min_length=1)
    filter_string: str = ""
    max_results: int = Field(default=1000, ge=1)
    order_by: list[str] | None = None


class EndRunRequest(BaseModel):
    """Terminaison d'un run (statuts terminaux uniquement)."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["FINISHED", "FAILED", "KILLED"] = "FINISHED"


class LogParamsRequest(BaseModel):
    """Paramètre unique (key/value) ou lot (params)."""

    model_config = ConfigDict(extra="forbid")

    key: str | None = None
    value: str | None = None
    params: dict[str, str] | None = None

    @model_validator(mode="after")
    def _require_single_or_batch(self) -> LogParamsRequest:
        has_key = self.key is not None
        has_value = self.value is not None
        has_batch = self.params is not None
        if has_batch and (has_key or has_value):
            raise ValueError(
                "Fournir soit key/value, soit params, pas les deux."
            )
        if has_batch:
            if len(self.params) == 0:
                raise ValueError("params ne peut pas être vide.")
            return self
        if not has_key or not has_value:
            raise ValueError("Fournir key et value, ou le dictionnaire params.")
        return self


class LogMetricsRequest(BaseModel):
    """Métrique unique ou lot (metrics)."""

    model_config = ConfigDict(extra="forbid")

    key: str | None = None
    value: float | None = None
    timestamp: int | None = None
    step: int | None = None
    metrics: dict[str, float] | None = None

    @model_validator(mode="after")
    def _require_single_or_batch(self) -> LogMetricsRequest:
        has_key = self.key is not None
        has_value = self.value is not None
        has_batch = self.metrics is not None
        if has_batch and (has_key or has_value):
            raise ValueError(
                "Fournir soit key/value, soit metrics, pas les deux."
            )
        if has_batch:
            if self.timestamp is not None:
                raise ValueError(
                    "timestamp n'est autorisé que pour une métrique unique."
                )
            if len(self.metrics) == 0:
                raise ValueError("metrics ne peut pas être vide.")
            return self
        if not has_key or not has_value:
            raise ValueError(
                "Fournir key et value, ou le dictionnaire metrics."
            )
        return self


class LogTagsRequest(BaseModel):
    """Tag unique (key/value) ou lot (tags)."""

    model_config = ConfigDict(extra="forbid")

    key: str | None = None
    value: str | None = None
    tags: dict[str, str] | None = None

    @model_validator(mode="after")
    def _require_single_or_batch(self) -> LogTagsRequest:
        has_key = self.key is not None
        has_value = self.value is not None
        has_batch = self.tags is not None
        if has_batch and (has_key or has_value):
            raise ValueError(
                "Fournir soit key/value, soit tags, pas les deux."
            )
        if has_batch:
            if len(self.tags) == 0:
                raise ValueError("tags ne peut pas être vide.")
            return self
        if not has_key or not has_value:
            raise ValueError("Fournir key et value, ou le dictionnaire tags.")
        return self


class RunInfoResponse(BaseModel):
    """Métadonnées d'un run."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    experiment_id: str
    run_name: str | None = None
    status: str | None = None
    start_time: int | None = None
    end_time: int | None = None
    artifact_uri: str | None = None
    lifecycle_stage: str | None = None


class RunDataResponse(BaseModel):
    """Params, métriques et tags d'un run."""

    model_config = ConfigDict(extra="forbid")

    params: dict[str, str] = Field(default_factory=dict)
    metrics: dict[str, float] = Field(default_factory=dict)
    tags: dict[str, str] = Field(default_factory=dict)


class RunResponse(BaseModel):
    """Run sérialisé."""

    model_config = ConfigDict(extra="forbid")

    info: RunInfoResponse
    data: RunDataResponse
