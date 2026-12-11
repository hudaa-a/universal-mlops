"""Schémas Pydantic partagés (erreurs, santé, préparation)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ErrorBody(BaseModel):
    """Corps d'erreur HTTP uniforme."""

    model_config = ConfigDict(extra="forbid")

    error: str = Field(..., description="Code machine stable.")
    message: str = Field(..., description="Message sûr, sans secret.")


class HealthResponse(BaseModel):
    """Réponse de liveness."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok"] = "ok"


class ReadyResponse(BaseModel):
    """État de préparation des dépendances externes.

    Chaque clé vaut ``ok`` ou ``unavailable``. Aucune URI ni secret.
    """

    model_config = ConfigDict(extra="forbid")

    postgres: Literal["ok", "unavailable"]
    minio: Literal["ok", "unavailable"]
    mlflow: Literal["ok", "unavailable"]
