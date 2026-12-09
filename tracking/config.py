"""Lecture de la configuration client MLflow depuis l'environnement.

Le contrat s'aligne sur ``.env.example`` et ``docs/mlflow.md`` :

- ``MLFLOW_TRACKING_URI`` : URL HTTP(S) du Tracking Server
  (hôte Windows : ``http://127.0.0.1:5000`` ;
  réseau Compose : ``http://mlflow:5000``).

Cette fonction ne lit pas le fichier ``.env``. L'appelant le charge
avant, comme pour ``db.get_settings()`` et ``storage.get_settings()``.

Les identifiants PostgreSQL / MinIO du service ``mlflow`` restent
côté conteneur : le client hôte n'en a pas besoin (artefacts proxifiés).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from urllib.parse import urlparse

from tracking.errors import TrackingConfigurationError

__all__ = [
    "MlflowSettings",
    "TrackingConfigurationError",
    "get_settings",
    "validate_tracking_uri",
]


@dataclass(frozen=True)
class MlflowSettings:
    """Paramètres Tracking déjà validés.

    Aucun secret client n'est requis par l'infrastructure actuelle
    (Tracking HTTP sans authentification sur localhost). Si des
    identifiants sont ajoutés plus tard, les déclarer avec
    ``repr=False``.
    """

    tracking_uri: str

    def client_kwargs(self) -> dict[str, object]:
        """Arguments attendus par ``mlflow.tracking.MlflowClient``."""
        return {"tracking_uri": self.tracking_uri}


def get_settings() -> MlflowSettings:
    """Construit ``MlflowSettings`` à partir des variables du processus.

    ``MLFLOW_TRACKING_URI`` est obligatoire. Elle doit être une URL
    ``http`` ou ``https`` avec un hôte non vide.

    Cette fonction ne lit pas le fichier ``.env`` et ne modifie pas
    la configuration globale Fluent API de MLflow.
    """
    raw_uri = _required_text("MLFLOW_TRACKING_URI")
    return MlflowSettings(tracking_uri=validate_tracking_uri(raw_uri))


def validate_tracking_uri(tracking_uri: str) -> str:
    """Refuse une URI Tracking vide ou non HTTP(S).

    Le message d'erreur ne recopie pas l'URI complète lorsqu'elle
    pourrait contenir des identifiants utilisateur (userinfo).
    """
    if tracking_uri is None or not str(tracking_uri).strip():
        raise TrackingConfigurationError(
            "MLFLOW_TRACKING_URI est absente ou vide."
        )
    uri = str(tracking_uri).strip()
    parsed = urlparse(uri)
    if parsed.scheme not in {"http", "https"}:
        raise TrackingConfigurationError(
            "MLFLOW_TRACKING_URI doit utiliser le schéma http ou https."
        )
    if not parsed.netloc:
        raise TrackingConfigurationError(
            "MLFLOW_TRACKING_URI doit inclure un hôte non vide."
        )
    return uri


def _required_text(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise TrackingConfigurationError(
            f"Variable d'environnement absente ou vide : {name}."
        )
    return value
