"""Construction du client Tracking MLflow (MlflowClient).

Le client parle uniquement au Tracking Server via ``MLFLOW_TRACKING_URI``.
Il n'ouvre pas de connexion PostgreSQL ni MinIO : les artefacts restent
proxifiés par le serveur (voir ``docs/mlflow.md``).
"""

from __future__ import annotations

from mlflow.tracking import MlflowClient

from tracking.config import MlflowSettings, get_settings
from tracking.errors import TrackingConfigurationError, reraise_mlflow_failure


def get_tracking_client(
    settings: MlflowSettings | None = None,
) -> MlflowClient:
    """Construit un ``MlflowClient`` à partir de la configuration résolue.

    Comportement :

    1. Utilise ``settings`` s'il est fourni, sinon ``get_settings()``.
    2. Instancie ``MlflowClient(tracking_uri=...)`` sans appeler
       ``mlflow.set_tracking_uri`` (pas d'état Fluent global).
    3. En cas d'échec d'initialisation du SDK, lève ``TrackingError``
       (ou ``TrackingUnavailableError`` si transport) en conservant
       l'exception d'origine dans ``__cause__``.

    ``TrackingConfigurationError`` (URI absente / invalide) se propage
    sans être encapsulée.
    """
    try:
        resolved = get_settings() if settings is None else settings
    except TrackingConfigurationError:
        raise

    try:
        return MlflowClient(**resolved.client_kwargs())
    except TrackingConfigurationError:
        raise
    except Exception as exc:
        reraise_mlflow_failure(
            exc,
            failure_message=(
                "Initialisation du client MLflow Tracking impossible."
            ),
        )
