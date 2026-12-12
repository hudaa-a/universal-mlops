"""Exceptions métier du module Tracking.

Ces erreurs encapsulent les échecs de configuration, de validation et
d'accès au Tracking Server MLflow. Elles ne reprennent jamais un secret
ni une URI contenant un userinfo sensible.
"""

from __future__ import annotations

from typing import Iterable, NoReturn

from mlflow.exceptions import MlflowException
from requests import exceptions as requests_exceptions

__all__ = [
    "ExperimentNotFoundError",
    "RunNotFoundError",
    "TrackingConfigurationError",
    "TrackingError",
    "TrackingUnavailableError",
    "TrackingValidationError",
    "is_tracking_unavailable",
    "reraise_mlflow_failure",
]


class TrackingError(Exception):
    """Échec générique du client Tracking MLflow.

    L'exception d'origine du SDK reste accessible via ``__cause__``
    lorsqu'elle existe.
    """


class TrackingConfigurationError(TrackingError):
    """Les variables d'environnement ne permettent pas d'ouvrir le Tracking.

    Le message cite le nom de la variable concernée, jamais un secret.
    """


class TrackingValidationError(TrackingError):
    """Les arguments fournis ne respectent pas le contrat du module Tracking."""


class ExperimentNotFoundError(TrackingError):
    """Aucune expérience ne correspond à l'identifiant ou au nom demandé."""


class RunNotFoundError(TrackingError):
    """Aucun run ne correspond à l'identifiant demandé."""


class TrackingUnavailableError(TrackingError):
    """Le Tracking Server MLflow est injoignable ou temporairement indisponible.

    Réservé aux échecs de transport / connectivité et aux réponses
    serveur 502–504 / ``TEMPORARILY_UNAVAILABLE``. Les erreurs internes
    MLflow restent des ``TrackingError``.
    """


_UNAVAILABLE_ERROR_CODES = frozenset(
    {
        "TEMPORARILY_UNAVAILABLE",
        "DEADLINE_EXCEEDED",
    }
)
_UNAVAILABLE_HTTP_STATUSES = frozenset({502, 503, 504})

# Marqueurs issus des encapsulations MLflow (rest_utils) : ConnectionError
# est souvent enveloppé SANS ``__cause__``, uniquement dans le message.
# Ne pas utiliser « max retries exceeded » : ce texte apparaît aussi après
# épuisement des retries sur des HTTP 500 (serveur joignable).
_TRANSPORT_MESSAGE_MARKERS = (
    "failed with timeout exception",
    "connection refused",
    "connection aborted",
    "connection reset",
    "failed to establish a new connection",
    "name or service not known",
    "nodename nor servname",
    "temporary failure in name resolution",
    "network is unreachable",
    "nodename not known",
)


def _iter_exception_chain(exc: BaseException) -> Iterable[BaseException]:
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        yield current
        seen.add(id(current))
        current = current.__cause__ or current.__context__


def is_tracking_unavailable(exc: BaseException) -> bool:
    """True si ``exc`` indique une indisponibilité du Tracking Server.

    Critères retenus (MLflow 3.18.1) :

    - ``requests`` ``Timeout`` / ``ConnectionError`` dans la chaîne ;
    - ``ConnectionRefusedError`` / reset / ``TimeoutError`` ;
    - ``MlflowException.error_code`` ``TEMPORARILY_UNAVAILABLE`` ou
      ``DEADLINE_EXCEEDED`` ;
    - ``get_http_status_code()`` in {502, 503, 504} ;
    - message MLflow de transport sans ``__cause__`` (connection refused).

    Non classés comme indisponibilité : 4xx métier, ``INTERNAL_ERROR``
    sans marqueur transport, validation, not-found, already-exists,
    retries épuisés sur HTTP 500 (``Max retries exceeded`` /
    ``too many 500 error responses``).
    """
    for item in _iter_exception_chain(exc):
        if isinstance(
            item,
            (
                requests_exceptions.Timeout,
                requests_exceptions.ConnectionError,
                ConnectionRefusedError,
                ConnectionResetError,
                BrokenPipeError,
                TimeoutError,
            ),
        ):
            return True

        if not isinstance(item, MlflowException):
            continue

        code = str(getattr(item, "error_code", "") or "")
        if code in _UNAVAILABLE_ERROR_CODES:
            return True

        try:
            status = item.get_http_status_code()
        except Exception:
            status = None
        if status in _UNAVAILABLE_HTTP_STATUSES:
            return True

        message = str(item).lower()
        if "failed with timeout exception" in message:
            return True
        if "failed with exception" in message and any(
            marker in message for marker in _TRANSPORT_MESSAGE_MARKERS
        ):
            return True
        if any(
            marker in message
            for marker in (
                "connection refused",
                "failed to establish a new connection",
            )
        ):
            # Couvre les messages sans préfixe exact « failed with exception ».
            return True

    return False


def reraise_mlflow_failure(
    exc: BaseException,
    *,
    failure_message: str,
) -> NoReturn:
    """Releve ``TrackingUnavailableError`` ou ``TrackingError``. Ne retourne jamais.

    Le message public d'indisponibilité est fixe (pas d'URI). ``failure_message``
    sert uniquement aux erreurs internes.
    """
    if is_tracking_unavailable(exc):
        raise TrackingUnavailableError(
            "Tracking Server MLflow indisponible."
        ) from exc
    raise TrackingError(failure_message) from exc
