"""Exceptions métier du module Tracking.

Ces erreurs encapsulent les échecs de configuration, de validation et
d'accès au Tracking Server MLflow. Elles ne reprennent jamais un secret
ni une URI contenant un userinfo sensible.
"""

from __future__ import annotations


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
