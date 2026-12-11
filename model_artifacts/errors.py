"""Exceptions métier du module Model & Artifact Management.

Ces erreurs encapsulent les échecs de validation et d'accès aux
artefacts / modèles / Model Registry via le Tracking Server MLflow.
Elles ne reprennent jamais un secret ni une URI contenant un userinfo
sensible.
"""

from __future__ import annotations


class ModelArtifactError(Exception):
    """Échec générique du module Model & Artifact Management.

    L'exception d'origine du SDK reste accessible via ``__cause__``
    lorsqu'elle existe.
    """


class ModelArtifactValidationError(ModelArtifactError):
    """Les arguments fournis ne respectent pas le contrat du module."""


class ArtifactNotFoundError(ModelArtifactError):
    """Aucun artefact ne correspond au chemin demandé pour le run."""


class RegisteredModelNotFoundError(ModelArtifactError):
    """Aucun modèle enregistré ne correspond au nom demandé."""


class ModelVersionNotFoundError(ModelArtifactError):
    """Aucune version de modèle ne correspond au nom/version ou alias."""
