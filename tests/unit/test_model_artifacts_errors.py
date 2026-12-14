"""Tests unitaires de la hiérarchie d'exceptions Model & Artifact."""

from __future__ import annotations

import pytest

from model_artifacts.errors import (
    ArtifactNotFoundError,
    ModelArtifactError,
    ModelArtifactValidationError,
    ModelVersionNotFoundError,
    RegisteredModelNotFoundError,
)


def test_model_artifact_error_is_base_exception():
    """ModelArtifactError dérive de Exception."""
    assert issubclass(ModelArtifactError, Exception)


@pytest.mark.parametrize(
    "exc_type",
    [
        ModelArtifactValidationError,
        ArtifactNotFoundError,
        RegisteredModelNotFoundError,
        ModelVersionNotFoundError,
    ],
)
def test_domain_errors_inherit_model_artifact_error(exc_type):
    """Toutes les erreurs métier dérivent de ModelArtifactError."""
    assert issubclass(exc_type, ModelArtifactError)


def test_validation_error_message_is_meaningful():
    """Le message cite le contrat, sans secret."""
    exc = ModelArtifactValidationError(
        "URI source refusée : seuls les schémas runs:/ sont acceptés."
    )
    assert "runs:/" in str(exc)
    assert "password" not in str(exc).lower()
    assert "secret" not in str(exc).lower()


def test_not_found_messages_are_distinct():
    """Messages distincts pour artefact, modèle enregistré et version."""
    artifact = ArtifactNotFoundError("Artefact introuvable : reports/a.txt.")
    registered = RegisteredModelNotFoundError(
        "Modèle enregistré introuvable : demo-model."
    )
    version = ModelVersionNotFoundError(
        "Version de modèle introuvable : demo-model v3."
    )
    assert "Artefact" in str(artifact)
    assert "enregistré" in str(registered)
    assert "Version" in str(version)


def test_exception_chaining_preserves_cause():
    """raise ... from conserve __cause__ pour le diagnostic."""
    original = ValueError("sdk failure")
    try:
        try:
            raise original
        except ValueError as exc:
            raise ModelArtifactError(
                "Logging d'artefact MLflow impossible."
            ) from exc
    except ModelArtifactError as wrapped:
        assert wrapped.__cause__ is original
        assert "Logging" in str(wrapped)


def test_validation_error_is_catchable_as_model_artifact_error():
    """Un appelant peut filtrer via ModelArtifactError."""
    with pytest.raises(ModelArtifactError):
        raise ModelArtifactValidationError("paramètre invalide.")


def test_package_exports_error_types():
    """Les erreurs sont réexportées depuis le package."""
    import model_artifacts as ma

    assert ma.ModelArtifactError is ModelArtifactError
    assert ma.ModelArtifactValidationError is ModelArtifactValidationError
    assert ma.ArtifactNotFoundError is ArtifactNotFoundError
    assert ma.RegisteredModelNotFoundError is RegisteredModelNotFoundError
    assert ma.ModelVersionNotFoundError is ModelVersionNotFoundError
