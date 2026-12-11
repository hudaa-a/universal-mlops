"""Model Registry MLflow : modèles enregistrés, versions et alias.

Utilise exclusivement ``MlflowClient``. Les promotions passent par des
**alias** (pas les stages legacy). Les sources de version acceptées en
v1 sont uniquement des URI ``runs:/...`` (proxy Tracking Server).
"""

from __future__ import annotations

from urllib.parse import urlparse

from mlflow.entities.model_registry import ModelVersion, RegisteredModel
from mlflow.exceptions import (
    RESOURCE_ALREADY_EXISTS,
    RESOURCE_DOES_NOT_EXIST,
    ErrorCode,
    MlflowException,
)

from model_artifacts.errors import (
    ModelArtifactError,
    ModelArtifactValidationError,
    ModelVersionNotFoundError,
    RegisteredModelNotFoundError,
)
from tracking.client import get_tracking_client
from tracking.config import MlflowSettings

_NOT_FOUND = ErrorCode.Name(RESOURCE_DOES_NOT_EXIST)
_ALREADY_EXISTS = ErrorCode.Name(RESOURCE_ALREADY_EXISTS)
_REJECTED_SOURCE_SCHEMES = frozenset(
    {"s3", "s3a", "s3n", "minio", "file", "http", "https", "ftp", "gs", "wasb", "abfs"}
)


def create_registered_model(
    name: str,
    *,
    tags: dict[str, str] | None = None,
    description: str | None = None,
    settings: MlflowSettings | None = None,
) -> RegisteredModel:
    """Crée un modèle enregistré dans le Model Registry."""
    validated_name = _validate_model_name(name)
    validated_tags = _validate_optional_tags(tags)
    validated_description = _validate_optional_description(description)

    client = get_tracking_client(settings)
    try:
        return client.create_registered_model(
            validated_name,
            tags=validated_tags,
            description=validated_description,
        )
    except MlflowException as exc:
        if _error_code(exc) == _ALREADY_EXISTS:
            raise ModelArtifactValidationError(
                f"Un modèle enregistré nommé {validated_name!r} existe déjà."
            ) from exc
        raise ModelArtifactError(
            "Création du modèle enregistré impossible."
        ) from exc
    except Exception as exc:
        raise ModelArtifactError(
            "Création du modèle enregistré impossible."
        ) from exc


def get_registered_model(
    name: str,
    *,
    settings: MlflowSettings | None = None,
) -> RegisteredModel:
    """Retourne un modèle enregistré par nom."""
    validated_name = _validate_model_name(name)
    client = get_tracking_client(settings)
    try:
        return client.get_registered_model(validated_name)
    except MlflowException as exc:
        if _error_code(exc) == _NOT_FOUND:
            raise RegisteredModelNotFoundError(
                f"Modèle enregistré introuvable : {validated_name}."
            ) from exc
        raise ModelArtifactError(
            "Lecture du modèle enregistré impossible."
        ) from exc
    except Exception as exc:
        raise ModelArtifactError(
            "Lecture du modèle enregistré impossible."
        ) from exc


def ensure_registered_model(
    name: str,
    *,
    tags: dict[str, str] | None = None,
    description: str | None = None,
    settings: MlflowSettings | None = None,
) -> RegisteredModel:
    """Retourne le modèle enregistré s'il existe, sinon le crée."""
    validated_name = _validate_model_name(name)
    try:
        return get_registered_model(validated_name, settings=settings)
    except RegisteredModelNotFoundError:
        pass

    try:
        return create_registered_model(
            validated_name,
            tags=tags,
            description=description,
            settings=settings,
        )
    except ModelArtifactValidationError:
        # Course : créé entre le get et le create.
        return get_registered_model(validated_name, settings=settings)


def search_registered_models(
    *,
    filter_string: str = "",
    max_results: int = 100,
    settings: MlflowSettings | None = None,
) -> list[RegisteredModel]:
    """Recherche des modèles enregistrés."""
    validated_filter = _validate_filter_string(filter_string)
    validated_max = _validate_max_results(max_results)

    client = get_tracking_client(settings)
    try:
        return list(
            client.search_registered_models(
                filter_string=validated_filter,
                max_results=validated_max,
            )
        )
    except Exception as exc:
        raise ModelArtifactError(
            "Recherche des modèles enregistrés impossible."
        ) from exc


def create_model_version(
    name: str,
    source: str,
    *,
    run_id: str | None = None,
    tags: dict[str, str] | None = None,
    description: str | None = None,
    await_creation_for: int = 300,
    settings: MlflowSettings | None = None,
) -> ModelVersion:
    """Crée une version de modèle à partir d'une URI ``runs:/...`` uniquement."""
    validated_name = _validate_model_name(name)
    validated_source = validate_runs_artifact_uri(source)
    validated_run_id = _validate_optional_run_id(run_id)
    validated_tags = _validate_optional_tags(tags)
    validated_description = _validate_optional_description(description)
    validated_await = _validate_await_creation_for(await_creation_for)

    client = get_tracking_client(settings)
    try:
        return client.create_model_version(
            validated_name,
            validated_source,
            run_id=validated_run_id,
            tags=validated_tags,
            description=validated_description,
            await_creation_for=validated_await,
        )
    except MlflowException as exc:
        if _error_code(exc) == _NOT_FOUND:
            raise RegisteredModelNotFoundError(
                f"Modèle enregistré introuvable : {validated_name}."
            ) from exc
        raise ModelArtifactError(
            "Création de la version de modèle impossible."
        ) from exc
    except Exception as exc:
        raise ModelArtifactError(
            "Création de la version de modèle impossible."
        ) from exc


def get_model_version(
    name: str,
    version: str,
    *,
    settings: MlflowSettings | None = None,
) -> ModelVersion:
    """Retourne une version de modèle par nom et numéro de version."""
    validated_name = _validate_model_name(name)
    validated_version = _validate_version(version)

    client = get_tracking_client(settings)
    try:
        return client.get_model_version(validated_name, validated_version)
    except MlflowException as exc:
        if _error_code(exc) == _NOT_FOUND:
            raise ModelVersionNotFoundError(
                f"Version de modèle introuvable : {validated_name} "
                f"v{validated_version}."
            ) from exc
        raise ModelArtifactError(
            "Lecture de la version de modèle impossible."
        ) from exc
    except Exception as exc:
        raise ModelArtifactError(
            "Lecture de la version de modèle impossible."
        ) from exc


def search_model_versions(
    *,
    filter_string: str = "",
    max_results: int = 100,
    order_by: list[str] | None = None,
    settings: MlflowSettings | None = None,
) -> list[ModelVersion]:
    """Recherche des versions de modèles enregistrés."""
    validated_filter = _validate_filter_string(filter_string)
    validated_max = _validate_max_results(max_results)
    validated_order = _validate_optional_order_by(order_by)

    client = get_tracking_client(settings)
    try:
        return list(
            client.search_model_versions(
                filter_string=validated_filter,
                max_results=validated_max,
                order_by=validated_order,
            )
        )
    except Exception as exc:
        raise ModelArtifactError(
            "Recherche des versions de modèle impossible."
        ) from exc


def set_model_alias(
    name: str,
    alias: str,
    version: str,
    *,
    settings: MlflowSettings | None = None,
) -> None:
    """Associe un alias à une version de modèle enregistré."""
    validated_name = _validate_model_name(name)
    validated_alias = _validate_alias(alias)
    validated_version = _validate_version(version)

    client = get_tracking_client(settings)
    try:
        client.set_registered_model_alias(
            validated_name,
            validated_alias,
            validated_version,
        )
    except MlflowException as exc:
        if _error_code(exc) == _NOT_FOUND:
            raise ModelVersionNotFoundError(
                f"Version de modèle introuvable pour l'alias : "
                f"{validated_name} v{validated_version}."
            ) from exc
        raise ModelArtifactError(
            "Association de l'alias de modèle impossible."
        ) from exc
    except Exception as exc:
        raise ModelArtifactError(
            "Association de l'alias de modèle impossible."
        ) from exc


def get_model_version_by_alias(
    name: str,
    alias: str,
    *,
    settings: MlflowSettings | None = None,
) -> ModelVersion:
    """Retourne la version de modèle pointée par un alias."""
    validated_name = _validate_model_name(name)
    validated_alias = _validate_alias(alias)

    client = get_tracking_client(settings)
    try:
        return client.get_model_version_by_alias(
            validated_name,
            validated_alias,
        )
    except MlflowException as exc:
        if _error_code(exc) == _NOT_FOUND:
            raise ModelVersionNotFoundError(
                f"Aucune version pour l'alias {validated_alias!r} "
                f"du modèle {validated_name}."
            ) from exc
        raise ModelArtifactError(
            "Lecture de la version via alias impossible."
        ) from exc
    except Exception as exc:
        raise ModelArtifactError(
            "Lecture de la version via alias impossible."
        ) from exc


def delete_model_alias(
    name: str,
    alias: str,
    *,
    settings: MlflowSettings | None = None,
) -> None:
    """Supprime un alias de modèle enregistré."""
    validated_name = _validate_model_name(name)
    validated_alias = _validate_alias(alias)

    client = get_tracking_client(settings)
    try:
        client.delete_registered_model_alias(validated_name, validated_alias)
    except MlflowException as exc:
        if _error_code(exc) == _NOT_FOUND:
            raise ModelVersionNotFoundError(
                f"Alias introuvable : {validated_alias!r} "
                f"pour le modèle {validated_name}."
            ) from exc
        raise ModelArtifactError(
            "Suppression de l'alias de modèle impossible."
        ) from exc
    except Exception as exc:
        raise ModelArtifactError(
            "Suppression de l'alias de modèle impossible."
        ) from exc


def validate_runs_artifact_uri(source: str) -> str:
    """Valide qu'une URI source est une URI d'artefact ``runs:/...``.

    Rejette explicitement les URI de stockage direct (``s3://``, ``minio://``,
    etc.) pour préserver l'architecture proxy du Tracking Server.
    """
    if not isinstance(source, str):
        raise ModelArtifactValidationError(
            "source doit être une chaîne de caractères."
        )
    cleaned = source.strip()
    if not cleaned:
        raise ModelArtifactValidationError("source est obligatoire.")

    parsed = urlparse(cleaned)
    scheme = (parsed.scheme or "").lower()

    if scheme in _REJECTED_SOURCE_SCHEMES:
        raise ModelArtifactValidationError(
            "URI source refusée : les schémas de stockage direct "
            f"({scheme}://) ne sont pas autorisés. Utilisez runs:/..."
        )

    if scheme != "runs":
        raise ModelArtifactValidationError(
            "URI source refusée : seuls les schémas runs:/ sont acceptés."
        )

    # runs:/<run_id>/<path> — netloc vide, path commence souvent par /run_id/...
    path = parsed.path or ""
    if parsed.netloc:
        # Forme runs://run_id/path (rare) — accepter si netloc non vide.
        remainder = f"{parsed.netloc}{path}"
    else:
        remainder = path.lstrip("/")

    if not remainder or "/" not in remainder:
        raise ModelArtifactValidationError(
            "URI runs:/ invalide : attendu runs:/<run_id>/<artifact_path>."
        )

    run_id, _, artifact_path = remainder.partition("/")
    if not run_id.strip() or not artifact_path.strip():
        raise ModelArtifactValidationError(
            "URI runs:/ invalide : attendu runs:/<run_id>/<artifact_path>."
        )

    return f"runs:/{run_id.strip()}/{artifact_path.strip()}"


def _validate_model_name(name: str) -> str:
    if not isinstance(name, str):
        raise ModelArtifactValidationError(
            "name doit être une chaîne de caractères."
        )
    cleaned = name.strip()
    if not cleaned:
        raise ModelArtifactValidationError("name est obligatoire.")
    return cleaned


def _validate_optional_run_id(run_id: str | None) -> str | None:
    if run_id is None:
        return None
    if not isinstance(run_id, str):
        raise ModelArtifactValidationError(
            "run_id doit être une chaîne ou None."
        )
    cleaned = run_id.strip()
    if not cleaned:
        raise ModelArtifactValidationError(
            "run_id ne peut pas être vide."
        )
    return cleaned


def _validate_version(version: str) -> str:
    if isinstance(version, int) and not isinstance(version, bool):
        version = str(version)
    if not isinstance(version, str):
        raise ModelArtifactValidationError(
            "version doit être une chaîne de caractères."
        )
    cleaned = version.strip()
    if not cleaned:
        raise ModelArtifactValidationError("version est obligatoire.")
    return cleaned


def _validate_alias(alias: str) -> str:
    if not isinstance(alias, str):
        raise ModelArtifactValidationError(
            "alias doit être une chaîne de caractères."
        )
    cleaned = alias.strip()
    if not cleaned:
        raise ModelArtifactValidationError("alias est obligatoire.")
    if "/" in cleaned or "\\" in cleaned:
        raise ModelArtifactValidationError(
            "alias ne doit pas contenir de séparateur de chemin."
        )
    return cleaned


def _validate_optional_description(description: str | None) -> str | None:
    if description is None:
        return None
    if not isinstance(description, str):
        raise ModelArtifactValidationError(
            "description doit être une chaîne ou None."
        )
    return description


def _validate_optional_tags(tags: dict[str, str] | None) -> dict[str, str] | None:
    if tags is None:
        return None
    if not isinstance(tags, dict):
        raise ModelArtifactValidationError(
            "tags doit être un dictionnaire str -> str."
        )
    validated: dict[str, str] = {}
    for key, value in tags.items():
        if not isinstance(key, str) or not key.strip():
            raise ModelArtifactValidationError(
                "Chaque clé de tag doit être une chaîne non vide."
            )
        if not isinstance(value, str):
            raise ModelArtifactValidationError(
                "Chaque valeur de tag doit être une chaîne de caractères."
            )
        validated[key.strip()] = value
    return validated


def _validate_filter_string(filter_string: str) -> str:
    if filter_string is None:
        raise ModelArtifactValidationError(
            "filter_string ne peut pas être None."
        )
    if not isinstance(filter_string, str):
        raise ModelArtifactValidationError(
            "filter_string doit être une chaîne de caractères."
        )
    return filter_string


def _validate_max_results(max_results: int) -> int:
    if isinstance(max_results, bool) or not isinstance(max_results, int):
        raise ModelArtifactValidationError(
            "max_results doit être un entier >= 1."
        )
    if max_results < 1:
        raise ModelArtifactValidationError(
            "max_results doit être un entier >= 1."
        )
    return max_results


def _validate_optional_order_by(order_by: list[str] | None) -> list[str] | None:
    if order_by is None:
        return None
    if not isinstance(order_by, list):
        raise ModelArtifactValidationError(
            "order_by doit être une liste de chaînes ou None."
        )
    validated: list[str] = []
    for item in order_by:
        if not isinstance(item, str) or not item.strip():
            raise ModelArtifactValidationError(
                "Chaque élément de order_by doit être une chaîne non vide."
            )
        validated.append(item.strip())
    return validated


def _validate_await_creation_for(await_creation_for: int) -> int:
    if isinstance(await_creation_for, bool) or not isinstance(
        await_creation_for, int
    ):
        raise ModelArtifactValidationError(
            "await_creation_for doit être un entier >= 0."
        )
    if await_creation_for < 0:
        raise ModelArtifactValidationError(
            "await_creation_for doit être un entier >= 0."
        )
    return await_creation_for


def _error_code(exc: MlflowException) -> str | None:
    code = getattr(exc, "error_code", None)
    if code is None:
        return None
    return str(code)
