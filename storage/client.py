"""Client MinIO réutilisable et opérations sur buckets et objets."""

from __future__ import annotations

from pathlib import Path

from minio import Minio
from minio.error import S3Error

from storage.config import (
    MinioSettings,
    get_settings,
    validate_bucket_name,
    validate_object_name,
)


class StorageError(Exception):
    """Une opération MinIO a échoué.

    L'exception d'origine du SDK reste accessible via ``__cause__``.
    Le message ne reprend pas le secret.
    """


def get_client(settings: MinioSettings | None = None) -> Minio:
    """Construit un client MinIO à partir de la configuration résolue.

    Le client SDK est léger : il n'ouvre pas de session permanente.
    La première requête réseau a lieu à l'appel d'une opération.
    """
    resolved = get_settings() if settings is None else settings
    return Minio(**resolved.client_kwargs())


def resolve_bucket(
    bucket: str | None,
    settings: MinioSettings | None = None,
) -> str:
    """Retourne le bucket demandé, ou le bucket par défaut de la config."""
    if bucket is None:
        resolved = get_settings() if settings is None else settings
        return resolved.bucket
    return validate_bucket_name(bucket)


def bucket_exists(
    client: Minio,
    bucket: str | None = None,
    *,
    settings: MinioSettings | None = None,
) -> bool:
    """Indique si le bucket existe sur le serveur."""
    name = resolve_bucket(bucket, settings)
    try:
        return client.bucket_exists(name)
    except S3Error as exc:
        raise StorageError(
            f"Impossible de vérifier le bucket {name!r}."
        ) from exc


# Codes S3/MinIO indiquant qu'un create a perdu la course contre un autre client.
# Ne pas traiter comme succès sans re-vérifier l'accessibilité (bucket_exists).
_BUCKET_ALREADY_EXISTS_CODES = frozenset(
    {
        "BucketAlreadyExists",
        "BucketAlreadyOwnedByYou",
    }
)


def ensure_bucket(
    client: Minio,
    bucket: str | None = None,
    *,
    settings: MinioSettings | None = None,
) -> bool:
    """Crée le bucket s'il n'existe pas.

    Retourne ``True`` si le bucket vient d'être créé, ``False`` s'il
    existait déjà (y compris après une course concurrente, dès lors que
    le bucket est accessible avec les identifiants courants).

    Une réponse « already exists » sans accès ultérieur vérifié n'est
    pas considérée comme un succès.
    """
    name = resolve_bucket(bucket, settings)
    try:
        if client.bucket_exists(name):
            return False
        client.make_bucket(name)
        return True
    except S3Error as exc:
        if exc.code in _BUCKET_ALREADY_EXISTS_CODES:
            try:
                if client.bucket_exists(name):
                    return False
            except S3Error as probe_exc:
                raise StorageError(
                    f"Impossible d'assurer la présence du bucket {name!r}."
                ) from probe_exc
            raise StorageError(
                f"Impossible d'assurer la présence du bucket {name!r}."
            ) from exc
        raise StorageError(
            f"Impossible d'assurer la présence du bucket {name!r}."
        ) from exc


def upload_file(
    client: Minio,
    file_path: str | Path,
    object_name: str | None = None,
    *,
    bucket: str | None = None,
    settings: MinioSettings | None = None,
    content_type: str = "application/octet-stream",
) -> str:
    """Envoie un fichier local vers MinIO.

    Si ``object_name`` est omis, le nom du fichier sur le disque est
    utilisé. Retourne le nom d'objet stocké.
    """
    path = Path(file_path)
    if not path.is_file():
        raise StorageError(
            f"Fichier local introuvable pour l'upload : {path}."
        )
    name = resolve_bucket(bucket, settings)
    key = validate_object_name(
        object_name if object_name is not None else path.name
    )
    try:
        client.fput_object(
            name,
            key,
            str(path),
            content_type=content_type,
        )
    except S3Error as exc:
        raise StorageError(
            f"Upload impossible vers {name!r}/{key!r}."
        ) from exc
    return key


def download_file(
    client: Minio,
    object_name: str,
    file_path: str | Path,
    *,
    bucket: str | None = None,
    settings: MinioSettings | None = None,
) -> Path:
    """Télécharge un objet MinIO vers un chemin local.

    Crée les répertoires parents s'ils n'existent pas.
    """
    name = resolve_bucket(bucket, settings)
    key = validate_object_name(object_name)
    destination = Path(file_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        client.fget_object(name, key, str(destination))
    except S3Error as exc:
        raise StorageError(
            f"Téléchargement impossible depuis {name!r}/{key!r}."
        ) from exc
    return destination


def object_exists(
    client: Minio,
    object_name: str,
    *,
    bucket: str | None = None,
    settings: MinioSettings | None = None,
) -> bool:
    """Indique si l'objet existe dans le bucket."""
    name = resolve_bucket(bucket, settings)
    key = validate_object_name(object_name)
    try:
        client.stat_object(name, key)
        return True
    except S3Error as exc:
        if exc.code in {"NoSuchKey", "NoSuchObject", "NotFound"}:
            return False
        raise StorageError(
            f"Impossible de vérifier l'objet {name!r}/{key!r}."
        ) from exc


def list_objects(
    client: Minio,
    *,
    bucket: str | None = None,
    prefix: str = "",
    recursive: bool = True,
    settings: MinioSettings | None = None,
) -> list[str]:
    """Liste les noms d'objets du bucket, éventuellement filtrés par préfixe."""
    name = resolve_bucket(bucket, settings)
    try:
        return [
            item.object_name
            for item in client.list_objects(
                name,
                prefix=prefix,
                recursive=recursive,
            )
            if item.object_name is not None
        ]
    except S3Error as exc:
        raise StorageError(
            f"Impossible de lister les objets du bucket {name!r}."
        ) from exc


def remove_object(
    client: Minio,
    object_name: str,
    *,
    bucket: str | None = None,
    settings: MinioSettings | None = None,
    confirm: bool = False,
) -> None:
    """Supprime un objet uniquement si ``confirm=True``.

    Sans confirmation explicite, aucune suppression n'a lieu. Cette
    garde évite un effacement accidentel pendant le développement.
    """
    if not confirm:
        raise StorageError(
            "Suppression refusée : passer confirm=True pour effacer "
            "explicitement un objet."
        )
    name = resolve_bucket(bucket, settings)
    key = validate_object_name(object_name)
    try:
        client.remove_object(name, key)
    except S3Error as exc:
        raise StorageError(
            f"Suppression impossible de {name!r}/{key!r}."
        ) from exc


__all__ = [
    "StorageError",
    "bucket_exists",
    "download_file",
    "ensure_bucket",
    "get_client",
    "list_objects",
    "object_exists",
    "remove_object",
    "resolve_bucket",
    "upload_file",
]
