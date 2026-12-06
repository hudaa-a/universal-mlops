"""Lecture de la configuration MinIO depuis l'environnement.

Le contrat s'aligne sur docker-compose.yml et .env.example de main :
``MINIO_ROOT_USER``, ``MINIO_ROOT_PASSWORD``, ``MINIO_API_PORT``.

Variables optionnelles, avec défauts adaptés au développement local :

- ``MINIO_HOST`` : ``127.0.0.1`` (depuis un conteneur : ``minio``)
- ``MINIO_SECURE`` : ``false`` (HTTP local, comme le healthcheck)
- ``MINIO_BUCKET`` : ``datasets``

Cette fonction ne lit pas le fichier ``.env``. L'appelant le charge
avant, comme pour ``db.get_settings()``.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

_BUCKET_PATTERN = re.compile(r"^[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]$")


class StorageConfigurationError(Exception):
    """Les variables d'environnement ne permettent pas d'ouvrir MinIO.

    Le message cite le nom de la variable concernée, jamais sa valeur.
    """


@dataclass(frozen=True)
class MinioSettings:
    """Paramètres MinIO déjà validés.

    ``secret_key`` est exclu de l'affichage : un log ou une exception
    ne doit pas révéler le secret.
    """

    endpoint: str
    access_key: str
    secret_key: str = field(repr=False)
    secure: bool
    bucket: str

    def client_kwargs(self) -> dict[str, object]:
        """Arguments attendus par ``minio.Minio``."""
        return {
            "endpoint": self.endpoint,
            "access_key": self.access_key,
            "secret_key": self.secret_key,
            "secure": self.secure,
        }


def get_settings() -> MinioSettings:
    """Construit ``MinioSettings`` à partir des variables du processus.

    ``MINIO_ROOT_USER``, ``MINIO_ROOT_PASSWORD`` et ``MINIO_API_PORT``
    sont obligatoires. Le mot de passe doit contenir au moins huit
    caractères, comme l'exige le serveur MinIO.

    Ces identifiants root sont réservés au développement local. Les
    futurs agents devront utiliser un compte applicatif distinct.
    """
    host = os.environ.get("MINIO_HOST", "").strip() or "127.0.0.1"
    port = _required_port("MINIO_API_PORT")
    access_key = _required_text("MINIO_ROOT_USER")
    secret_key = _required_secret("MINIO_ROOT_PASSWORD")
    if len(secret_key) < 8:
        raise StorageConfigurationError(
            "MINIO_ROOT_PASSWORD doit contenir au moins 8 caractères."
        )
    secure = _optional_bool("MINIO_SECURE", default=False)
    bucket = os.environ.get("MINIO_BUCKET", "").strip() or "datasets"
    validate_bucket_name(bucket)
    return MinioSettings(
        endpoint=f"{host}:{port}",
        access_key=access_key,
        secret_key=secret_key,
        secure=secure,
        bucket=bucket,
    )


def validate_bucket_name(bucket: str) -> str:
    """Applique les règles de nommage S3 / MinIO sur un bucket."""
    if not _BUCKET_PATTERN.fullmatch(bucket):
        raise StorageConfigurationError(
            "Nom de bucket invalide. Attendu : 3 à 63 caractères, "
            "minuscules, chiffres, points ou tirets, "
            "sans commencer ni finir par un point ou un tiret."
        )
    if ".." in bucket:
        raise StorageConfigurationError(
            "Nom de bucket invalide : deux points consécutifs sont interdits."
        )
    return bucket


def validate_object_name(object_name: str) -> str:
    """Refuse un nom d'objet vide ou inutilisable."""
    if object_name is None or object_name == "":
        raise StorageConfigurationError("Nom d'objet absent ou vide.")
    if "\x00" in object_name:
        raise StorageConfigurationError(
            "Nom d'objet invalide : caractère nul interdit."
        )
    if len(object_name.encode("utf-8")) > 1024:
        raise StorageConfigurationError(
            "Nom d'objet trop long : 1024 octets UTF-8 au maximum."
        )
    return object_name


def _required_text(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise StorageConfigurationError(
            f"Variable d'environnement absente ou vide : {name}."
        )
    return value


def _required_secret(name: str) -> str:
    """Lit un secret sans le tronquer : les espaces font partie de la valeur."""
    value = os.environ.get(name)
    if value is None or value == "":
        raise StorageConfigurationError(
            f"Variable d'environnement absente ou vide : {name}."
        )
    return value


def _required_port(name: str) -> int:
    raw_value = _required_text(name)
    try:
        port = int(raw_value)
    except ValueError as exc:
        raise StorageConfigurationError(
            f"{name} doit être un entier, valeur reçue : {raw_value!r}."
        ) from exc
    if not 1 <= port <= 65535:
        raise StorageConfigurationError(
            f"{name} doit être compris entre 1 et 65535, valeur reçue : {port}."
        )
    return port


def _optional_bool(name: str, *, default: bool) -> bool:
    raw_value = os.environ.get(name)
    if raw_value is None or raw_value.strip() == "":
        return default
    normalized = raw_value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise StorageConfigurationError(
        f"{name} doit valoir true ou false."
    )
