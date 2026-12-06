"""Couche de stockage objet MinIO réutilisable par FastAPI et les tests."""

from storage.client import (
    StorageError,
    bucket_exists,
    download_file,
    ensure_bucket,
    get_client,
    list_objects,
    object_exists,
    remove_object,
    upload_file,
)
from storage.config import (
    MinioSettings,
    StorageConfigurationError,
    get_settings,
)

__all__ = [
    "MinioSettings",
    "StorageConfigurationError",
    "StorageError",
    "bucket_exists",
    "download_file",
    "ensure_bucket",
    "get_client",
    "get_settings",
    "list_objects",
    "object_exists",
    "remove_object",
    "upload_file",
]
