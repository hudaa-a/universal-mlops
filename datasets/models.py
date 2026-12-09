"""Modèle Python des métadonnées d'un dataset."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from uuid import UUID


@dataclass(frozen=True)
class Dataset:
    """Une ligne de la table ``datasets``.

    Les champs correspondent un à un aux colonnes PostgreSQL.
    ``checksum_sha256`` contient 64 caractères hexadécimaux minuscules.
    ``format`` vaut ``csv`` ou ``parquet``.
    ``status`` vaut ``pending``, ``ready`` ou ``failed``.
    """

    id: UUID
    name: str
    format: str
    bucket: str
    object_key: str
    original_filename: str
    content_type: str
    size_bytes: int
    checksum_sha256: str
    status: str
    created_at: datetime
    updated_at: datetime
