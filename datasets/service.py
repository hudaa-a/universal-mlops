"""Service métier : coordination PostgreSQL (métadonnées) et MinIO (fichiers).

Identifiants
------------
- ``Dataset.id`` : UUID généré par PostgreSQL (``gen_random_uuid()``).
  C'est l'identifiant métier retourné à l'appelant.
- Identifiant de clé MinIO : UUID Python distinct, utilisé uniquement dans
  ``object_key`` sous la forme ``datasets/<uuid>/<filename>``.
  Il évite les collisions de clés sans modifier le repository de Sabrine,
  qui n'accepte pas de fixer ``id`` à l'insertion.

Transactions
------------
Deux transactions PostgreSQL distinctes via ``db.connect()`` :

1. Insertion ``pending`` (commit à la sortie du ``with``).
2. Passage à ``ready`` après upload et ``object_exists``.

Un rollback SQL n'annule jamais un upload MinIO. La compensation MinIO
est explicite : statut ``failed`` + ``remove_object(..., confirm=True)``.

Intégrité
---------
``storage.object_exists`` ne vérifie que la présence. La taille et le
SHA-256 sont contrôlés après téléchargement local, car ``storage/``
n'expose pas encore les attributs de ``stat_object``.
"""

from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path
from uuid import UUID, uuid4

from db.config import DatabaseConfigurationError, PostgresSettings
from db.connection import DatabaseConnectionError, connect
from datasets.errors import (
    DatasetIntegrityError,
    DatasetNotFoundError,
    DatasetRegistrationError,
    DatasetServiceError,
)
from datasets.models import Dataset
from datasets.repository import (
    DatasetConflictError,
    DatasetRepositoryError,
    DatasetValidationError,
    create,
    get_by_id,
    list_datasets as list_datasets_in_repository,
    update_status,
)
from storage.client import (
    StorageError,
    download_file,
    ensure_bucket,
    get_client,
    object_exists,
    remove_object,
    upload_file,
)
from storage.config import MinioSettings
from storage.config import StorageConfigurationError
from storage.config import get_settings as get_minio_settings
from storage.config import validate_bucket_name

# Exceptions levées par db.connect() à l'ouverture (settings absent ou
# invalide → DatabaseConfigurationError ; refus réseau → DatabaseConnectionError).
_POSTGRES_CONNECT_ERRORS = (DatabaseConnectionError, DatabaseConfigurationError)

_HASH_CHUNK_SIZE = 1024 * 1024
_CONTENT_TYPES = {
    "csv": "text/csv",
    "parquet": "application/vnd.apache.parquet",
}


# ---------------------------------------------------------------------------
# API publique
# ---------------------------------------------------------------------------


def register_dataset(
    file_path: str | Path,
    *,
    name: str,
    bucket: str | None = None,
    minio_settings: MinioSettings | None = None,
    postgres_settings: PostgresSettings | None = None,
) -> Dataset:
    """Enregistre un CSV ou Parquet : pending → upload → ready.

    Étapes :

    1. Valider le fichier local et calculer taille + SHA-256 par blocs.
    2. Construire ``object_key`` avec un UUID Python distinct de
       ``Dataset.id``.
    3. Transaction 1 : insérer les métadonnées en ``pending``.
    4. Assurer le bucket, uploader, vérifier la présence MinIO.
    5. Transaction 2 : passer le statut à ``ready``.

    En cas d'échec après l'insert ``pending``, tente ``failed`` puis
    suppression MinIO best-effort. L'erreur d'origine est conservée.
    """
    path = _require_regular_file(file_path)
    format_name, content_type = _detect_format(path)
    size_bytes = path.stat().st_size
    checksum = _sha256_file(path)
    original_filename = path.name
    resolved_bucket = _resolve_bucket(bucket, minio_settings)
    object_key = _build_object_key(original_filename)

    try:
        with connect(postgres_settings) as conn:
            dataset = create(
                conn,
                name=name,
                format=format_name,
                bucket=resolved_bucket,
                object_key=object_key,
                original_filename=original_filename,
                content_type=content_type,
                size_bytes=size_bytes,
                checksum_sha256=checksum,
                status="pending",
            )
    except (DatasetValidationError, DatasetConflictError):
        # Préserver le type pour le mapping HTTP (422 / 409) côté API.
        raise
    except DatasetRepositoryError as exc:
        raise DatasetRegistrationError(
            "Création des métadonnées pending impossible."
        ) from exc

    try:
        # get_client lit éventuellement get_settings() → StorageConfigurationError.
        # ensure_bucket / upload / object_exists → StorageError (S3) ; OSError
        # possible via I/O local ou couche réseau non enveloppée.
        client = get_client(minio_settings)
        ensure_bucket(client, resolved_bucket, settings=minio_settings)
        upload_file(
            client,
            path,
            object_name=object_key,
            bucket=resolved_bucket,
            settings=minio_settings,
            content_type=content_type,
        )
        if not object_exists(
            client,
            object_key,
            bucket=resolved_bucket,
            settings=minio_settings,
        ):
            raise StorageError(
                f"Objet absent après upload : {resolved_bucket!r}/{object_key!r}."
            )
    except (StorageError, StorageConfigurationError, OSError) as exc:
        raise _compensate_failed_registration(
            dataset,
            exc,
            minio_settings=minio_settings,
            postgres_settings=postgres_settings,
        ) from exc

    try:
        with connect(postgres_settings) as conn:
            ready = update_status(conn, dataset.id, "ready")
        if ready is None:
            raise DatasetRegistrationError(
                f"Dataset {dataset.id} introuvable lors du passage à ready."
            )
    except (
        DatasetRepositoryError,
        DatasetRegistrationError,
        *_POSTGRES_CONNECT_ERRORS,
    ) as exc:
        # B1 : toute défaillance du passage à ready, y compris l'ouverture
        # de connexion, déclenche la compensation. L'erreur d'origine reste
        # dans __cause__ via « raise ... from exc ».
        raise _compensate_failed_registration(
            dataset,
            exc,
            minio_settings=minio_settings,
            postgres_settings=postgres_settings,
        ) from exc

    return ready


def get_dataset(
    dataset_id: UUID,
    *,
    postgres_settings: PostgresSettings | None = None,
) -> Dataset:
    """Retourne les métadonnées PostgreSQL d'un dataset."""
    if not isinstance(dataset_id, UUID):
        raise DatasetServiceError("dataset_id doit être un UUID.")

    try:
        with connect(postgres_settings) as conn:
            dataset = get_by_id(conn, dataset_id)
    except DatasetRepositoryError as exc:
        raise DatasetServiceError(
            "Lecture des métadonnées impossible."
        ) from exc

    if dataset is None:
        raise DatasetNotFoundError(
            f"Aucun dataset pour l'identifiant {dataset_id}."
        )
    return dataset


def list_datasets(
    *,
    status: str | None = None,
    limit: int = 100,
    offset: int = 0,
    postgres_settings: PostgresSettings | None = None,
) -> list[Dataset]:
    """Liste les datasets via le repository (pagination / filtre statut).

    Délègue entièrement à ``datasets.repository.list_datasets`` : aucune
    règle métier supplémentaire. ``DatasetValidationError`` se propage
    telle quelle (limit/offset/status).
    """
    try:
        with connect(postgres_settings) as conn:
            return list_datasets_in_repository(
                conn,
                status=status,
                limit=limit,
                offset=offset,
            )
    except DatasetValidationError:
        raise
    except DatasetRepositoryError as exc:
        raise DatasetServiceError(
            "Liste des datasets impossible."
        ) from exc
    except _POSTGRES_CONNECT_ERRORS as exc:
        raise DatasetServiceError(
            "Liste des datasets impossible."
        ) from exc


def download_dataset(
    dataset_id: UUID,
    destination: str | Path,
    *,
    postgres_settings: PostgresSettings | None = None,
    minio_settings: MinioSettings | None = None,
) -> Path:
    """Télécharge vers un temporaire, vérifie l'intégrité, puis remplace.

    Un fichier déjà présent à ``destination`` n'est remplacé qu'après
    succès des contrôles. Le temporaire est effacé en cas d'échec.
    """
    dataset = get_dataset(dataset_id, postgres_settings=postgres_settings)
    if dataset.status != "ready":
        raise DatasetIntegrityError(
            f"Dataset {dataset.id} n'est pas ready (statut={dataset.status!r})."
        )

    final_path = Path(destination)
    final_path.parent.mkdir(parents=True, exist_ok=True)

    client = get_client(minio_settings)
    tmp_path: Path | None = None
    try:
        if not object_exists(
            client,
            dataset.object_key,
            bucket=dataset.bucket,
            settings=minio_settings,
        ):
            raise DatasetIntegrityError(
                f"Objet MinIO absent pour le dataset {dataset.id}."
            )

        suffix = Path(dataset.original_filename).suffix
        with tempfile.NamedTemporaryFile(
            prefix="mlops-dataset-dl-",
            suffix=suffix,
            dir=str(final_path.parent),
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)

        download_file(
            client,
            dataset.object_key,
            tmp_path,
            bucket=dataset.bucket,
            settings=minio_settings,
        )

        actual_size = tmp_path.stat().st_size
        if actual_size != dataset.size_bytes:
            raise DatasetIntegrityError(
                f"Taille incohérente pour le dataset {dataset.id} : "
                f"attendu {dataset.size_bytes}, obtenu {actual_size}."
            )

        actual_checksum = _sha256_file(tmp_path)
        if actual_checksum != dataset.checksum_sha256:
            raise DatasetIntegrityError(
                f"Checksum SHA-256 incohérent pour le dataset {dataset.id}."
            )

        tmp_path.replace(final_path)
        tmp_path = None
        return final_path
    except StorageError as exc:
        raise DatasetServiceError(
            f"Téléchargement impossible pour le dataset {dataset.id}."
        ) from exc
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def verify_dataset(
    dataset_id: UUID,
    *,
    postgres_settings: PostgresSettings | None = None,
    minio_settings: MinioSettings | None = None,
) -> Dataset:
    """Vérifie présence MinIO, taille et checksum via téléchargement temporaire.

    Exige ``status == "ready"``, comme ``download_dataset``.
    ``object_exists`` confirme seulement la présence. La taille et le
    hash sont recalculés sur une copie temporaire, faute d'API ``stat``
    dans ``storage/``.
    """
    dataset = get_dataset(dataset_id, postgres_settings=postgres_settings)
    if dataset.status != "ready":
        raise DatasetIntegrityError(
            f"Dataset {dataset.id} n'est pas ready (statut={dataset.status!r})."
        )
    client = get_client(minio_settings)

    try:
        present = object_exists(
            client,
            dataset.object_key,
            bucket=dataset.bucket,
            settings=minio_settings,
        )
    except StorageError as exc:
        raise DatasetServiceError(
            f"Vérification MinIO impossible pour le dataset {dataset.id}."
        ) from exc

    if not present:
        raise DatasetIntegrityError(
            f"Objet MinIO absent pour le dataset {dataset.id} "
            f"(statut métadonnées={dataset.status!r})."
        )

    with tempfile.TemporaryDirectory(prefix="mlops-dataset-verify-") as tmp:
        destination = Path(tmp) / dataset.original_filename
        try:
            download_file(
                client,
                dataset.object_key,
                destination,
                bucket=dataset.bucket,
                settings=minio_settings,
            )
        except StorageError as exc:
            raise DatasetServiceError(
                f"Téléchargement de vérification impossible "
                f"pour le dataset {dataset.id}."
            ) from exc

        actual_size = destination.stat().st_size
        if actual_size != dataset.size_bytes:
            raise DatasetIntegrityError(
                f"Taille incohérente pour le dataset {dataset.id} : "
                f"attendu {dataset.size_bytes}, obtenu {actual_size}."
            )

        actual_checksum = _sha256_file(destination)
        if actual_checksum != dataset.checksum_sha256:
            raise DatasetIntegrityError(
                f"Checksum SHA-256 incohérent pour le dataset {dataset.id}."
            )

    return dataset


# ---------------------------------------------------------------------------
# Helpers internes
# ---------------------------------------------------------------------------


def _require_regular_file(file_path: str | Path) -> Path:
    path = Path(file_path)
    if not path.exists():
        raise DatasetRegistrationError(
            f"Fichier local introuvable : {path}."
        )
    if not path.is_file():
        raise DatasetRegistrationError(
            f"Le chemin n'est pas un fichier régulier : {path}."
        )
    return path


def _detect_format(path: Path) -> tuple[str, str]:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return "csv", _CONTENT_TYPES["csv"]
    if suffix == ".parquet":
        return "parquet", _CONTENT_TYPES["parquet"]
    raise DatasetRegistrationError(
        "Format non supporté : seuls .csv et .parquet sont acceptés."
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(_HASH_CHUNK_SIZE)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_bucket(
    bucket: str | None,
    minio_settings: MinioSettings | None,
) -> str:
    if bucket is not None:
        return validate_bucket_name(bucket)
    settings = minio_settings if minio_settings is not None else get_minio_settings()
    return validate_bucket_name(settings.bucket)


def _build_object_key(original_filename: str) -> str:
    """Construit une clé MinIO non ambiguë.

    Seul ``Path(original_filename).name`` est conservé : aucun séparateur
    de répertoire du nom d'origine n'entre dans la clé. L'UUID Python
    ici n'est **pas** ``Dataset.id``.
    """
    safe_name = Path(original_filename).name
    if safe_name in {"", ".", ".."} or "/" in safe_name or "\\" in safe_name:
        raise DatasetRegistrationError(
            "Nom de fichier original inutilisable pour object_key."
        )
    storage_id = uuid4()
    return f"datasets/{storage_id}/{safe_name}"


def _compensate_failed_registration(
    dataset: Dataset,
    original_error: BaseException,
    *,
    minio_settings: MinioSettings | None,
    postgres_settings: PostgresSettings | None,
) -> DatasetRegistrationError:
    """Compensation best-effort : failed en base, puis nettoyage MinIO.

    Les deux volets sont indépendants (bug B2) : un échec PostgreSQL
    n'interrompt jamais la tentative MinIO, et inversement.

    Ne prétend jamais qu'un statut est ``failed`` ou qu'un objet a été
    effacé sans confirmation. L'appelant doit faire
    ``raise résultat from original_error`` pour conserver ``__cause__``.
    """
    notes: list[str] = [
        f"cause initiale={type(original_error).__name__}",
    ]

    # --- Volet PostgreSQL (isolé) ---
    try:
        with connect(postgres_settings) as conn:
            updated = update_status(conn, dataset.id, "failed")
        if updated is None:
            notes.append(
                f"statut failed non appliqué : dataset {dataset.id} introuvable"
            )
        else:
            notes.append("statut passé à failed")
    except (*_POSTGRES_CONNECT_ERRORS, DatasetRepositoryError) as exc:
        notes.append(
            "impossible de passer le statut à failed "
            f"({type(exc).__name__}) ; le statut peut rester pending"
        )

    # --- Volet MinIO (toujours tenté ensuite) ---
    try:
        client = get_client(minio_settings)
        if object_exists(
            client,
            dataset.object_key,
            bucket=dataset.bucket,
            settings=minio_settings,
        ):
            remove_object(
                client,
                dataset.object_key,
                bucket=dataset.bucket,
                settings=minio_settings,
                confirm=True,
            )
            if object_exists(
                client,
                dataset.object_key,
                bucket=dataset.bucket,
                settings=minio_settings,
            ):
                notes.append(
                    "objet MinIO toujours présent après remove_object "
                    f"({dataset.bucket}/{dataset.object_key})"
                )
            else:
                notes.append("objet MinIO supprimé et absence confirmée")
        else:
            notes.append("aucun objet MinIO à supprimer")
    except (StorageError, StorageConfigurationError, OSError) as exc:
        notes.append(
            "compensation MinIO incomplète "
            f"({type(exc).__name__}) ; "
            f"objet éventuellement orphelin : "
            f"{dataset.bucket}/{dataset.object_key}"
        )

    detail = " ; ".join(notes)
    return DatasetRegistrationError(
        "Enregistrement du dataset échoué après pending. "
        f"Compensation : {detail}."
    )
