"""Data Agent orchestration: DataAgentRequest → DataAgentResult.

Reuses ``datasets.service`` for get / verify / download / register.
Phase 1 modules handle tabular IO, profiling, cleaning and gates.
"""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from uuid import UUID

import pandas as pd

from contracts.common import AgentError
from contracts.data import (
    DataAgentRequest,
    DataAgentResult,
    DatasetLineage,
    QualityReport,
)
from data_agent.cleaning import CleaningOperation, apply_cleaning
from data_agent.errors import (
    DataAgentError,
    DataAgentPersistenceError,
    DataAgentRequestConflictError,
    DataLoadError,
    DataSaveError,
    DatasetProcessingError,
    InvalidCleaningConfigError,
    InvalidValueError,
    UnsupportedFormatError,
)
from data_agent.fingerprint import compute_transform_hash
from data_agent.gates import evaluate_quality_gates, validate_cleaned_output
from data_agent.io import load_dataframe, save_dataframe
from data_agent.profiling import profile_dataframe
from data_agent.repository import (
    claim_or_get_completed,
    compute_request_payload_hash,
    persist_failure,
    persist_success,
)
from datasets.errors import (
    DatasetIntegrityError,
    DatasetNotFoundError,
    DatasetRegistrationError,
    DatasetServiceError,
)
from datasets.models import Dataset
from datasets.service import (
    download_dataset,
    get_dataset,
    register_dataset,
    verify_dataset,
)
from db.config import DatabaseConfigurationError, PostgresSettings
from db.connection import DatabaseConnectionError, connect
from storage.client import StorageError, get_client, remove_object
from storage.config import MinioSettings

_POSTGRES_ERRORS = (DatabaseConnectionError, DatabaseConfigurationError)

logger = logging.getLogger(__name__)


def prepare_dataset(
    request: DataAgentRequest,
    *,
    postgres_settings: PostgresSettings | None = None,
    minio_settings: MinioSettings | None = None,
) -> DataAgentResult:
    """Run the Data Agent pipeline and return a contract-valid result.

    Parameters
    ----------
    request:
        Validated ``DataAgentRequest`` (Pydantic).
    postgres_settings / minio_settings:
        Optional injected settings (tests / DI). Defaults use process env.
    """
    if not isinstance(request, DataAgentRequest):
        request = DataAgentRequest.model_validate(request)

    payload_hash = compute_request_payload_hash(request)

    # --- Idempotency: return completed result or claim request_id ---
    try:
        with connect(postgres_settings) as conn:
            cached = claim_or_get_completed(
                conn,
                request,
                payload_hash=payload_hash,
            )
            if cached is not None:
                return cached
    except DataAgentRequestConflictError as exc:
        return _terminal_result(
            request,
            status="ERROR",
            quality_report=_empty_failed_report(),
            error=AgentError(
                code="REQUEST_CONFLICT",
                message=str(exc),
                retryable=False,
            ),
            postgres_settings=postgres_settings,
            persist=True,
            payload_already_claimed=False,
        )
    except (_POSTGRES_ERRORS, DataAgentPersistenceError) as exc:
        return _unpersisted_error(
            request,
            code="PERSISTENCE_UNAVAILABLE",
            message="Idempotency store unavailable.",
            cause=exc,
            retryable=True,
        )

    # Claimed: process and always try to complete the request row.
    return _process_claimed_request(
        request,
        postgres_settings=postgres_settings,
        minio_settings=minio_settings,
    )


def _process_claimed_request(
    request: DataAgentRequest,
    *,
    postgres_settings: PostgresSettings | None,
    minio_settings: MinioSettings | None,
) -> DataAgentResult:
    source_id = UUID(str(request.source_dataset_id))
    tmp_dir: Path | None = None
    processed_dataset: Dataset | None = None

    try:
        # --- Source metadata + integrity ---
        try:
            source = get_dataset(
                source_id, postgres_settings=postgres_settings
            )
            verify_dataset(
                source_id,
                postgres_settings=postgres_settings,
                minio_settings=minio_settings,
            )
        except DatasetNotFoundError as exc:
            return _failed_or_error(
                request,
                status="ERROR",
                code="SOURCE_NOT_FOUND",
                message=str(exc),
                retryable=False,
                postgres_settings=postgres_settings,
            )
        except DatasetIntegrityError as exc:
            return _failed_or_error(
                request,
                status="FAILED",
                code="SOURCE_INTEGRITY",
                message=str(exc),
                retryable=False,
                postgres_settings=postgres_settings,
            )
        except (DatasetServiceError, StorageError, *_POSTGRES_ERRORS) as exc:
            return _failed_or_error(
                request,
                status="ERROR",
                code="SOURCE_ACCESS",
                message="Unable to retrieve or verify the source dataset.",
                retryable=True,
                postgres_settings=postgres_settings,
                cause=exc,
            )

        input_format = source.format
        output_format = (
            request.target_format
            if request.target_format is not None
            else input_format
        )

        transform_hash = compute_transform_hash(
            cleaning=request.cleaning,
            quality_gates=request.quality_gates,
            input_format=input_format,
            output_format=output_format,
        )

        tmp_dir = Path(tempfile.mkdtemp(prefix="mlops-data-agent-"))
        download_path = tmp_dir / source.original_filename

        try:
            download_dataset(
                source_id,
                download_path,
                postgres_settings=postgres_settings,
                minio_settings=minio_settings,
            )
        except (DatasetIntegrityError,) as exc:
            return _failed_or_error(
                request,
                status="FAILED",
                code="SOURCE_INTEGRITY",
                message=str(exc),
                retryable=False,
                postgres_settings=postgres_settings,
            )
        except (DatasetServiceError, StorageError) as exc:
            return _failed_or_error(
                request,
                status="ERROR",
                code="SOURCE_DOWNLOAD",
                message="Source dataset download failed.",
                retryable=True,
                postgres_settings=postgres_settings,
                cause=exc,
            )

        try:
            frame = load_dataframe(download_path, format=input_format)  # type: ignore[arg-type]
        except (UnsupportedFormatError, DataLoadError) as exc:
            return _failed_or_error(
                request,
                status="FAILED",
                code="SOURCE_LOAD",
                message=str(exc),
                retryable=False,
                postgres_settings=postgres_settings,
            )

        # Original profile is informative; gates use post-clean profile.
        try:
            source_profile = profile_dataframe(frame)
        except DatasetProcessingError as exc:
            return _failed_or_error(
                request,
                status="FAILED",
                code="SOURCE_PROFILE",
                message=str(exc),
                retryable=False,
                postgres_settings=postgres_settings,
            )

        operations: list[CleaningOperation] = []
        try:
            cleaned = apply_cleaning(
                frame,
                request.cleaning,
                protected_columns=request.quality_gates.require_columns,
                operations=operations,
            )
        except (InvalidCleaningConfigError, InvalidValueError) as exc:
            return _failed_or_error(
                request,
                status="FAILED",
                code="CLEANING_FAILED",
                message=str(exc),
                retryable=False,
                postgres_settings=postgres_settings,
            )
        logger.info(
            "Data Agent cleaning request_id=%s rows=%d->%d columns=%d->%d "
            "numerical=%s categorical=%s empty_columns=%s constant_columns=%s "
            "outliers=%s suspicious=%s non_finite=%s operations=[%s]",
            request.request_id,
            len(frame),
            len(cleaned),
            frame.shape[1],
            cleaned.shape[1],
            list(source_profile.numerical_columns),
            list(source_profile.categorical_columns),
            list(source_profile.empty_columns),
            list(source_profile.constant_columns),
            list(source_profile.outlier_counts),
            list(source_profile.suspicious_columns),
            [issue.column for issue in source_profile.quality_report.invalids],
            "; ".join(str(op) for op in operations),
        )

        # An unusable result must never be reported as SUCCEEDED.
        output_issues = validate_cleaned_output(
            cleaned,
            source_rows=len(frame),
            required_columns=request.quality_gates.require_columns,
        )
        if output_issues:
            return _failed_or_error(
                request,
                status="FAILED",
                code=output_issues[0].code,
                message=output_issues[0].message,
                retryable=False,
                postgres_settings=postgres_settings,
                details=_cleaning_failure_details(frame, cleaned, operations),
            )

        try:
            cleaned_profile = profile_dataframe(cleaned)
            quality_report = evaluate_quality_gates(
                cleaned_profile,
                request.quality_gates,
            )
        except DatasetProcessingError as exc:
            return _failed_or_error(
                request,
                status="FAILED",
                code="CLEANED_PROFILE",
                message=str(exc),
                retryable=False,
                postgres_settings=postgres_settings,
            )

        if not quality_report.passed:
            result = DataAgentResult(
                status="FAILED",
                pipeline_run_id=request.pipeline_run_id,
                request_id=request.request_id,
                source_dataset_id=request.source_dataset_id,
                quality_report=quality_report,
                error=AgentError(
                    code="QUALITY_GATES_FAILED",
                    message="Post-cleaning quality gates were not satisfied.",
                    retryable=False,
                    details={
                        "issues": "; ".join(
                            issue.message for issue in quality_report.schema_issues
                        )[:500]
                    },
                ),
            )
            _persist_failure_result(
                request, result, quality_report, postgres_settings
            )
            return result

        # --- Persist processed artifact via existing registry ---
        processed_name = request.name or f"{source.name}-processed"
        out_name = f"{Path(source.original_filename).stem}-processed.{output_format}"
        output_path = tmp_dir / out_name
        try:
            save_dataframe(cleaned, output_path, format=output_format)  # type: ignore[arg-type]
        except (UnsupportedFormatError, DataSaveError) as exc:
            return _failed_or_error(
                request,
                status="ERROR",
                code="OUTPUT_SAVE",
                message=str(exc),
                retryable=False,
                postgres_settings=postgres_settings,
                quality_report=quality_report,
            )

        try:
            processed_dataset = register_dataset(
                output_path,
                name=processed_name,
                bucket=request.bucket,
                postgres_settings=postgres_settings,
                minio_settings=minio_settings,
            )
        except (DatasetRegistrationError, DatasetServiceError, StorageError) as exc:
            return _failed_or_error(
                request,
                status="ERROR",
                code="REGISTER_PROCESSED",
                message="Failed to register the processed dataset.",
                retryable=True,
                postgres_settings=postgres_settings,
                quality_report=quality_report,
                cause=exc,
            )

        lineage = DatasetLineage(
            source_dataset_id=str(source.id),
            processed_dataset_id=str(processed_dataset.id),
            source_checksum_sha256=source.checksum_sha256,
            processed_checksum_sha256=processed_dataset.checksum_sha256,
            transform_hash=transform_hash,
        )
        result = DataAgentResult(
            status="SUCCEEDED",
            pipeline_run_id=request.pipeline_run_id,
            request_id=request.request_id,
            source_dataset_id=str(source.id),
            processed_dataset_id=str(processed_dataset.id),
            checksum_sha256=processed_dataset.checksum_sha256,
            format=processed_dataset.format,
            size_bytes=processed_dataset.size_bytes,
            dataset_schema=cleaned_profile.dataset_schema,
            quality_report=quality_report,
            lineage=lineage,
            transform_hash=transform_hash,
        )

        try:
            with connect(postgres_settings) as conn:
                persist_success(
                    conn,
                    request_id=request.request_id,
                    result=result,
                    lineage=lineage,
                    quality_report=quality_report,
                )
        except (DataAgentPersistenceError, *_POSTGRES_ERRORS) as exc:
            _compensate_processed_dataset(
                processed_dataset,
                postgres_settings=postgres_settings,
                minio_settings=minio_settings,
            )
            processed_dataset = None
            return _failed_or_error(
                request,
                status="ERROR",
                code="PERSISTENCE_FAILED",
                message=(
                    "Processed dataset was registered but lineage/result "
                    "persistence failed; processed artifact was compensated."
                ),
                retryable=True,
                postgres_settings=postgres_settings,
                quality_report=quality_report,
                cause=exc,
            )

        return result

    except DataAgentError as exc:
        return _failed_or_error(
            request,
            status="ERROR",
            code="DATA_AGENT_ERROR",
            message=str(exc),
            retryable=False,
            postgres_settings=postgres_settings,
            cause=exc,
        )
    except Exception as exc:
        return _failed_or_error(
            request,
            status="ERROR",
            code="UNEXPECTED_ERROR",
            message="Unexpected Data Agent failure.",
            retryable=True,
            postgres_settings=postgres_settings,
            cause=exc,
        )
    finally:
        if tmp_dir is not None:
            _cleanup_tree(tmp_dir)


def _failed_or_error(
    request: DataAgentRequest,
    *,
    status: str,
    code: str,
    message: str,
    retryable: bool,
    postgres_settings: PostgresSettings | None,
    quality_report: QualityReport | None = None,
    cause: BaseException | None = None,
    details: dict[str, str] | None = None,
) -> DataAgentResult:
    report = quality_report or _empty_failed_report()
    details = dict(details) if details else {}
    if cause is not None:
        details["cause_type"] = type(cause).__name__
    result = DataAgentResult(
        status=status,  # type: ignore[arg-type]
        pipeline_run_id=request.pipeline_run_id,
        request_id=request.request_id,
        source_dataset_id=request.source_dataset_id,
        quality_report=report,
        error=AgentError(
            code=code,
            message=message,
            retryable=retryable,
            details=details,
        ),
    )
    _persist_failure_result(request, result, report, postgres_settings)
    return result


def _cleaning_failure_details(
    source: pd.DataFrame,
    cleaned: pd.DataFrame,
    operations: list[CleaningOperation],
) -> dict[str, str]:
    """Structured context for an unusable cleaning result (string values)."""
    details = {
        "source_rows": str(len(source)),
        "source_columns": str(source.shape[1]),
        "processed_rows": str(len(cleaned)),
        "processed_columns": str(cleaned.shape[1]),
        "operations": "; ".join(str(op) for op in operations)[:300] or "none",
    }
    null_counts = source.isna().sum()
    worst = null_counts[null_counts > 0].sort_values(ascending=False).head(5)
    if len(worst):
        details["columns_with_most_nulls"] = ", ".join(
            f"{name}={int(count)}" for name, count in worst.items()
        )[:200]
    return details


def _persist_failure_result(
    request: DataAgentRequest,
    result: DataAgentResult,
    quality_report: QualityReport,
    postgres_settings: PostgresSettings | None,
) -> None:
    try:
        with connect(postgres_settings) as conn:
            persist_failure(
                conn,
                request_id=request.request_id,
                result=result,
                quality_report=quality_report,
            )
    except Exception:
        # Best-effort: caller still receives the in-memory result.
        pass


def _terminal_result(
    request: DataAgentRequest,
    *,
    status: str,
    quality_report: QualityReport,
    error: AgentError,
    postgres_settings: PostgresSettings | None,
    persist: bool,
    payload_already_claimed: bool,
) -> DataAgentResult:
    result = DataAgentResult(
        status=status,  # type: ignore[arg-type]
        pipeline_run_id=request.pipeline_run_id,
        request_id=request.request_id,
        source_dataset_id=request.source_dataset_id,
        quality_report=quality_report,
        error=error,
    )
    if persist and not payload_already_claimed:
        # Conflict path: do not overwrite the other payload's row.
        return result
    if persist:
        _persist_failure_result(
            request, result, quality_report, postgres_settings
        )
    return result


def _unpersisted_error(
    request: DataAgentRequest,
    *,
    code: str,
    message: str,
    cause: BaseException,
    retryable: bool,
) -> DataAgentResult:
    return DataAgentResult(
        status="ERROR",
        pipeline_run_id=request.pipeline_run_id,
        request_id=request.request_id,
        source_dataset_id=request.source_dataset_id,
        quality_report=_empty_failed_report(),
        error=AgentError(
            code=code,
            message=message,
            retryable=retryable,
            details={"cause_type": type(cause).__name__},
        ),
    )


def _empty_failed_report() -> QualityReport:
    return QualityReport(passed=False)


def _compensate_processed_dataset(
    dataset: Dataset,
    *,
    postgres_settings: PostgresSettings | None,
    minio_settings: MinioSettings | None,
) -> None:
    """Best-effort removal of a newly registered processed dataset only."""
    try:
        with connect(postgres_settings) as conn:
            conn.execute(
                """
                DELETE FROM datasets
                WHERE id = %s
                  AND bucket = %s
                  AND object_key = %s
                """,
                (dataset.id, dataset.bucket, dataset.object_key),
            )
    except Exception:
        pass

    try:
        client = get_client(minio_settings)
        remove_object(
            client,
            dataset.object_key,
            bucket=dataset.bucket,
            settings=minio_settings,
            confirm=True,
        )
    except Exception:
        pass


def _cleanup_tree(root: Path) -> None:
    if not root.exists():
        return
    for path in sorted(root.rglob("*"), reverse=True):
        try:
            if path.is_file():
                path.unlink(missing_ok=True)
            elif path.is_dir():
                path.rmdir()
        except OSError:
            pass
    try:
        root.rmdir()
    except OSError:
        pass
