"""Data Agent request/result contracts."""

from __future__ import annotations

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from contracts.common import AgentError, DatasetSchema, PipelineRef
from contracts.enums import (
    AgentStatus,
    InvalidValueStrategy,
    NullStrategy,
)
from contracts.validators import parse_checksum_sha256, parse_dataset_uuid


class CleaningConfig(BaseModel):
    """Optional cleaning knobs supplied to the Data Agent."""

    model_config = ConfigDict(extra="forbid")

    drop_duplicates: bool = True
    null_strategy: NullStrategy = "drop_rows"
    drop_columns: list[str] = Field(default_factory=list)
    dtype_overrides: dict[str, str] = Field(default_factory=dict)
    invalid_value_strategy: InvalidValueStrategy = "coerce"

    @field_validator("drop_columns")
    @classmethod
    def _unique_columns(cls, value: list[str]) -> list[str]:
        cleaned = [item.strip() for item in value if item and item.strip()]
        if len(cleaned) != len(set(cleaned)):
            raise ValueError("drop_columns must not contain duplicates.")
        return cleaned


class QualityGates(BaseModel):
    """Optional hard gates evaluated by the Data Agent."""

    model_config = ConfigDict(extra="forbid")

    require_columns: list[str] = Field(default_factory=list)
    max_null_fraction: float | None = Field(default=None, ge=0.0, le=1.0)
    max_duplicate_fraction: float | None = Field(default=None, ge=0.0, le=1.0)
    fail_on_schema_mismatch: bool = True

    @field_validator("require_columns")
    @classmethod
    def _strip_columns(cls, value: list[str]) -> list[str]:
        return [item.strip() for item in value if item and item.strip()]


class ColumnMissingStats(BaseModel):
    model_config = ConfigDict(extra="forbid")

    count: int = Field(..., ge=0)
    fraction: float = Field(..., ge=0.0, le=1.0)


class DuplicateStats(BaseModel):
    model_config = ConfigDict(extra="forbid")

    count: int = Field(..., ge=0)
    fraction: float = Field(..., ge=0.0, le=1.0)


class InvalidValueIssue(BaseModel):
    model_config = ConfigDict(extra="forbid")

    column: str = Field(..., min_length=1)
    reason: str = Field(..., min_length=1)
    count: int = Field(..., ge=0)


class SchemaIssue(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str = Field(..., min_length=1)
    message: str = Field(..., min_length=1)


class QualityReport(BaseModel):
    """Data-quality summary attached to a Data Agent result."""

    model_config = ConfigDict(extra="forbid")

    passed: bool
    missing: dict[str, ColumnMissingStats] = Field(default_factory=dict)
    duplicates: DuplicateStats = Field(
        default_factory=lambda: DuplicateStats(count=0, fraction=0.0)
    )
    invalids: list[InvalidValueIssue] = Field(default_factory=list)
    schema_issues: list[SchemaIssue] = Field(default_factory=list)


class DatasetLineage(BaseModel):
    """Source → processed dataset lineage."""

    model_config = ConfigDict(extra="forbid")

    source_dataset_id: str
    processed_dataset_id: str
    source_checksum_sha256: str
    processed_checksum_sha256: str
    transform_hash: str

    @field_validator("source_dataset_id", "processed_dataset_id")
    @classmethod
    def _dataset_ids(cls, value: str) -> str:
        return parse_dataset_uuid(value)

    @field_validator(
        "source_checksum_sha256",
        "processed_checksum_sha256",
        "transform_hash",
    )
    @classmethod
    def _checksums(cls, value: str) -> str:
        return parse_checksum_sha256(value)

    @model_validator(mode="after")
    def _distinct_datasets(self) -> DatasetLineage:
        if self.source_dataset_id == self.processed_dataset_id:
            raise ValueError(
                "source_dataset_id and processed_dataset_id must differ."
            )
        return self


class DataAgentRequest(BaseModel):
    """Input contract for the Data Agent."""

    model_config = ConfigDict(extra="forbid")

    pipeline_run_id: str = Field(..., min_length=1)
    request_id: str = Field(..., min_length=1)
    source_dataset_id: str
    name: str | None = None
    cleaning: CleaningConfig = Field(default_factory=CleaningConfig)
    quality_gates: QualityGates = Field(default_factory=QualityGates)
    target_format: str | None = Field(
        default=None,
        description="Optional csv|parquet override; default keeps source format.",
    )
    bucket: str | None = None

    @field_validator("pipeline_run_id", "request_id")
    @classmethod
    def _ids(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("must be non-empty.")
        return cleaned

    @field_validator("source_dataset_id")
    @classmethod
    def _source_id(cls, value: str) -> str:
        return parse_dataset_uuid(value)

    @field_validator("target_format")
    @classmethod
    def _format(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip().lower()
        if cleaned not in {"csv", "parquet"}:
            raise ValueError("target_format must be csv or parquet.")
        return cleaned

    def as_pipeline_ref(self) -> PipelineRef:
        return PipelineRef(
            pipeline_run_id=self.pipeline_run_id,
            request_id=self.request_id,
        )


class DataAgentResult(BaseModel):
    """Output contract from the Data Agent to the Training Agent.

    On ``SUCCEEDED``, ``processed_dataset_id`` is the new registry UUID
    (maps to existing ``datasets.id`` / ``DatasetResponse.id``) and
    ``checksum_sha256`` is the processed file digest.
    """

    model_config = ConfigDict(extra="forbid")

    status: AgentStatus
    pipeline_run_id: str = Field(..., min_length=1)
    request_id: str = Field(..., min_length=1)
    source_dataset_id: str
    processed_dataset_id: str | None = None
    checksum_sha256: str | None = None
    format: str | None = None
    size_bytes: int | None = Field(default=None, ge=0)
    dataset_schema: DatasetSchema | None = None
    quality_report: QualityReport
    lineage: DatasetLineage | None = None
    transform_hash: str | None = None
    error: AgentError | None = None

    @field_validator("pipeline_run_id", "request_id")
    @classmethod
    def _ids(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("must be non-empty.")
        return cleaned

    @field_validator("source_dataset_id")
    @classmethod
    def _source_id(cls, value: str) -> str:
        return parse_dataset_uuid(value)

    @field_validator("processed_dataset_id")
    @classmethod
    def _processed_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return parse_dataset_uuid(value)

    @field_validator("checksum_sha256", "transform_hash")
    @classmethod
    def _optional_checksum(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return parse_checksum_sha256(value)

    @field_validator("format")
    @classmethod
    def _format(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip().lower()
        if cleaned not in {"csv", "parquet"}:
            raise ValueError("format must be csv or parquet.")
        return cleaned

    @model_validator(mode="after")
    def _status_invariants(self) -> DataAgentResult:
        if self.status == "SUCCEEDED":
            missing = [
                name
                for name, present in (
                    ("processed_dataset_id", self.processed_dataset_id),
                    ("checksum_sha256", self.checksum_sha256),
                    ("format", self.format),
                    ("size_bytes", self.size_bytes is not None),
                    ("dataset_schema", self.dataset_schema),
                    ("lineage", self.lineage),
                    ("transform_hash", self.transform_hash),
                )
                if not present
            ]
            if missing:
                raise ValueError(
                    "SUCCEEDED DataAgentResult requires: "
                    + ", ".join(missing)
                )
            if not self.quality_report.passed:
                raise ValueError(
                    "SUCCEEDED DataAgentResult requires quality_report.passed=true."
                )
            assert self.lineage is not None
            if self.lineage.processed_dataset_id != self.processed_dataset_id:
                raise ValueError(
                    "lineage.processed_dataset_id must match processed_dataset_id."
                )
            if self.lineage.source_dataset_id != self.source_dataset_id:
                raise ValueError(
                    "lineage.source_dataset_id must match source_dataset_id."
                )
            if self.lineage.processed_checksum_sha256 != self.checksum_sha256:
                raise ValueError(
                    "lineage.processed_checksum_sha256 must match checksum_sha256."
                )
            if self.lineage.transform_hash != self.transform_hash:
                raise ValueError(
                    "lineage.transform_hash must match transform_hash."
                )
            if self.error is not None:
                raise ValueError("SUCCEEDED DataAgentResult must not set error.")
            return self

        if self.error is None:
            raise ValueError(f"{self.status} DataAgentResult requires error.")

        success_only = {
            "processed_dataset_id": self.processed_dataset_id,
            "checksum_sha256": self.checksum_sha256,
            "format": self.format,
            "size_bytes": self.size_bytes,
            "dataset_schema": self.dataset_schema,
            "lineage": self.lineage,
            "transform_hash": self.transform_hash,
        }
        present = [name for name, value in success_only.items() if value is not None]
        if present:
            raise ValueError(
                f"{self.status} DataAgentResult must not set success-only fields: "
                + ", ".join(present)
            )
        # quality_report remains available (including failed quality checks).
        return self

    def to_training_lineage_checksum(self) -> str:
        """Checksum field name used by Training/QA (dataset_checksum_sha256)."""
        if self.checksum_sha256 is None:
            raise ValueError("checksum_sha256 is required for Training handoff.")
        return self.checksum_sha256
