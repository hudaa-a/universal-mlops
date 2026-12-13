"""Training Agent request/result contracts."""

from __future__ import annotations

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from contracts.common import AgentError, DatasetSchema
from contracts.data import DatasetLineage
from contracts.enums import AgentStatus, RegistryOutcome, TaskType
from contracts.validators import (
    parse_checksum_sha256,
    parse_dataset_uuid,
    parse_runs_model_uri,
    require_finite_metrics,
)


class TrainingRequest(BaseModel):
    """Input contract for the Training Agent.

    ``target_column`` and ``task_type`` are chosen by Training (or the
    orchestrator), not by the Data Agent. Data only supplies ``schema``.
    """

    model_config = ConfigDict(extra="forbid")

    pipeline_run_id: str = Field(..., min_length=1)
    request_id: str = Field(..., min_length=1)
    processed_dataset_id: str = Field(
        ...,
        description="Maps to datasets.id / DatasetResponse.id of the processed artifact.",
    )
    dataset_checksum_sha256: str = Field(
        ...,
        description="Processed dataset SHA-256 (from DataAgentResult.checksum_sha256).",
    )
    dataset_schema: DatasetSchema
    source_dataset_id: str | None = None
    transform_hash: str | None = None
    task_type: TaskType
    target_column: str = Field(..., min_length=1)
    feature_columns: list[str] | None = Field(
        default=None,
        description="If omitted, all schema columns except target_column.",
    )
    model_type: str | None = Field(
        default=None,
        min_length=1,
        description="Optional estimator hint, e.g. RandomForestClassifier.",
    )
    random_seed: int = 42
    hyperparams: dict[str, str | int | float | bool] = Field(default_factory=dict)
    experiment_name: str | None = None
    register_candidate: bool = Field(
        default=False,
        description="Optional Model Registry registration with candidate alias only.",
    )
    registered_model_name: str | None = None

    @field_validator("pipeline_run_id", "request_id", "target_column")
    @classmethod
    def _non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("must be non-empty.")
        return cleaned

    @field_validator("processed_dataset_id", "source_dataset_id")
    @classmethod
    def _dataset_ids(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return parse_dataset_uuid(value)

    @field_validator("dataset_checksum_sha256", "transform_hash")
    @classmethod
    def _checksums(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return parse_checksum_sha256(value)

    @field_validator("feature_columns")
    @classmethod
    def _features(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        cleaned = [item.strip() for item in value]
        if not cleaned or any(not item for item in cleaned):
            raise ValueError("feature_columns must be non-empty names.")
        if len(cleaned) != len(set(cleaned)):
            raise ValueError("feature_columns must not contain duplicates.")
        return cleaned

    @model_validator(mode="after")
    def _validate_columns_and_registry(self) -> TrainingRequest:
        names = set(self.dataset_schema.column_names)
        if self.target_column not in names:
            raise ValueError(
                f"target_column {self.target_column!r} is not in "
                "dataset_schema.columns."
            )

        if self.feature_columns is None:
            features = [
                name
                for name in self.dataset_schema.column_names
                if name != self.target_column
            ]
        else:
            features = list(self.feature_columns)
            unknown = [name for name in features if name not in names]
            if unknown:
                raise ValueError(
                    f"feature_columns not in dataset_schema: {unknown}."
                )

        if self.target_column in features:
            raise ValueError(
                "target_column must not appear in feature_columns."
            )
        if not features:
            raise ValueError("at least one feature column is required.")

        if self.register_candidate and not (
            self.registered_model_name and self.registered_model_name.strip()
        ):
            raise ValueError(
                "registered_model_name is required when register_candidate=true."
            )
        # Normalize resolved features for downstream agents.
        self.feature_columns = features
        return self


class TrainingResult(BaseModel):
    """Output contract from Training to QA.

    On ``SUCCEEDED``, training produced a reloadable ``model_uri``.
    Registry registration is optional and reported separately so a
    registry failure does not rewrite a successful training outcome.
    """

    model_config = ConfigDict(extra="forbid")

    status: AgentStatus
    pipeline_run_id: str = Field(..., min_length=1)
    request_id: str = Field(..., min_length=1)
    experiment_id: str | None = None
    run_id: str | None = None
    model_uri: str | None = None
    artifact_path: str | None = None
    task_type: TaskType | None = None
    target_column: str | None = None
    feature_columns: list[str] | None = None
    model_type: str | None = None
    random_seed: int | None = None
    params: dict[str, str] = Field(default_factory=dict)
    metrics: dict[str, float] = Field(default_factory=dict)
    processed_dataset_id: str | None = None
    source_dataset_id: str | None = None
    dataset_checksum_sha256: str | None = None
    transform_hash: str | None = None
    lineage: DatasetLineage | None = None
    registry_outcome: RegistryOutcome = "SKIPPED"
    registered_model_name: str | None = None
    model_version: str | None = None
    candidate_alias: str | None = None
    registry_error: AgentError | None = None
    error: AgentError | None = None

    @field_validator("pipeline_run_id", "request_id")
    @classmethod
    def _ids(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("must be non-empty.")
        return cleaned

    @field_validator("processed_dataset_id", "source_dataset_id")
    @classmethod
    def _dataset_ids(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return parse_dataset_uuid(value)

    @field_validator("dataset_checksum_sha256", "transform_hash")
    @classmethod
    def _checksums(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return parse_checksum_sha256(value)

    @field_validator("model_uri")
    @classmethod
    def _model_uri(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return parse_runs_model_uri(value)

    @field_validator("metrics")
    @classmethod
    def _finite_metrics(cls, value: dict[str, float]) -> dict[str, float]:
        return require_finite_metrics(value)

    @model_validator(mode="after")
    def _status_invariants(self) -> TrainingResult:
        if self.status == "SUCCEEDED":
            checks = [
                ("experiment_id", bool(self.experiment_id)),
                ("run_id", bool(self.run_id)),
                ("model_uri", bool(self.model_uri)),
                ("artifact_path", bool(self.artifact_path)),
                ("task_type", self.task_type is not None),
                ("target_column", bool(self.target_column)),
                (
                    "feature_columns",
                    bool(self.feature_columns) and len(self.feature_columns) > 0,
                ),
                ("model_type", bool(self.model_type)),
                ("random_seed", self.random_seed is not None),
                ("processed_dataset_id", bool(self.processed_dataset_id)),
                ("dataset_checksum_sha256", bool(self.dataset_checksum_sha256)),
                ("lineage", self.lineage is not None),
            ]
            missing = [name for name, ok in checks if not ok]
            if missing:
                raise ValueError(
                    "SUCCEEDED TrainingResult requires: " + ", ".join(missing)
                )
            if self.error is not None:
                raise ValueError("SUCCEEDED TrainingResult must not set error.")

            assert self.model_uri is not None and self.run_id is not None
            expected_prefix = f"runs:/{self.run_id.strip()}/"
            if not self.model_uri.startswith(expected_prefix):
                raise ValueError("model_uri run_id segment must match run_id.")
            if (
                self.target_column
                and self.feature_columns
                and self.target_column in self.feature_columns
            ):
                raise ValueError(
                    "target_column must not appear in feature_columns."
                )
            if self.lineage is not None:
                if self.lineage.processed_dataset_id != self.processed_dataset_id:
                    raise ValueError(
                        "lineage.processed_dataset_id must match "
                        "processed_dataset_id."
                    )
                if (
                    self.lineage.processed_checksum_sha256
                    != self.dataset_checksum_sha256
                ):
                    raise ValueError(
                        "lineage.processed_checksum_sha256 must match "
                        "dataset_checksum_sha256."
                    )
                if (
                    self.source_dataset_id is not None
                    and self.lineage.source_dataset_id != self.source_dataset_id
                ):
                    raise ValueError(
                        "lineage.source_dataset_id must match source_dataset_id."
                    )
            if self.registry_outcome == "FAILED":
                if self.registry_error is None:
                    raise ValueError(
                        "registry_outcome=FAILED requires registry_error."
                    )
            elif self.registry_error is not None:
                raise ValueError(
                    "registry_error is only allowed when registry_outcome=FAILED."
                )
            if self.registry_outcome == "REGISTERED":
                if not self.registered_model_name or not self.model_version:
                    raise ValueError(
                        "registry_outcome=REGISTERED requires "
                        "registered_model_name and model_version."
                    )
                if not self.candidate_alias:
                    raise ValueError(
                        "registry_outcome=REGISTERED requires candidate_alias."
                    )
            return self

        if self.error is None:
            raise ValueError(f"{self.status} TrainingResult requires error.")
        return self
