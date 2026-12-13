"""Data Agent package (Phase 1 processing + Phase 2 orchestration)."""

from data_agent.cleaning import apply_cleaning
from data_agent.errors import (
    DataAgentError,
    DataAgentIncompleteRequestError,
    DataAgentPersistenceError,
    DataAgentRequestConflictError,
    DataLoadError,
    DataSaveError,
    DatasetProcessingError,
    InvalidCleaningConfigError,
    InvalidValueError,
    QualityGateFailure,
    UnsupportedFormatError,
)
from data_agent.fingerprint import DATA_AGENT_VERSION, compute_transform_hash
from data_agent.gates import evaluate_quality_gates, profile_and_evaluate
from data_agent.io import detect_format, load_dataframe, save_dataframe
from data_agent.profiling import ProfileResult, build_dataset_schema, profile_dataframe
from data_agent.repository import compute_request_payload_hash
from data_agent.service import prepare_dataset

__all__ = [
    "DATA_AGENT_VERSION",
    "DataAgentError",
    "DataAgentIncompleteRequestError",
    "DataAgentPersistenceError",
    "DataAgentRequestConflictError",
    "DataLoadError",
    "DataSaveError",
    "DatasetProcessingError",
    "InvalidCleaningConfigError",
    "InvalidValueError",
    "ProfileResult",
    "QualityGateFailure",
    "UnsupportedFormatError",
    "apply_cleaning",
    "build_dataset_schema",
    "compute_request_payload_hash",
    "compute_transform_hash",
    "detect_format",
    "evaluate_quality_gates",
    "load_dataframe",
    "prepare_dataset",
    "profile_and_evaluate",
    "profile_dataframe",
    "save_dataframe",
]
