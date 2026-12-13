"""Domain exceptions for Data Agent processing (Phase 1).

These errors cover local tabular IO, profiling, cleaning and quality
gates. They do not wrap MinIO/Postgres registration failures (those
remain in ``datasets.errors``).
"""

from __future__ import annotations


class DataAgentError(Exception):
    """Base error for Data Agent processing failures."""


class UnsupportedFormatError(DataAgentError):
    """File format is not CSV or Parquet."""


class DataLoadError(DataAgentError):
    """Loading a tabular file failed (missing, empty, or malformed)."""


class DataSaveError(DataAgentError):
    """Saving a DataFrame to disk failed."""


class InvalidCleaningConfigError(DataAgentError):
    """CleaningConfig references invalid columns or incompatible options."""


class InvalidValueError(DataAgentError):
    """Invalid values encountered under ``invalid_value_strategy='reject'``."""


class QualityGateFailure(DataAgentError):
    """Configured quality gates were not satisfied.

    Prefer returning a ``QualityReport`` with ``passed=False`` from the
    gates module; raise this when a caller requires a hard stop.
    """


class DatasetProcessingError(DataAgentError):
    """Generic processing failure while preparing a dataset."""


class DataAgentRequestConflictError(DataAgentError):
    """The same request_id was reused with a different payload."""


class DataAgentPersistenceError(DataAgentError):
    """Persisting lineage, quality reports, or request results failed."""


class DataAgentIncompleteRequestError(DataAgentError):
    """A request_id exists but has no completed result yet."""
