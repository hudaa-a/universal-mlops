"""Deterministic transform fingerprint for Data Agent cleaning runs."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from contracts.data import CleaningConfig, QualityGates

# Bump when cleaning/profiling semantics change in a breaking way.
DATA_AGENT_VERSION = "1.1.0"


def _canonical_json(payload: dict[str, Any]) -> str:
    """Serialize with sorted keys for stable hashing across dict order."""
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        default=str,
    )


def compute_transform_hash(
    *,
    cleaning: CleaningConfig,
    quality_gates: QualityGates,
    input_format: str,
    output_format: str,
    implementation_version: str = DATA_AGENT_VERSION,
) -> str:
    """Return a lowercase SHA-256 hex digest of the transform specification.

    Identical logical configurations yield identical hashes regardless of
    dictionary key insertion order in ``CleaningConfig.dtype_overrides``.
    """
    input_fmt = str(input_format).strip().lower()
    output_fmt = str(output_format).strip().lower()
    if input_fmt not in {"csv", "parquet"} or output_fmt not in {"csv", "parquet"}:
        raise ValueError(
            "input_format and output_format must be 'csv' or 'parquet'."
        )

    cleaning_payload = cleaning.model_dump(mode="json")
    # Normalize override map key order via sorted JSON encoding below.
    gates_payload = quality_gates.model_dump(mode="json")

    document = {
        "cleaning": cleaning_payload,
        "implementation_version": str(implementation_version).strip(),
        "input_format": input_fmt,
        "output_format": output_fmt,
        "quality_gates": gates_payload,
    }
    encoded = _canonical_json(document).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
