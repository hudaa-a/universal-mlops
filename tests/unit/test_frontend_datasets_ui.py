"""Lightweight UI-contract tests for the Datasets page helpers."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest

FRONTEND_ROOT = Path(__file__).resolve().parents[2] / "frontend"
if str(FRONTEND_ROOT) not in sys.path:
    sys.path.insert(0, str(FRONTEND_ROOT))


def test_datasets_view_module_imports():
    pytest.importorskip("streamlit")
    module = importlib.import_module("views.datasets")
    assert callable(module.render)


def test_datasets_service_exports_expected_operations():
    module = importlib.import_module("services.datasets")
    for name in (
        "list_datasets",
        "upload_dataset",
        "verify_dataset",
        "download_dataset",
        "validate_upload_filename",
        "datasets_as_table_rows",
    ):
        assert hasattr(module, name)
