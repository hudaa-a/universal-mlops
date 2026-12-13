"""Clearly labelled preview fixtures for visual demos only.

These values are NEVER returned as live backend data unless
FRONTEND_PREVIEW_MODE=true, and the UI must show a preview banner.
"""

from __future__ import annotations

from typing import Any

PREVIEW_LABEL = "PREVIEW DATA — not from the Universal MLOps API"


def preview_overview() -> dict[str, Any]:
    return {
        "source": "preview",
        "label": PREVIEW_LABEL,
        "metrics": {
            "datasets": 12,
            "experiments": 8,
            "runs": 47,
            "registered_models": 5,
        },
        "infra": {
            "api": "ok",
            "postgres": "ok",
            "minio": "ok",
            "mlflow": "ok",
        },
        "recent_experiments": [
            {
                "name": "churn-baseline",
                "experiment_id": "1",
                "lifecycle_stage": "active",
                "last_update_time": "2026-03-10T14:22:00Z",
            },
            {
                "name": "fraud-detection-v2",
                "experiment_id": "2",
                "lifecycle_stage": "active",
                "last_update_time": "2026-03-09T09:10:00Z",
            },
            {
                "name": "demand-forecast",
                "experiment_id": "3",
                "lifecycle_stage": "active",
                "last_update_time": "2026-03-08T18:40:00Z",
            },
        ],
        "recent_runs": [
            {
                "run_id": "a1b2c3d4e5f60718",
                "run_name": "xgb-tuned-07",
                "experiment_id": "1",
                "status": "FINISHED",
                "start_time": "2026-03-10T14:20:00Z",
            },
            {
                "run_id": "91aa22bb33cc44dd",
                "run_name": "rf-grid-03",
                "experiment_id": "2",
                "status": "RUNNING",
                "start_time": "2026-03-10T13:05:00Z",
            },
            {
                "run_id": "deadbeefcafe001",
                "run_name": "lr-baseline",
                "experiment_id": "1",
                "status": "FAILED",
                "start_time": "2026-03-10T11:48:00Z",
            },
            {
                "run_id": "1122334455667788",
                "run_name": "nn-early-stop",
                "experiment_id": "3",
                "status": "FINISHED",
                "start_time": "2026-03-09T22:15:00Z",
            },
        ],
        "run_status_distribution": {
            "FINISHED": 31,
            "RUNNING": 4,
            "FAILED": 9,
            "KILLED": 3,
        },
    }


def preview_datasets() -> dict[str, Any]:
    """Sample DatasetListResponse-shaped fixtures for the Datasets page."""
    return {
        "source": "preview",
        "label": PREVIEW_LABEL,
        "limit": 100,
        "offset": 0,
        "items": [
            {
                "id": "11111111-1111-1111-1111-111111111111",
                "name": "demo-customers",
                "format": "csv",
                "bucket": "datasets",
                "object_key": (
                    "datasets/aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa/"
                    "customers.csv"
                ),
                "original_filename": "customers.csv",
                "content_type": "text/csv",
                "size_bytes": 4096,
                "checksum_sha256": "a" * 64,
                "status": "ready",
                "created_at": "2026-03-10T12:00:00+00:00",
                "updated_at": "2026-03-10T12:01:00+00:00",
            },
            {
                "id": "22222222-2222-2222-2222-222222222222",
                "name": "demo-features",
                "format": "parquet",
                "bucket": "datasets",
                "object_key": (
                    "datasets/bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb/"
                    "features.parquet"
                ),
                "original_filename": "features.parquet",
                "content_type": "application/vnd.apache.parquet",
                "size_bytes": 8192,
                "checksum_sha256": "b" * 64,
                "status": "pending",
                "created_at": "2026-03-11T09:30:00+00:00",
                "updated_at": "2026-03-11T09:30:00+00:00",
            },
        ],
    }
