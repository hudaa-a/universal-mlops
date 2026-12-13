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
