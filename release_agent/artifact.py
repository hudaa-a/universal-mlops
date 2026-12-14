"""Build a reproducible on-disk deployment artifact for a release."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from contracts.gate import ReleaseRequest
from release_agent.k8s.manifests import (
    deployment_name,
    documents_to_json,
    render_deployment_documents,
)


def prepare_deployment_artifact(
    request: ReleaseRequest,
    *,
    namespace: str,
    container_image: str,
    mlflow_tracking_uri: str,
    output_dir: str | Path,
    host_alias_ip: str | None = None,
) -> Path:
    """Write manifests + metadata JSON under ``output_dir``; return root path."""
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    documents = render_deployment_documents(
        request,
        namespace=namespace,
        container_image=container_image,
        mlflow_tracking_uri=mlflow_tracking_uri,
        host_alias_ip=host_alias_ip,
    )
    manifests_path = root / "manifests.json"
    manifests_path.write_text(documents_to_json(documents), encoding="utf-8")

    meta: dict[str, Any] = {
        "pipeline_run_id": request.pipeline_run_id,
        "request_id": request.request_id,
        "run_id": request.run_id,
        "model_uri": request.model_uri,
        "processed_dataset_id": request.processed_dataset_id,
        "deployment_name": deployment_name(request),
        "namespace": namespace,
        "container_image": container_image,
        "mlflow_tracking_uri": mlflow_tracking_uri,
        "host_alias_ip": host_alias_ip,
        "deployment_target": request.deployment_target,
        "approver": request.human_approval.approver,
        "approved_at": (
            request.human_approval.approved_at.isoformat()
            if request.human_approval.approved_at
            else None
        ),
        "policy_id": request.quality_gate.policy_id,
        "registered_model_name": request.registered_model_name,
        "model_version": request.model_version,
    }
    (root / "release_metadata.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return root
