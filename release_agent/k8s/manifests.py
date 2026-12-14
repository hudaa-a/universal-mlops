"""Render reproducible Kubernetes manifests for model release.

The project has no checked-in cluster charts yet. Manifests are generated
from the approved ``ReleaseRequest`` so the Release Agent owns the only
write path to the cluster.
"""

from __future__ import annotations

import json
from typing import Any

from contracts.gate import ReleaseRequest


def deployment_name(request: ReleaseRequest) -> str:
    """Deterministic DNS-1123-ish deployment name from pipeline + request."""
    suffix = request.request_id.replace("-", "")[:12].lower()
    return f"mlops-model-{suffix}"


def render_deployment_documents(
    request: ReleaseRequest,
    *,
    namespace: str,
    container_image: str,
    mlflow_tracking_uri: str,
    host_alias_ip: str | None = None,
) -> list[dict[str, Any]]:
    """Return Deployment + Service documents for ``kubectl apply -f -``.

    When ``host_alias_ip`` is set, pods get a ``hostAliases`` entry for
    ``host.minikube.internal`` (optional local fallback). When ``None`` or
    blank, no ``hostAliases`` are generated.
    """
    tracking = (mlflow_tracking_uri or "").strip()
    if not tracking:
        raise ValueError("mlflow_tracking_uri is required for model pods.")

    name = deployment_name(request)
    labels = {
        "app": "mlops-model",
        "pipeline_run_id": _label_value(request.pipeline_run_id),
        "request_id": _label_value(request.request_id),
        "mlflow_run_id": _label_value(request.run_id),
    }
    annotations = {
        "mlops.universal/model-uri": request.model_uri,
        "mlops.universal/processed-dataset-id": request.processed_dataset_id,
        "mlops.universal/approver": request.human_approval.approver,
        "mlops.universal/policy-id": request.quality_gate.policy_id,
        "mlops.universal/mlflow-tracking-uri": tracking,
    }
    if request.registered_model_name:
        annotations["mlops.universal/registered-model"] = request.registered_model_name
    if request.model_version:
        annotations["mlops.universal/model-version"] = request.model_version

    deployment = {
        "apiVersion": "apps/v1",
        "kind": "Deployment",
        "metadata": {
            "name": name,
            "namespace": namespace,
            "labels": labels,
            "annotations": annotations,
        },
        "spec": {
            "replicas": 1,
            "revisionHistoryLimit": 5,
            "selector": {"matchLabels": {"app": "mlops-model", "release": name}},
            "template": {
                "metadata": {
                    "labels": {**labels, "release": name},
                    "annotations": annotations,
                },
                "spec": {
                    "containers": [
                        {
                            "name": "model-server",
                            "image": container_image,
                            "imagePullPolicy": "IfNotPresent",
                            "ports": [{"containerPort": 8080, "name": "http"}],
                            "env": [
                                {
                                    "name": "MODEL_URI",
                                    "value": request.model_uri,
                                },
                                {
                                    "name": "MLFLOW_TRACKING_URI",
                                    "value": tracking,
                                },
                                {
                                    "name": "MLFLOW_RUN_ID",
                                    "value": request.run_id,
                                },
                                {
                                    "name": "PROCESSED_DATASET_ID",
                                    "value": request.processed_dataset_id,
                                },
                            ],
                            "readinessProbe": {
                                "httpGet": {"path": "/ready", "port": "http"},
                                "initialDelaySeconds": 5,
                                "periodSeconds": 10,
                            },
                        }
                    ]
                },
            },
        },
    }
    alias_ip = (host_alias_ip or "").strip() or None
    if alias_ip is not None:
        deployment["spec"]["template"]["spec"]["hostAliases"] = [
            {
                "ip": alias_ip,
                "hostnames": ["host.minikube.internal"],
            }
        ]
    service = {
        "apiVersion": "v1",
        "kind": "Service",
        "metadata": {
            "name": name,
            "namespace": namespace,
            "labels": labels,
        },
        "spec": {
            "selector": {"app": "mlops-model", "release": name},
            "ports": [
                {"name": "http", "port": 80, "targetPort": "http"},
            ],
        },
    }
    return [deployment, service]


def documents_to_json(documents: list[dict[str, Any]]) -> str:
    """Serialize multi-doc JSON list for artifact storage / kubectl."""
    return json.dumps(documents, indent=2, sort_keys=True)


def _label_value(raw: str) -> str:
    """Kubernetes labels must be short; keep a stable truncated form."""
    cleaned = "".join(ch if ch.isalnum() or ch in "-_." else "-" for ch in raw)
    return cleaned[:63].strip("-_.") or "x"
