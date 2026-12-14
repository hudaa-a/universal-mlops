"""Release Agent orchestration: ReleaseRequest → ReleaseResult.

Public entry point::

    from release_agent import release_model
    result = release_model(request)

Deployment touches Kubernetes **only** through this package. Quality Gate
eligibility and explicit human approval are mandatory. Champion promotion
happens only after a successful apply.
"""

from __future__ import annotations

import tempfile
from typing import Any, Mapping

from contracts.common import AgentError
from contracts.gate import ReleaseRequest
from db.config import PostgresSettings
from release_agent.artifact import prepare_deployment_artifact
from release_agent.errors import (
    ReleaseAgentError,
    ReleaseApprovalError,
    ReleaseConfigurationError,
    ReleaseDeployError,
    ReleaseGateError,
    ReleaseMetadataError,
    ReleaseValidationError,
)
from release_agent.k8s.config import ReleaseKubeSettings, get_kube_settings
from release_agent.k8s.deployer import Deployer, KubectlDeployer
from release_agent.k8s.manifests import (
    deployment_name,
    render_deployment_documents,
)
from release_agent.promote import promote_champion_alias
from release_agent.results import ReleaseResult
from release_agent.validation import (
    assert_gate_and_approval,
    coerce_release_request,
    verify_candidate_metadata,
)
from tracking.config import MlflowSettings


def release_model(
    request: ReleaseRequest | Mapping[str, Any],
    *,
    mlflow_settings: MlflowSettings | None = None,
    postgres_settings: PostgresSettings | None = None,
    kube_settings: ReleaseKubeSettings | None = None,
    deployer: Deployer | None = None,
    artifact_dir: str | None = None,
    verify_registry: bool = True,
    promote_champion: bool = True,
    require_persisted_authorization: bool = True,
) -> ReleaseResult:
    """Validate approval/gate/metadata, deploy to Kubernetes, optional promote.

    Parameters
    ----------
    request:
        ``ReleaseRequest`` or mapping (invalid approval/gate → FAILED/ERROR).
    mlflow_settings:
        Optional Tracking settings for candidate verification.
    postgres_settings:
        Used to load persisted Quality Gate and human approval (required for
        authorization when ``require_persisted_authorization`` is true).
    kube_settings:
        Optional Kubernetes settings (defaults to env via ``get_kube_settings``).
    deployer:
        Injected deployer (tests). Default: ``KubectlDeployer``.
    artifact_dir:
        Directory for reproducible manifests; temp dir if omitted.
    verify_registry:
        When true, verify registered model version if provided on the request.
    promote_champion:
        When true and registry ids are present, set alias ``champion`` **after**
        a successful deploy (never before approval).
    require_persisted_authorization:
        When true (default), refuse deploy unless persisted gate+APPROVED
        approval match the request. Client payloads alone cannot authorize.
    """
    pipeline_run_id = "unknown"
    request_id = "unknown"
    phase = "VALIDATION"

    try:
        validated = coerce_release_request(request)
        pipeline_run_id = validated.pipeline_run_id
        request_id = validated.request_id
        assert_gate_and_approval(
            validated,
            postgres_settings=postgres_settings,
            require_persisted=require_persisted_authorization,
        )

        meta = verify_candidate_metadata(
            validated,
            mlflow_settings=mlflow_settings,
            verify_registry=verify_registry,
        )

        settings = kube_settings or get_kube_settings()
        active_deployer: Deployer = deployer or KubectlDeployer(settings)

        phase = "ARTIFACT"
        out_dir = artifact_dir or tempfile.mkdtemp(prefix="mlops-release-")
        artifact_root = prepare_deployment_artifact(
            validated,
            namespace=settings.namespace,
            container_image=settings.container_image,
            mlflow_tracking_uri=settings.mlflow_tracking_uri,
            host_alias_ip=settings.host_alias_ip,
            output_dir=out_dir,
        )
        documents = render_deployment_documents(
            validated,
            namespace=settings.namespace,
            container_image=settings.container_image,
            mlflow_tracking_uri=settings.mlflow_tracking_uri,
            host_alias_ip=settings.host_alias_ip,
        )
        name = deployment_name(validated)

        phase = "DEPLOY"
        previous_revision = active_deployer.current_revision(name)
        try:
            outcome = active_deployer.apply(documents, deployment_name=name)
        except ReleaseDeployError as exc:
            rolled = False
            try:
                if previous_revision is not None:
                    active_deployer.rollback(
                        deployment_name=name,
                        previous_revision=previous_revision,
                    )
                    rolled = True
            except Exception:
                rolled = False
            return _failed(
                pipeline_run_id=pipeline_run_id,
                request_id=request_id,
                phase="DEPLOY",
                code="DEPLOY_FAILED",
                message=str(exc),
                retryable=True,
                run_id=validated.run_id,
                model_uri=validated.model_uri,
                processed_dataset_id=validated.processed_dataset_id,
                deployment_target=validated.deployment_target,
                deployment_name=name,
                namespace=settings.namespace,
                artifact_path=str(artifact_root),
                rolled_back=rolled,
                previous_revision=previous_revision,
            )

        promoted_alias = None
        if (
            promote_champion
            and validated.registered_model_name
            and validated.model_version
        ):
            phase = "PROMOTE"
            try:
                promoted_alias = promote_champion_alias(
                    registered_model_name=validated.registered_model_name,
                    model_version=validated.model_version,
                    settings=mlflow_settings,
                )
            except ReleaseDeployError as exc:
                # Deploy succeeded; promotion failure is FAILED with rollback
                # of the deployment to keep cluster/registry consistent.
                rolled = False
                try:
                    active_deployer.rollback(
                        deployment_name=name,
                        previous_revision=outcome.previous_revision,
                    )
                    rolled = True
                except Exception:
                    rolled = False
                return _failed(
                    pipeline_run_id=pipeline_run_id,
                    request_id=request_id,
                    phase="PROMOTE",
                    code="PROMOTE_FAILED",
                    message=str(exc),
                    retryable=True,
                    run_id=validated.run_id,
                    model_uri=validated.model_uri,
                    processed_dataset_id=validated.processed_dataset_id,
                    deployment_target=validated.deployment_target,
                    deployment_name=name,
                    namespace=outcome.namespace,
                    artifact_path=str(artifact_root),
                    revision=outcome.revision,
                    previous_revision=outcome.previous_revision,
                    rolled_back=rolled,
                )

        return ReleaseResult(
            status="SUCCEEDED",
            pipeline_run_id=pipeline_run_id,
            request_id=request_id,
            phase="COMPLETED",
            run_id=validated.run_id,
            model_uri=validated.model_uri,
            processed_dataset_id=validated.processed_dataset_id,
            deployment_target=validated.deployment_target,
            deployment_name=name,
            namespace=outcome.namespace,
            revision=outcome.revision,
            previous_revision=outcome.previous_revision,
            rolled_back=False,
            artifact_path=str(artifact_root),
            promoted_alias=promoted_alias,
            registered_model_name=validated.registered_model_name,
            model_version=validated.model_version,
            metadata={
                **meta,
                "approver": validated.human_approval.approver,
                "policy_id": validated.quality_gate.policy_id,
                "dry_run": str(outcome.dry_run).lower(),
            },
        )

    except ReleaseApprovalError as exc:
        return _failed(
            pipeline_run_id=pipeline_run_id,
            request_id=request_id,
            phase="VALIDATION",
            code="APPROVAL_REFUSED",
            message=str(exc),
            retryable=False,
        )
    except ReleaseGateError as exc:
        return _failed(
            pipeline_run_id=pipeline_run_id,
            request_id=request_id,
            phase="VALIDATION",
            code="GATE_REFUSED",
            message=str(exc),
            retryable=False,
        )
    except ReleaseMetadataError as exc:
        return _failed(
            pipeline_run_id=pipeline_run_id,
            request_id=request_id,
            phase="VALIDATION",
            code="INVALID_METADATA",
            message=str(exc),
            retryable=False,
        )
    except ReleaseValidationError as exc:
        return _failed(
            pipeline_run_id=pipeline_run_id,
            request_id=request_id,
            phase="VALIDATION",
            code="VALIDATION_ERROR",
            message=str(exc),
            retryable=False,
        )
    except ReleaseConfigurationError as exc:
        return _failed(
            pipeline_run_id=pipeline_run_id,
            request_id=request_id,
            phase=phase,  # type: ignore[arg-type]
            code="CONFIGURATION_ERROR",
            message=str(exc),
            retryable=True,
        )
    except ReleaseDeployError as exc:
        return _failed(
            pipeline_run_id=pipeline_run_id,
            request_id=request_id,
            phase="DEPLOY",
            code="DEPLOY_FAILED",
            message=str(exc),
            retryable=True,
        )
    except ReleaseAgentError as exc:
        return _failed(
            pipeline_run_id=pipeline_run_id,
            request_id=request_id,
            phase=phase,  # type: ignore[arg-type]
            code="RELEASE_ERROR",
            message=str(exc),
            retryable=False,
        )
    except Exception as exc:
        return _failed(
            pipeline_run_id=pipeline_run_id,
            request_id=request_id,
            phase=phase,  # type: ignore[arg-type]
            code="INTERNAL_ERROR",
            message=str(exc) or "Unexpected release failure.",
            retryable=False,
        )


def _failed(
    *,
    pipeline_run_id: str,
    request_id: str,
    phase: str,
    code: str,
    message: str,
    retryable: bool,
    run_id: str | None = None,
    model_uri: str | None = None,
    processed_dataset_id: str | None = None,
    deployment_target: str | None = None,
    deployment_name: str | None = None,
    namespace: str | None = None,
    artifact_path: str | None = None,
    revision: str | None = None,
    previous_revision: str | None = None,
    rolled_back: bool = False,
) -> ReleaseResult:
    pipe = (pipeline_run_id or "unknown").strip() or "unknown"
    req = (request_id or "unknown").strip() or "unknown"
    return ReleaseResult(
        status="FAILED",
        pipeline_run_id=pipe,
        request_id=req,
        phase=phase,  # type: ignore[arg-type]
        run_id=run_id,
        model_uri=model_uri,
        processed_dataset_id=processed_dataset_id,
        deployment_target=deployment_target,
        deployment_name=deployment_name,
        namespace=namespace,
        revision=revision,
        previous_revision=previous_revision,
        rolled_back=rolled_back,
        artifact_path=artifact_path,
        error=AgentError(code=code, message=message, retryable=retryable),
    )
