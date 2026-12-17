"""Release Agent orchestration: ReleaseRequest → ReleaseResult.

Public entry point::

    from release_agent import release_model
    result = release_model(request)

Deployment touches Kubernetes **only** through this package. Quality Gate
eligibility and explicit human approval are mandatory. Champion promotion
happens only after rollout verification (and health checks, when enabled).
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
    ReleaseInferenceError,
    ReleaseMetadataError,
    ReleaseReadinessError,
    ReleaseValidationError,
)
from release_agent.k8s.config import ReleaseKubeSettings, get_kube_settings
from release_agent.k8s.deployer import Deployer, KubectlDeployer
from release_agent.k8s.health import (
    ServiceHealthChecker,
    build_kubectl_health_checker,
)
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

_USE_SETTINGS = object()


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
    health_checker: ServiceHealthChecker | None = None,
    predict_payload: Mapping[str, Any] | None | object = _USE_SETTINGS,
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
        a successful rollout and health check (never before approval).
    require_persisted_authorization:
        When true (default), refuse deploy unless persisted gate+APPROVED
        approval match the request. Client payloads alone cannot authorize.
    health_checker:
        Injected ``/ready`` (and optional ``/predict``) checker. When omitted,
        a kubectl checker is used only for ``KubectlDeployer``. In-memory
        deployers do not invent an HTTP success.
    predict_payload:
        Optional ``{"records": ...}`` or ``{"instances": ...}`` body. Omit to
        use ``RELEASE_K8S_PREDICT_PAYLOAD``. Pass ``None`` to disable the check.
        There is no generic payload: model signatures differ.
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
        payload = _coerce_predict_payload(predict_payload, settings)
        previous_revision = active_deployer.current_revision(name)
        confirm_rollback = not settings.dry_run
        try:
            outcome = active_deployer.apply(documents, deployment_name=name)
        except ReleaseDeployError as exc:
            attempted, succeeded = _attempt_rollback(
                active_deployer,
                deployment_name=name,
                previous_revision=previous_revision,
                require_previous=True,
                confirm=confirm_rollback,
            )
            return _deploy_failure(
                pipeline_run_id=pipeline_run_id,
                request_id=request_id,
                phase="DEPLOY",
                code="DEPLOY_FAILED",
                message=_with_rollback_note(
                    str(exc),
                    previous_revision=previous_revision,
                    attempted=attempted,
                    succeeded=succeeded,
                ),
                validated=validated,
                settings=settings,
                name=name,
                namespace=settings.namespace,
                artifact_path=str(artifact_root),
                previous_revision=previous_revision,
                rollback_attempted=attempted,
                rolled_back=succeeded,
            )

        rollout_verified: bool | None = None
        health_passed: bool | None = None
        predict_passed: bool | None = None
        if not settings.dry_run:
            checker = _select_health_checker(
                settings,
                active_deployer,
                health_checker,
            )
            try:
                active_deployer.wait_for_rollout(name)
                rollout_verified = True
                if checker is not None:
                    report = checker.check(
                        service_name=name,
                        namespace=settings.namespace,
                        predict_payload=payload,
                    )
                    health_passed = report.ready
                    predict_passed = True if report.predict_checked else None
            except (ReleaseInferenceError, ReleaseReadinessError, ReleaseDeployError) as exc:
                if isinstance(exc, ReleaseInferenceError):
                    health_passed = True
                elif not isinstance(exc, ReleaseReadinessError):
                    rollout_verified = False
                code = _deploy_error_code(exc)
                attempted, succeeded = _attempt_rollback(
                    active_deployer,
                    deployment_name=name,
                    previous_revision=outcome.previous_revision,
                    require_previous=True,
                    confirm=True,
                )
                return _deploy_failure(
                    pipeline_run_id=pipeline_run_id,
                    request_id=request_id,
                    phase="DEPLOY",
                    code=code,
                    message=_with_rollback_note(
                        str(exc),
                        previous_revision=outcome.previous_revision,
                        attempted=attempted,
                        succeeded=succeeded,
                    ),
                    validated=validated,
                    settings=settings,
                    name=name,
                    namespace=outcome.namespace,
                    artifact_path=str(artifact_root),
                    revision=outcome.revision,
                    previous_revision=outcome.previous_revision,
                    rollout_verified=rollout_verified,
                    health_check_passed=False
                    if isinstance(exc, ReleaseReadinessError)
                    else health_passed,
                    predict_check_passed=False
                    if isinstance(exc, ReleaseInferenceError)
                    else predict_passed,
                    rollback_attempted=attempted,
                    rolled_back=succeeded,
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
                # Rollout already succeeded. Promotion failure rolls the
                # deployment back once, including a first deployment (undo
                # with no stored revision), matching the previous policy.
                attempted, succeeded = _attempt_rollback(
                    active_deployer,
                    deployment_name=name,
                    previous_revision=outcome.previous_revision,
                    require_previous=False,
                    confirm=confirm_rollback,
                )
                return _deploy_failure(
                    pipeline_run_id=pipeline_run_id,
                    request_id=request_id,
                    phase="PROMOTE",
                    code="PROMOTE_FAILED",
                    message=_with_rollback_note(
                        str(exc),
                        previous_revision=outcome.previous_revision,
                        attempted=attempted,
                        succeeded=succeeded,
                    ),
                    validated=validated,
                    settings=settings,
                    name=name,
                    namespace=outcome.namespace,
                    artifact_path=str(artifact_root),
                    revision=outcome.revision,
                    previous_revision=outcome.previous_revision,
                    rollout_verified=rollout_verified,
                    health_check_passed=health_passed,
                    predict_check_passed=predict_passed,
                    rollback_attempted=attempted,
                    rolled_back=succeeded,
                )

        backend = outcome.details.get("mode") or outcome.details.get("tool")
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
            container_image=settings.container_image,
            revision=outcome.revision,
            previous_revision=outcome.previous_revision,
            rollout_verified=rollout_verified,
            health_check_passed=health_passed,
            predict_check_passed=predict_passed,
            rollback_attempted=False,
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
                **(
                    {"rollout_backend": backend}
                    if backend and rollout_verified
                    else {}
                ),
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


def _attempt_rollback(
    deployer: Deployer,
    *,
    deployment_name: str,
    previous_revision: str | None,
    require_previous: bool,
    confirm: bool,
) -> tuple[bool, bool]:
    """Return ``(attempted, succeeded)``. Calls rollback at most once."""
    if require_previous and previous_revision is None:
        return False, False
    try:
        deployer.rollback(
            deployment_name=deployment_name,
            previous_revision=previous_revision,
        )
    except Exception:
        return True, False
    if not confirm:
        return True, True
    try:
        deployer.wait_for_rollout(deployment_name)
    except Exception:
        return True, False
    return True, True


def _with_rollback_note(
    message: str,
    *,
    previous_revision: str | None,
    attempted: bool,
    succeeded: bool,
) -> str:
    if attempted and succeeded and previous_revision is not None:
        return f"{message} Rolled back to the previous revision."
    if attempted and succeeded:
        return f"{message} Rollback was attempted."
    if attempted:
        return f"{message} Rollback was attempted and did not succeed."
    if previous_revision is None:
        return (
            f"{message} No previous revision exists, so rollback was not attempted."
        )
    return message


def _deploy_error_code(exc: ReleaseDeployError) -> str:
    if isinstance(exc, ReleaseInferenceError):
        return "INFERENCE_FAILED"
    if isinstance(exc, ReleaseReadinessError):
        return "READINESS_FAILED"
    return "DEPLOY_FAILED"


def _select_health_checker(
    settings: ReleaseKubeSettings,
    deployer: Deployer,
    injected: ServiceHealthChecker | None,
) -> ServiceHealthChecker | None:
    if not settings.verify_health:
        return None
    if injected is not None:
        return injected
    if isinstance(deployer, KubectlDeployer):
        return build_kubectl_health_checker(settings, runner=deployer._runner)
    return None


def _coerce_predict_payload(
    value: Mapping[str, Any] | None | object,
    settings: ReleaseKubeSettings,
) -> dict[str, Any] | None:
    if value is _USE_SETTINGS:
        return settings.predict_payload
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ReleaseConfigurationError("predict_payload must be a mapping or None.")
    payload = dict(value)
    records = payload.get("records")
    instances = payload.get("instances")
    if (records is None) == (instances is None):
        raise ReleaseConfigurationError(
            "predict_payload must set exactly one of records or instances."
        )
    return payload


def _deploy_failure(
    *,
    pipeline_run_id: str,
    request_id: str,
    phase: str,
    code: str,
    message: str,
    validated: ReleaseRequest,
    settings: ReleaseKubeSettings,
    name: str,
    namespace: str | None,
    artifact_path: str,
    revision: str | None = None,
    previous_revision: str | None = None,
    rollout_verified: bool | None = None,
    health_check_passed: bool | None = None,
    predict_check_passed: bool | None = None,
    rollback_attempted: bool = False,
    rolled_back: bool = False,
) -> ReleaseResult:
    return _failed(
        pipeline_run_id=pipeline_run_id,
        request_id=request_id,
        phase=phase,
        code=code,
        message=message,
        retryable=True,
        run_id=validated.run_id,
        model_uri=validated.model_uri,
        processed_dataset_id=validated.processed_dataset_id,
        deployment_target=validated.deployment_target,
        deployment_name=name,
        namespace=namespace,
        container_image=settings.container_image,
        artifact_path=artifact_path,
        revision=revision,
        previous_revision=previous_revision,
        rollout_verified=rollout_verified,
        health_check_passed=health_check_passed,
        predict_check_passed=predict_check_passed,
        rollback_attempted=rollback_attempted,
        rolled_back=rolled_back,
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
    container_image: str | None = None,
    artifact_path: str | None = None,
    revision: str | None = None,
    previous_revision: str | None = None,
    rollout_verified: bool | None = None,
    health_check_passed: bool | None = None,
    predict_check_passed: bool | None = None,
    rollback_attempted: bool = False,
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
        container_image=container_image,
        revision=revision,
        previous_revision=previous_revision,
        rollout_verified=rollout_verified,
        health_check_passed=health_check_passed,
        predict_check_passed=predict_check_passed,
        rollback_attempted=rollback_attempted or rolled_back,
        rolled_back=rolled_back,
        artifact_path=artifact_path,
        error=AgentError(code=code, message=message, retryable=retryable),
    )
