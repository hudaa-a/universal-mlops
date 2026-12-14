"""Unit tests for Human Approval HTTP router (mocked domain services)."""

from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.dependencies import (
    APPROVAL_API_KEY_HEADER,
    APPROVAL_DECIDE_API_KEY_ENV,
    provide_postgres_settings,
)
from api.errors import map_domain_exception, register_exception_handlers
from api.main import API_V1_PREFIX, create_app
from api.routers.approvals import router as approvals_router
from api.schemas.common import ErrorBody
from contracts.gate import HumanApproval, QualityGateDecision
from db.config import PostgresSettings
from human_approval.errors import (
    HumanApprovalConflictError,
    HumanApprovalNotEligibleError,
    HumanApprovalNotFoundError,
    HumanApprovalValidationError,
)
from human_approval.models import ApprovalRequest
from quality_gate.errors import QualityGateNotFoundError


def _gate(**overrides) -> QualityGateDecision:
    values = {
        "pipeline_run_id": str(uuid4()),
        "qa_decision": "PASS",
        "release_eligible": True,
        "policy_id": "default-v1",
        "run_id": "a" * 32,
        "model_uri": f"runs:{'/' + 'a' * 32}/model",
        "processed_dataset_id": str(uuid4()),
        "reasons": [],
        "decided_at": datetime(2026, 3, 10, 12, 0, tzinfo=timezone.utc),
    }
    values.update(overrides)
    return QualityGateDecision(**values)


def _request(
    *,
    status: str = "PENDING",
    decision: HumanApproval | None = None,
    gate: QualityGateDecision | None = None,
) -> ApprovalRequest:
    gate = gate or _gate()
    now = datetime(2026, 3, 10, 12, 0, tzinfo=timezone.utc)
    return ApprovalRequest(
        id=uuid4(),
        pipeline_run_id=gate.pipeline_run_id,
        quality_gate_decision_id=uuid4(),
        status=status,  # type: ignore[arg-type]
        run_id=gate.run_id,
        model_uri=gate.model_uri,
        processed_dataset_id=gate.processed_dataset_id,
        created_at=now,
        updated_at=now,
        decision=decision,
    )


@pytest.fixture
def postgres_settings() -> PostgresSettings:
    return PostgresSettings(
        host="127.0.0.1",
        port=5432,
        user="u",
        password="secret-pg",
        dbname="mlops",
    )


@pytest.fixture
def app(postgres_settings: PostgresSettings) -> FastAPI:
    application = FastAPI(title="Approvals test app")
    register_exception_handlers(application)
    application.include_router(approvals_router, prefix=API_V1_PREFIX)
    application.dependency_overrides[provide_postgres_settings] = (
        lambda: postgres_settings
    )
    return application


@pytest.fixture
def client(app: FastAPI) -> TestClient:
    return TestClient(app)


def test_create_app_exposes_approvals_and_pipelines():
    """Approvals router is registered on the real app factory (with pipelines)."""
    application = create_app()
    client = TestClient(application)
    spec = client.get("/openapi.json").json()
    paths = spec["paths"]
    tags = {tag["name"] for tag in spec["tags"]}

    assert "approvals" in tags
    assert "pipelines" in tags
    assert f"{API_V1_PREFIX}/approvals" in paths
    assert f"{API_V1_PREFIX}/approvals/{{pipeline_run_id}}" in paths
    assert f"{API_V1_PREFIX}/approvals/{{pipeline_run_id}}/decide" in paths
    assert f"{API_V1_PREFIX}/pipelines/runs" in paths
    assert f"{API_V1_PREFIX}/pipelines/runs/{{pipeline_run_id}}" in paths

    decide = paths[f"{API_V1_PREFIX}/approvals/{{pipeline_run_id}}/decide"]["post"]
    # Authorization remains on decide (API key header dependency).
    param_names = {
        param.get("name")
        for param in decide.get("parameters", [])
        if isinstance(param, dict)
    }
    assert APPROVAL_API_KEY_HEADER in param_names


def test_list_approvals_default_pending(client: TestClient, monkeypatch):
    pending = _request()
    monkeypatch.setattr(
        "api.routers.approvals.list_approval_requests",
        lambda **kwargs: [pending],
    )
    response = client.get(f"{API_V1_PREFIX}/approvals")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "PENDING"
    assert body["limit"] == 50
    assert len(body["items"]) == 1
    assert body["items"][0]["pipeline_run_id"] == pending.pipeline_run_id
    assert body["items"][0]["status"] == "PENDING"


def test_get_approval_includes_release_ready(client: TestClient, monkeypatch):
    req = _request()
    monkeypatch.setattr(
        "api.routers.approvals.get_approval_request",
        lambda *a, **k: req,
    )
    monkeypatch.setattr(
        "api.routers.approvals.is_release_ready",
        lambda *a, **k: False,
    )
    response = client.get(
        f"{API_V1_PREFIX}/approvals/{req.pipeline_run_id}"
    )
    assert response.status_code == 200
    body = response.json()
    assert body["release_ready"] is False
    assert body["status"] == "PENDING"


def test_get_approval_not_found(client: TestClient, monkeypatch):
    monkeypatch.setattr(
        "api.routers.approvals.get_approval_request",
        lambda *a, **k: (_ for _ in ()).throw(
            HumanApprovalNotFoundError("missing")
        ),
    )
    response = client.get(f"{API_V1_PREFIX}/approvals/{uuid4()}")
    assert response.status_code == 404
    assert response.json()["error"] == "not_found"


def test_create_approval_from_persisted_gate(client: TestClient, monkeypatch):
    gate = _gate()
    created = _request(gate=gate)
    monkeypatch.setattr(
        "api.routers.approvals.get_quality_gate_decision",
        lambda *a, **k: gate,
    )
    monkeypatch.setattr(
        "api.routers.approvals.create_approval_request",
        lambda *a, **k: created,
    )
    response = client.post(
        f"{API_V1_PREFIX}/approvals",
        json={"pipeline_run_id": gate.pipeline_run_id},
    )
    assert response.status_code == 201
    body = response.json()
    assert body["pipeline_run_id"] == gate.pipeline_run_id
    assert body["status"] == "PENDING"
    assert body["release_ready"] is False


def test_create_approval_missing_gate(client: TestClient, monkeypatch):
    monkeypatch.setattr(
        "api.routers.approvals.get_quality_gate_decision",
        lambda *a, **k: (_ for _ in ()).throw(
            QualityGateNotFoundError("no gate")
        ),
    )
    response = client.post(
        f"{API_V1_PREFIX}/approvals",
        json={"pipeline_run_id": str(uuid4())},
    )
    assert response.status_code == 404
    assert response.json()["error"] == "not_found"


def test_create_approval_ineligible(client: TestClient, monkeypatch):
    gate = _gate(release_eligible=False, qa_decision="FAIL", reasons=["QA"])
    monkeypatch.setattr(
        "api.routers.approvals.get_quality_gate_decision",
        lambda *a, **k: gate,
    )
    monkeypatch.setattr(
        "api.routers.approvals.create_approval_request",
        lambda *a, **k: (_ for _ in ()).throw(
            HumanApprovalNotEligibleError("not eligible")
        ),
    )
    response = client.post(
        f"{API_V1_PREFIX}/approvals",
        json={"pipeline_run_id": gate.pipeline_run_id},
    )
    assert response.status_code == 409
    assert response.json()["error"] == "not_eligible"


def test_decide_requires_api_key_configured(client: TestClient, monkeypatch):
    monkeypatch.delenv(APPROVAL_DECIDE_API_KEY_ENV, raising=False)
    response = client.post(
        f"{API_V1_PREFIX}/approvals/{uuid4()}/decide",
        json={"approved": True, "approver": "alice"},
    )
    assert response.status_code == 503
    detail = response.json()["detail"]
    assert detail["error"] == "configuration_error"


def test_decide_rejects_wrong_api_key(client: TestClient, monkeypatch):
    monkeypatch.setenv(APPROVAL_DECIDE_API_KEY_ENV, "expected-secret")
    response = client.post(
        f"{API_V1_PREFIX}/approvals/{uuid4()}/decide",
        json={"approved": True, "approver": "alice"},
        headers={APPROVAL_API_KEY_HEADER: "wrong"},
    )
    assert response.status_code == 401
    assert response.json()["detail"]["error"] == "unauthorized"


def test_decide_approves_with_valid_key(client: TestClient, monkeypatch):
    monkeypatch.setenv(APPROVAL_DECIDE_API_KEY_ENV, "expected-secret")
    gate = _gate()
    decision = HumanApproval(
        pipeline_run_id=gate.pipeline_run_id,
        approved=True,
        approver="alice@example.com",
        comment="ok",
        approved_at=datetime(2026, 3, 10, 13, 0, tzinfo=timezone.utc),
    )
    updated = _request(status="APPROVED", decision=decision, gate=gate)

    calls: list[dict] = []

    def _submit(pipeline_run_id, *, approved, approver, comment, **kwargs):
        calls.append(
            {
                "pipeline_run_id": pipeline_run_id,
                "approved": approved,
                "approver": approver,
                "comment": comment,
            }
        )
        return decision

    monkeypatch.setattr(
        "api.routers.approvals.submit_approval_decision", _submit
    )
    monkeypatch.setattr(
        "api.routers.approvals.get_approval_request",
        lambda *a, **k: updated,
    )
    monkeypatch.setattr(
        "api.routers.approvals.is_release_ready",
        lambda *a, **k: True,
    )

    response = client.post(
        f"{API_V1_PREFIX}/approvals/{gate.pipeline_run_id}/decide",
        json={
            "approved": True,
            "approver": "alice@example.com",
            "comment": "ok",
        },
        headers={APPROVAL_API_KEY_HEADER: "expected-secret"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "APPROVED"
    assert body["release_ready"] is True
    assert body["decision"]["approver"] == "alice@example.com"
    assert calls == [
        {
            "pipeline_run_id": gate.pipeline_run_id,
            "approved": True,
            "approver": "alice@example.com",
            "comment": "ok",
        }
    ]


def test_decide_conflict_already_decided(client: TestClient, monkeypatch):
    monkeypatch.setenv(APPROVAL_DECIDE_API_KEY_ENV, "expected-secret")
    monkeypatch.setattr(
        "api.routers.approvals.submit_approval_decision",
        lambda *a, **k: (_ for _ in ()).throw(
            HumanApprovalConflictError("already decided")
        ),
    )
    response = client.post(
        f"{API_V1_PREFIX}/approvals/{uuid4()}/decide",
        json={"approved": False, "approver": "bob"},
        headers={APPROVAL_API_KEY_HEADER: "expected-secret"},
    )
    assert response.status_code == 409
    assert response.json()["error"] == "conflict"


@pytest.mark.parametrize(
    ("exc", "status", "code"),
    [
        (HumanApprovalNotFoundError("x"), 404, "not_found"),
        (QualityGateNotFoundError("x"), 404, "not_found"),
        (HumanApprovalConflictError("x"), 409, "conflict"),
        (HumanApprovalNotEligibleError("x"), 409, "not_eligible"),
        (HumanApprovalValidationError("x"), 422, "validation_error"),
    ],
)
def test_map_domain_exception_approvals(
    exc: BaseException, status: int, code: str
):
    mapped = map_domain_exception(exc)
    assert mapped is not None
    got_status, body = mapped
    assert got_status == status
    assert isinstance(body, ErrorBody)
    assert body.error == code
