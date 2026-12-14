"""Unit tests for frontend.services.approvals (mocked ApiClient)."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

FRONTEND_ROOT = Path(__file__).resolve().parents[2] / "frontend"
if str(FRONTEND_ROOT) not in sys.path:
    sys.path.insert(0, str(FRONTEND_ROOT))

from config import FrontendSettings  # noqa: E402
from services.api_client import ApiError  # noqa: E402
from services.approvals import (  # noqa: E402
    approval_from_payload,
    create_approval,
    decide_approval,
    get_approval,
    list_approvals,
)


def _settings(**overrides) -> FrontendSettings:
    values = {
        "api_base_url": "http://127.0.0.1:8000",
        "preview_mode": False,
        "api_timeout_seconds": 5.0,
        "api_connect_timeout_seconds": 2.0,
        "api_upload_timeout_seconds": 30.0,
        "approval_api_key": "test-key",
    }
    values.update(overrides)
    return FrontendSettings(**values)


def _approval_payload(**overrides):
    values = {
        "id": "11111111-1111-1111-1111-111111111111",
        "pipeline_run_id": "22222222-2222-2222-2222-222222222222",
        "quality_gate_decision_id": "33333333-3333-3333-3333-333333333333",
        "status": "PENDING",
        "run_id": "a" * 32,
        "model_uri": f"runs:{'/' + 'a' * 32}/model",
        "processed_dataset_id": "44444444-4444-4444-4444-444444444444",
        "created_at": "2026-03-10T12:00:00+00:00",
        "updated_at": "2026-03-10T12:00:00+00:00",
        "decision": None,
        "release_ready": False,
    }
    values.update(overrides)
    return values


def test_approval_from_payload_parses_decision():
    payload = _approval_payload(
        status="APPROVED",
        decision={
            "pipeline_run_id": "22222222-2222-2222-2222-222222222222",
            "approved": True,
            "approver": "alice",
            "comment": "ok",
            "approved_at": "2026-03-10T13:00:00+00:00",
        },
        release_ready=True,
    )
    view = approval_from_payload(payload)
    assert view.status == "APPROVED"
    assert view.release_ready is True
    assert view.decision is not None
    assert view.decision.approver == "alice"


def test_list_approvals_defaults_to_pending():
    client = MagicMock()
    client.get.return_value = {
        "items": [_approval_payload()],
        "limit": 50,
        "offset": 0,
        "status": "PENDING",
    }
    result = list_approvals(client)
    assert len(result.items) == 1
    assert result.items[0].status == "PENDING"
    client.get.assert_called_once_with(
        "/api/v1/approvals",
        params={"limit": 50, "offset": 0, "status": "PENDING"},
    )


def test_get_and_create_approval():
    client = MagicMock()
    client.get.return_value = _approval_payload()
    client.post.return_value = _approval_payload()
    got = get_approval(client, "pipe-1")
    assert got.pipeline_run_id.endswith("2222")
    created = create_approval(client, "pipe-1")
    assert created.status == "PENDING"
    client.post.assert_called_once_with(
        "/api/v1/approvals",
        json={"pipeline_run_id": "pipe-1"},
    )


def test_decide_approval_sends_api_key_header():
    client = MagicMock()
    client.post.return_value = _approval_payload(
        status="REJECTED",
        decision={
            "pipeline_run_id": "22222222-2222-2222-2222-222222222222",
            "approved": False,
            "approver": "bob",
            "comment": None,
            "approved_at": "2026-03-10T13:00:00+00:00",
        },
    )
    result = decide_approval(
        client,
        "pipe-1",
        approved=False,
        approver="bob",
        settings=_settings(),
    )
    assert result.status == "REJECTED"
    client.post.assert_called_once_with(
        "/api/v1/approvals/pipe-1/decide",
        json={"approved": False, "approver": "bob", "comment": None},
        headers={"X-Approval-Api-Key": "test-key"},
    )


def test_decide_approval_requires_key():
    client = MagicMock()
    with pytest.raises(ApiError, match="FRONTEND_APPROVAL_API_KEY"):
        decide_approval(
            client,
            "pipe-1",
            approved=True,
            approver="alice",
            settings=_settings(approval_api_key=None),
        )
    client.post.assert_not_called()
