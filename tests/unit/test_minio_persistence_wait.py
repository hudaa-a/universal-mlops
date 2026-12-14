"""Unit tests for MinIO restart wait helpers (no Docker)."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from minio.error import S3Error
from urllib3.exceptions import MaxRetryError, ProtocolError

from storage.client import StorageError
from storage.config import MinioSettings
from tests.integration.test_minio_persistence import (
    MinioRestartWaitTimeoutError,
    ObjectMissingAfterRestartError,
    is_transient_minio_connectivity_error,
    wait_for_object_after_minio_restart,
)


def _settings() -> MinioSettings:
    return MinioSettings(
        endpoint="127.0.0.1:9000",
        access_key="testkey",
        secret_key="testsecret",
        secure=False,
        bucket="mlops-tests",
    )


def _s3_error(code: str) -> S3Error:
    return S3Error(
        MagicMock(name="response"),
        code,
        "simulated failure",
        "resource",
        "request-id",
        "host-id",
        "bucket",
    )


def test_transient_detects_urllib3_and_connection_errors():
    assert is_transient_minio_connectivity_error(
        MaxRetryError(MagicMock(), "url", ProtocolError("closed"))
    )
    assert is_transient_minio_connectivity_error(ProtocolError("closed"))
    assert is_transient_minio_connectivity_error(ConnectionRefusedError())
    assert is_transient_minio_connectivity_error(TimeoutError())


def test_transient_rejects_permanent_s3_and_storage_errors():
    denied = StorageError("denied")
    denied.__cause__ = _s3_error("AccessDenied")
    assert is_transient_minio_connectivity_error(denied) is False
    assert is_transient_minio_connectivity_error(_s3_error("AccessDenied")) is False
    assert is_transient_minio_connectivity_error(StorageError("local path")) is False


def test_transient_rejects_connectivity_wrapped_under_permanent_s3():
    """Auth failures win even if a transport error appears in the chain."""
    outer = StorageError("denied")
    s3 = _s3_error("AccessDenied")
    s3.__cause__ = ProtocolError("noise")
    outer.__cause__ = s3
    assert is_transient_minio_connectivity_error(outer) is False


def test_wait_recovers_after_temporary_connection_failures():
    settings = _settings()
    client = MagicMock(name="minio")
    sleeps: list[float] = []
    clock = {"t": 0.0}

    def monotonic() -> float:
        return clock["t"]

    def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock["t"] += seconds

    probes = iter(
        [
            MaxRetryError(MagicMock(), "", ProtocolError("down")),
            ConnectionRefusedError(),
            True,
        ]
    )

    def object_exists_fn(*_a, **_k):
        item = next(probes)
        if isinstance(item, BaseException):
            raise item
        return item

    result = wait_for_object_after_minio_restart(
        settings=settings,
        object_name="pytest/probe.csv",
        bucket="mlops-tests",
        deadline_seconds=60,
        sleep=sleep,
        monotonic=monotonic,
        get_client_fn=lambda _s: client,
        object_exists_fn=object_exists_fn,
    )
    assert result is client
    assert sleeps == [1, 1]


def test_wait_times_out_when_minio_never_recovers():
    settings = _settings()
    clock = {"t": 0.0}

    def monotonic() -> float:
        return clock["t"]

    def sleep(seconds: float) -> None:
        clock["t"] += seconds

    with pytest.raises(MinioRestartWaitTimeoutError, match="60"):
        wait_for_object_after_minio_restart(
            settings=settings,
            object_name="pytest/probe.csv",
            bucket="mlops-tests",
            deadline_seconds=60,
            sleep=sleep,
            monotonic=monotonic,
            get_client_fn=lambda _s: MagicMock(),
            object_exists_fn=lambda *_a, **_k: (_ for _ in ()).throw(
                ProtocolError("still down")
            ),
        )


def test_wait_fails_clearly_when_object_missing_after_response():
    settings = _settings()

    with pytest.raises(ObjectMissingAfterRestartError, match="absent"):
        wait_for_object_after_minio_restart(
            settings=settings,
            object_name="pytest/probe.csv",
            bucket="mlops-tests",
            deadline_seconds=60,
            sleep=lambda _s: None,
            monotonic=lambda: 0.0,
            get_client_fn=lambda _s: MagicMock(),
            object_exists_fn=lambda *_a, **_k: False,
        )


def test_wait_does_not_retry_permanent_access_denied():
    settings = _settings()
    denied = StorageError("stat failed")
    denied.__cause__ = _s3_error("AccessDenied")

    with pytest.raises(StorageError, match="stat failed"):
        wait_for_object_after_minio_restart(
            settings=settings,
            object_name="pytest/probe.csv",
            bucket="mlops-tests",
            deadline_seconds=60,
            sleep=lambda _s: None,
            monotonic=lambda: 0.0,
            get_client_fn=lambda _s: MagicMock(),
            object_exists_fn=lambda *_a, **_k: (_ for _ in ()).throw(denied),
        )
