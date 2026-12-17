"""Probe a released model server without assuming the Service is public.

The generated Service is ClusterIP. The Release Agent therefore does not call
``http://127.0.0.1``. Readiness uses the Kubernetes API service proxy
(``kubectl get --raw .../proxy/ready``). The optional prediction check uses
``kubectl port-forward`` to that same Service, then HTTP against the local
forwarder process — that address is the forwarder, not the pod network.

A generic ``/predict`` body cannot be built for an arbitrary model signature.
Prediction stays off unless the caller supplies ``records`` or ``instances``.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Protocol

from release_agent.errors import (
    ReleaseInferenceError,
    ReleaseReadinessError,
)
from release_agent.k8s.config import ReleaseKubeSettings

SERVICE_PORT = 80


class ProbeTimeout(Exception):
    """The probe exceeded its deadline."""


class ProbeConnectionError(Exception):
    """kubectl or the port-forwarder could not be reached."""


@dataclass(frozen=True)
class ProbeResponse:
    status_code: int
    body: str


@dataclass(frozen=True)
class HealthReport:
    ready: bool
    predict_checked: bool
    predict_ok: bool | None
    detail: str


class ProbeTransport(Protocol):
    def request(
        self,
        method: str,
        path: str,
        *,
        body: bytes | None,
        timeout: float,
    ) -> ProbeResponse:
        """Perform one probe. Raise ProbeTimeout or ProbeConnectionError."""


class ServiceHealthChecker:
    """Retry ``/ready`` and, when configured, one ``/predict`` check."""

    def __init__(
        self,
        settings: ReleaseKubeSettings,
        transport_factory: Callable[[str, str], ProbeTransport],
        *,
        sleeper: Callable[[float], None] | None = None,
    ) -> None:
        self._settings = settings
        self._factory = transport_factory
        self._sleep = sleeper or time.sleep

    def check(
        self,
        *,
        service_name: str,
        namespace: str,
        predict_payload: dict[str, Any] | None,
    ) -> HealthReport:
        transport = self._factory(service_name, namespace)
        ready = self._request("GET", "/ready", None, transport, kind="readiness")
        if not _ready_body(ready.body):
            raise ReleaseReadinessError(
                "Readiness check returned a body that is not status=ready."
            )
        if predict_payload is None:
            return HealthReport(
                ready=True,
                predict_checked=False,
                predict_ok=None,
                detail="ready",
            )
        encoded = json.dumps(predict_payload).encode("utf-8")
        predicted = self._request(
            "POST",
            "/predict",
            encoded,
            transport,
            kind="inference",
        )
        if not _prediction_body(predicted.body):
            raise ReleaseInferenceError(
                "Inference check returned a response without a predictions list."
            )
        return HealthReport(
            ready=True,
            predict_checked=True,
            predict_ok=True,
            detail="ready+predict",
        )

    def _request(
        self,
        method: str,
        path: str,
        body: bytes | None,
        transport: ProbeTransport,
        *,
        kind: str,
    ) -> ProbeResponse:
        attempts = self._settings.health_retries
        interval = self._settings.health_retry_interval_seconds
        timeout = self._settings.health_timeout_seconds
        last_kind = "http"
        last_detail = f"{kind} check failed."
        for attempt in range(attempts):
            try:
                response = transport.request(
                    method,
                    path,
                    body=body,
                    timeout=timeout,
                )
            except ProbeTimeout as exc:
                last_kind = "timeout"
                last_detail = str(exc) or "timed out"
            except ProbeConnectionError as exc:
                last_kind = "connection"
                last_detail = str(exc) or "connection failed"
            else:
                if response.status_code == 200:
                    return response
                last_kind = "http"
                last_detail = f"HTTP {response.status_code}"
            if attempt + 1 < attempts and interval > 0:
                self._sleep(interval)
        _raise_probe(kind, last_kind, last_detail)
        raise AssertionError("unreachable")


def build_kubectl_health_checker(
    settings: ReleaseKubeSettings,
    *,
    runner: Any | None = None,
) -> ServiceHealthChecker:
    """Health checker that talks to the cluster only through kubectl."""

    def factory(service_name: str, namespace: str) -> KubectlServiceTransport:
        return KubectlServiceTransport(
            settings,
            service_name=service_name,
            namespace=namespace,
            runner=runner,
        )

    return ServiceHealthChecker(settings, factory)


class KubectlServiceTransport:
    """GET via the API proxy. POST via port-forward to the same Service."""

    def __init__(
        self,
        settings: ReleaseKubeSettings,
        *,
        service_name: str,
        namespace: str,
        runner: Any | None = None,
        session_factory: Callable[..., Any] | None = None,
        http_request: Callable[[str, str, bytes | None, float], ProbeResponse]
        | None = None,
    ) -> None:
        self.settings = settings
        self.service_name = service_name
        self.namespace = namespace
        self._runner = runner or subprocess.run
        self._session_factory = session_factory or KubectlPortForward
        self._http = http_request or urllib_request

    def request(
        self,
        method: str,
        path: str,
        *,
        body: bytes | None,
        timeout: float,
    ) -> ProbeResponse:
        if method == "GET":
            return self._get(path, timeout)
        if method == "POST":
            return self._post(path, body, timeout)
        raise ReleaseReadinessError(f"Unsupported probe method {method}.")

    def _get(self, path: str, timeout: float) -> ProbeResponse:
        api_path = service_proxy_path(self.namespace, self.service_name, path)
        args = kubectl_prefix(self.settings) + ["get", "--raw", api_path]
        try:
            completed = self._runner(
                args,
                input=None,
                text=True,
                capture_output=True,
                env=_kubectl_env(self.settings),
                check=False,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired as exc:
            raise ProbeTimeout(
                f"kubectl proxy probe timed out after {timeout}s."
            ) from exc
        except FileNotFoundError as exc:
            raise ProbeConnectionError(
                "kubectl is not available on PATH."
            ) from exc
        except Exception as exc:
            raise ProbeConnectionError("kubectl proxy probe failed.") from exc
        return _response_from_kubectl(completed)

    def _post(
        self,
        path: str,
        body: bytes | None,
        timeout: float,
    ) -> ProbeResponse:
        session = self._session_factory(
            self.settings,
            service_name=self.service_name,
            namespace=self.namespace,
            timeout=timeout,
        )
        with session as base:
            target = path if path.startswith("/") else f"/{path}"
            return self._http(f"{base}{target}", "POST", body, timeout)


def service_proxy_path(namespace: str, service_name: str, path: str) -> str:
    suffix = path if path.startswith("/") else f"/{path}"
    return (
        f"/api/v1/namespaces/{namespace}/services/"
        f"{service_name}:{SERVICE_PORT}/proxy{suffix}"
    )


def port_forward_args(
    settings: ReleaseKubeSettings,
    service_name: str,
    namespace: str,
    local_port: int,
) -> list[str]:
    return kubectl_prefix(settings) + [
        "-n",
        namespace,
        "port-forward",
        f"svc/{service_name}",
        f"{local_port}:{SERVICE_PORT}",
    ]


def kubectl_prefix(settings: ReleaseKubeSettings) -> list[str]:
    args = ["kubectl"]
    if settings.kubeconfig_path:
        args.extend(["--kubeconfig", settings.kubeconfig_path])
    if settings.context:
        args.extend(["--context", settings.context])
    return args


class KubectlPortForward:
    """Start ``kubectl port-forward`` and wait until it accepts connections.

    The yielded base URL is the local forwarder (``http://127.0.0.1:<port>``).
    It is not a substitute for the ClusterIP address.
    """

    def __init__(
        self,
        settings: ReleaseKubeSettings,
        *,
        service_name: str,
        namespace: str,
        timeout: float,
        popen: Callable[..., Any] | None = None,
        connector: Callable[[tuple[str, int], float], Any] | None = None,
        local_port: int | None = None,
        clock: Callable[[], float] | None = None,
        sleeper: Callable[[float], None] | None = None,
    ) -> None:
        self.settings = settings
        self.service_name = service_name
        self.namespace = namespace
        self.timeout = timeout
        self.local_port = local_port if local_port is not None else _free_local_port()
        self.args = port_forward_args(
            settings, service_name, namespace, self.local_port
        )
        self._popen = popen or subprocess.Popen
        self._connector = connector or _connect
        self._clock = clock or time.monotonic
        self._sleep = sleeper or time.sleep
        self._proc: Any | None = None

    def __enter__(self) -> str:
        self._proc = self._popen(
            self.args,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=_kubectl_env(self.settings),
        )
        try:
            self._wait_until_listening()
        except Exception:
            self._stop()
            raise
        return f"http://127.0.0.1:{self.local_port}"

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        self._stop()
        return False

    def _wait_until_listening(self) -> None:
        assert self._proc is not None
        deadline = self._clock() + self.timeout
        last: Exception | None = None
        while self._clock() < deadline:
            if self._proc.poll() is not None:
                raise ProbeConnectionError(
                    _stderr_text(self._proc)
                    or "port-forward exited before it was ready."
                )
            remaining = deadline - self._clock()
            try:
                self._connector(
                    ("127.0.0.1", self.local_port),
                    max(0.1, min(1.0, remaining)),
                )
                return
            except Exception as exc:
                last = exc
                self._sleep(0.05)
        raise ProbeTimeout(
            "port-forward did not accept connections before timeout."
        ) from last

    def _stop(self) -> None:
        proc = self._proc
        if proc is None:
            return
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except Exception:
                proc.kill()
        self._proc = None


def urllib_request(
    url: str,
    method: str,
    body: bytes | None,
    timeout: float,
) -> ProbeResponse:
    request = urllib.request.Request(url, data=body, method=method)
    if body is not None:
        request.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = response.read().decode("utf-8", errors="replace")
            return ProbeResponse(response.status, payload)
    except urllib.error.HTTPError as exc:
        payload = exc.read().decode("utf-8", errors="replace")
        return ProbeResponse(exc.code, payload)
    except urllib.error.URLError as exc:
        reason = str(exc.reason)
        if "timed out" in reason.lower():
            raise ProbeTimeout(reason) from exc
        raise ProbeConnectionError(reason) from exc


def _connect(address: tuple[str, int], timeout: float) -> None:
    with socket.create_connection(address, timeout=timeout):
        return None


def _free_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _kubectl_env(settings: ReleaseKubeSettings) -> dict[str, str]:
    return {**os.environ, **settings.client_env()}


def _response_from_kubectl(completed: Any) -> ProbeResponse:
    code = getattr(completed, "returncode", 1)
    stdout = getattr(completed, "stdout", "") or ""
    stderr = _clip(getattr(completed, "stderr", "") or "")
    if code == 0:
        return ProbeResponse(200, stdout)
    lowered = stderr.lower()
    if any(
        token in lowered
        for token in (
            "timed out",
            "timeout",
            "deadline exceeded",
            "i/o timeout",
        )
    ):
        raise ProbeTimeout(stderr or "kubectl proxy probe timed out.")
    if any(
        token in lowered
        for token in (
            "connection refused",
            "dial tcp",
            "unable to connect",
            "no such host",
        )
    ):
        raise ProbeConnectionError(stderr or "kubectl could not reach the API.")
    status = _http_status_from_kubectl(stderr)
    return ProbeResponse(status, stderr)


def _http_status_from_kubectl(stderr: str) -> int:
    lowered = stderr.lower()
    if "serviceunavailable" in lowered or "unavailable" in lowered:
        return 503
    if "notfound" in lowered or "not found" in lowered:
        return 404
    if "badrequest" in lowered or "bad request" in lowered:
        return 400
    return 502


def _raise_probe(kind: str, failure: str, detail: str) -> None:
    detail = _clip(detail)
    if kind == "inference":
        if failure == "timeout":
            raise ReleaseInferenceError(f"Inference check timed out. {detail}".strip())
        if failure == "connection":
            raise ReleaseInferenceError(
                f"Inference check could not connect. {detail}".strip()
            )
        raise ReleaseInferenceError(f"Inference check failed. {detail}".strip())
    if failure == "timeout":
        raise ReleaseReadinessError(f"Readiness check timed out. {detail}".strip())
    if failure == "connection":
        raise ReleaseReadinessError(
            f"Readiness check could not connect. {detail}".strip()
        )
    raise ReleaseReadinessError(f"Readiness check failed. {detail}".strip())


def _ready_body(body: str) -> bool:
    try:
        payload = json.loads(body)
    except json.JSONDecodeError:
        return False
    return isinstance(payload, dict) and payload.get("status") == "ready"


def _prediction_body(body: str) -> bool:
    try:
        payload = json.loads(body)
    except json.JSONDecodeError:
        return False
    return isinstance(payload, dict) and isinstance(payload.get("predictions"), list)


def _stderr_text(proc: Any) -> str:
    stderr = getattr(proc, "stderr", None)
    if stderr is None:
        return ""
    try:
        return _clip(stderr.read() or "")
    except Exception:
        return ""


def _clip(text: str, *, limit: int = 300) -> str:
    cleaned = " ".join(str(text).split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[:limit] + "…"
