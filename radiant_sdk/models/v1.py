"""RADiant v1 single-image HTTP ``/inference`` chest X-ray classifier contract.

Miners subclass ``ChestXRayClassifier`` and implement four methods:

    load_model(weights_dir, device) -> None
    load_model_checkpoint(path) -> None
    predict(image) -> Any
    map_to_labels(raw) -> dict[str, float]

The SDK base class and validator parent harness own the single-concurrency
HTTP/1.1 ``/health`` and ``/inference`` API server (with persistent HTTP/1.1
Keep-Alive connections). Miner sandboxes mount **no** ``/inputs`` volume and
run with ``block_network=True``; the validator's lightweight CPU Coordinator
Sandbox streams one metadata-free base64-encoded 16-bit grayscale PNG at a time
to ``POST /inference`` across three independently shuffled passes to verify
zero stateful drift.

Because clinical production deployments also send one chest X-ray at a time,
any revealed Crown model can be served directly via ``radiant-sdk serve``.
"""

from __future__ import annotations

import hmac
import json
import math
from abc import ABC, abstractmethod
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ..png_codec import decode_png_b64_uint16

BASE_CLASS = "radiant_sdk.models.v1:ChestXRayClassifier"
DEFAULT_INFERENCE_PORT = 8000
MAX_INFERENCE_BODY_BYTES = 96 * 1024 * 1024  # 96 MiB cap for base64 JSON envelope

# Methods every solution's subclass must override; checked by AST in gate g3.
REQUIRED_METHODS = (
    "load_model",
    "load_model_checkpoint",
    "predict",
    "map_to_labels",
)

# SDK-owned serving/lifecycle methods that solution subclasses may NEVER override
# or monkey-patch (enforced statically in gate g3 and at runtime in __init_subclass__
# and import_solution).
RESERVED_METHODS = frozenset({
    "handle_inference_request",
    "create_http_server",
    "serve",
    "__init_subclass__",
})


def validate_predictions(
    out: Any,
    expected_labels: tuple[str, ...],
    decimals: int = 3,
) -> dict[str, float]:
    """Validate and round a ``map_to_labels`` mapping to ``expected_labels`` in ``[0, 1]``."""
    if not isinstance(out, dict):
        raise ValueError(f"map_to_labels returned {type(out).__name__}, expected dict")
    if set(out) != set(expected_labels):
        missing = sorted(set(expected_labels) - set(out))
        extra = sorted(set(out) - set(expected_labels))
        raise ValueError(f"label mismatch: missing={missing} extra={extra}")
    clean: dict[str, float] = {}
    for k in expected_labels:
        v = out[k]
        if isinstance(v, bool) or not isinstance(v, (int, float, np.floating, np.integer)):
            raise ValueError(f"{k}: expected float, got {type(v).__name__}")
        try:
            fv = float(v)
        except OverflowError:
            raise ValueError(f"{k}: numeric value overflows float") from None
        if not math.isfinite(fv) or not 0.0 <= fv <= 1.0:
            raise ValueError(f"{k}: probability {fv!r} outside [0, 1]")
        clean[k] = round(fv, decimals)
    return clean


class ChestXRayClassifier(ABC):
    """Abstract base class for single-image HTTP ``/inference`` chest X-ray classifiers.

    Input image passed to ``predict``:
        Raw 2-D ``numpy.uint16`` grayscale array ``(H, W)``, ``MONOCHROME2``
        (higher values = brighter/denser), upright PA/AP orientation, with zero
        validator-imposed resizing or windowing.

    Output of ``map_to_labels``:
        ``{label: probability}`` with finite floats in ``[0.0, 1.0]`` for
        exactly ``self.labels``.
    """

    labels: tuple[str, ...] = ()

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        verify_reserved_methods(cls)

    @abstractmethod
    def load_model(self, weights_dir: Path, device: str) -> None:
        """Load weights from ``weights_dir`` onto ``device`` (``'cuda'`` or ``'cpu'``)."""

    @abstractmethod
    def load_model_checkpoint(self, path: Path) -> None:
        """Load a single ``.safetensors`` checkpoint file."""

    @abstractmethod
    def predict(self, image: np.ndarray) -> Any:
        """Run deterministic, stateless inference on a single raw 2-D ``uint16`` image.

        Must depend ONLY on ``image`` (call ``model.eval()``, disable dropout,
        and never accumulate cross-request state or running normalization stats).
        """

    @abstractmethod
    def map_to_labels(self, raw: Any) -> dict[str, float]:
        """Map the raw output of ``predict`` to ``{label: probability in [0, 1]}``."""

    def handle_inference_request(self, payload: dict[str, Any], *, decimals: int = 3) -> dict[str, Any]:
        """Decode one ``POST /inference`` JSON payload, run ``predict`` + ``map_to_labels``, and return response JSON."""
        if not isinstance(payload, dict):
            raise ValueError("request body must be a JSON object")
        image_b64 = payload.get("image_base64")
        if not isinstance(image_b64, str) or not image_b64.strip():
            raise ValueError("request body must contain a non-empty 'image_base64' string")
        pixels = decode_png_b64_uint16(image_b64)
        raw = self.predict(pixels)
        preds = validate_predictions(self.map_to_labels(raw), tuple(self.labels), decimals=decimals)
        return {"predictions": preds, "labels": list(self.labels)}

    def create_http_server(
        self,
        *,
        host: str = "0.0.0.0",
        port: int = DEFAULT_INFERENCE_PORT,
        decimals: int = 3,
        auth_token: str = "",
    ) -> HTTPServer:
        """Create the built-in single-concurrency HTTP/1.1 server exposing ``GET /health`` and ``POST /inference``."""
        verify_reserved_methods(type(self))
        for _name in ("handle_inference_request", "create_http_server", "serve"):
            if _name in self.__dict__:
                raise TypeError(f"{type(self).__name__} instance must not shadow reserved SDK method {_name!r}")
        expected_labels = tuple(self.labels)
        return create_inference_http_server(
            infer_fn=lambda payload: _BASE_HANDLE_INFERENCE_REQUEST(self, payload, decimals=decimals),
            labels=expected_labels,
            host=host,
            port=port,
            auth_token=auth_token,
        )

    def serve(
        self,
        *,
        host: str = "0.0.0.0",
        port: int = DEFAULT_INFERENCE_PORT,
        decimals: int = 3,
        auth_token: str = "",
    ) -> None:
        """Run the blocking ``/inference`` HTTP server (for production deployment via ``radiant-sdk serve``)."""
        server = _BASE_CREATE_HTTP_SERVER(self, host=host, port=port, decimals=decimals, auth_token=auth_token)
        try:
            server.serve_forever()
        finally:
            server.server_close()


_BASE_HANDLE_INFERENCE_REQUEST = ChestXRayClassifier.handle_inference_request
_BASE_CREATE_HTTP_SERVER = ChestXRayClassifier.create_http_server
_BASE_SERVE = ChestXRayClassifier.serve
_BASE_INIT_SUBCLASS_FUNC = ChestXRayClassifier.__init_subclass__.__func__
_IMMUTABLE_RESERVED_ATTRS: tuple[tuple[str, Any], ...] = (
    ("handle_inference_request", _BASE_HANDLE_INFERENCE_REQUEST),
    ("create_http_server", _BASE_CREATE_HTTP_SERVER),
    ("serve", _BASE_SERVE),
)


def verify_reserved_methods(cls: type) -> None:
    """Reject any subclass (or monkey-patched base class) that overrides SDK-owned serving methods."""
    for name, orig in _IMMUTABLE_RESERVED_ATTRS:
        if getattr(ChestXRayClassifier, name, None) is not orig:
            raise TypeError(f"ChestXRayClassifier.{name} was monkey-patched and cannot be trusted")
        if name in cls.__dict__ or getattr(cls, name, None) is not orig:
            raise TypeError(
                f"{cls.__name__} must not override reserved SDK method {name!r}; "
                f"only implement {', '.join(REQUIRED_METHODS)}"
            )
    base_init_sub = getattr(ChestXRayClassifier.__init_subclass__, "__func__", None)
    if base_init_sub is not _BASE_INIT_SUBCLASS_FUNC:
        raise TypeError("ChestXRayClassifier.__init_subclass__ was monkey-patched and cannot be trusted")
    cls_init_sub = getattr(getattr(cls, "__init_subclass__", None), "__func__", None)
    if "__init_subclass__" in cls.__dict__ or cls_init_sub is not _BASE_INIT_SUBCLASS_FUNC:
        raise TypeError(
            f"{cls.__name__} must not override reserved SDK method '__init_subclass__'"
        )


MAX_TRAILER_BYTES = 16 * 1024
DEFAULT_SOCKET_TIMEOUT_S = 30.0


class _InferenceHTTPServer(HTTPServer):
    """Single-concurrency HTTP/1.1 server with bounded per-connection timeouts and watchdog abort."""

    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_cls: type[BaseHTTPRequestHandler],
        *,
        socket_timeout_s: float = DEFAULT_SOCKET_TIMEOUT_S,
    ) -> None:
        import threading

        self.socket_timeout_s = max(1.0, float(socket_timeout_s))
        self._active_lock = threading.Lock()
        self._active_conn: Any = None
        super().__init__(server_address, handler_cls)

    def process_request(self, request: Any, client_address: Any) -> None:
        try:
            request.settimeout(self.socket_timeout_s)
        except OSError:
            pass
        with self._active_lock:
            self._active_conn = request
        try:
            super().process_request(request, client_address)
        finally:
            with self._active_lock:
                if self._active_conn is request:
                    self._active_conn = None

    def abort_active_connection(self) -> None:
        """Interrupt any idle Keep-Alive or stalled upload socket so shutdown completes immediately."""
        import socket

        with self._active_lock:
            conn = self._active_conn
        if conn is not None:
            try:
                conn.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                conn.close()
            except OSError:
                pass


def create_inference_http_server(
    *,
    infer_fn: Callable[[dict[str, Any]], dict[str, Any]],
    labels: tuple[str, ...],
    host: str = "0.0.0.0",
    port: int = DEFAULT_INFERENCE_PORT,
    auth_token: str = "",
    shutdown_fn: Callable[[], None] | None = None,
    fatal_error_fn: Callable[[BaseException], None] | None = None,
    request_id_fn: Callable[[str], None] | None = None,
    socket_timeout_s: float = DEFAULT_SOCKET_TIMEOUT_S,
) -> HTTPServer:
    """Build a hardened, single-request-at-a-time HTTP/1.1 Keep-Alive server for ``/health`` and ``/inference``.

    Shared by both ``ChestXRayClassifier.serve()`` (production) and the
    trusted validator parent harness (isolated sandbox evaluation).
    """

    class _Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = max(1.0, float(socket_timeout_s))

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, status: int, body: dict[str, Any], *, keep_alive: bool = True) -> None:
            raw = json.dumps(body, sort_keys=True).encode("utf-8")
            client_conn = (self.headers.get("Connection") or "").lower()
            use_keep_alive = keep_alive and self.request_version == "HTTP/1.1" and "close" not in client_conn
            self.close_connection = not use_keep_alive
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "keep-alive" if use_keep_alive else "close")
            self.end_headers()
            self.wfile.write(raw)
            self.wfile.flush()

        def _read_request_body(self) -> tuple[bytes | None, int, str]:
            """Read a bounded HTTP/1.1 body supporting both Content-Length and chunked transfer."""
            te = (self.headers.get("Transfer-Encoding") or "").lower()
            if "chunked" in te:
                buf = bytearray()
                while True:
                    size_line = self.rfile.readline(64)
                    if not size_line:
                        return None, 400, "truncated_chunked_body"
                    size_tok = size_line.split(b";", 1)[0].strip()
                    try:
                        chunk_size = int(size_tok, 16)
                    except ValueError:
                        return None, 400, "invalid_chunk_size"
                    if chunk_size < 0 or len(buf) + chunk_size > MAX_INFERENCE_BODY_BYTES:
                        return None, 413, "payload_too_large"
                    if chunk_size == 0:
                        trailer_bytes = 0
                        while True:
                            trailer = self.rfile.readline(1024)
                            trailer_bytes += len(trailer)
                            if trailer_bytes > MAX_TRAILER_BYTES:
                                return None, 413, "chunked_trailers_too_large"
                            if not trailer or trailer in (b"\r\n", b"\n"):
                                break
                        return bytes(buf), 200, ""
                    chunk = self.rfile.read(chunk_size)
                    if len(chunk) != chunk_size:
                        return None, 400, "truncated_chunked_body"
                    buf.extend(chunk)
                    crlf = self.rfile.read(2)
                    if crlf != b"\r\n":
                        return None, 400, "invalid_chunk_terminator"

            raw_len = self.headers.get("Content-Length")
            if raw_len is None or not raw_len.isdigit():
                return None, 411, "missing_or_invalid_content_length"
            length = int(raw_len)
            if length <= 0 or length > MAX_INFERENCE_BODY_BYTES:
                return None, 413, "payload_too_large"
            body = self.rfile.read(length)
            if len(body) != length:
                return None, 400, "truncated_request_body"
            return body, 200, ""

        def _check_auth(self) -> bool:
            if not auth_token:
                return True
            hdr = self.headers.get("Authorization", "")
            prefix = "Bearer "
            if not hdr.startswith(prefix):
                return False
            return hmac.compare_digest(hdr[len(prefix) :], auth_token)

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path == "/health":
                self._send_json(200, {"status": "ok", "ready": True, "labels": list(labels)})
                return
            self._send_json(404, {"error": "not_found"}, keep_alive=False)

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path not in ("/inference", "/shutdown"):
                self._send_json(404, {"error": "not_found"}, keep_alive=False)
                return
            if not self._check_auth():
                self._send_json(401, {"error": "unauthorized"}, keep_alive=False)
                return
            if path == "/shutdown":
                if shutdown_fn is None:
                    self._send_json(404, {"error": "not_found"}, keep_alive=False)
                    return
                try:
                    raw_len = self.headers.get("Content-Length")
                    if raw_len and raw_len.isdigit() and 0 < int(raw_len) <= 4096:
                        self.rfile.read(int(raw_len))
                    self._send_json(200, {"status": "shutting_down"}, keep_alive=False)
                finally:
                    shutdown_fn()
                return

            body, body_status, body_err = self._read_request_body()
            if body is None:
                self._send_json(body_status, {"error": body_err}, keep_alive=False)
                return
            try:
                payload = json.loads(body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                self._send_json(400, {"error": f"invalid_json: {exc}"}, keep_alive=False)
                return
            if not isinstance(payload, dict):
                self._send_json(400, {"error": "request body must be a JSON object"}, keep_alive=False)
                return
            if request_id_fn is not None:
                req_id = (self.headers.get("X-Radiant-Request-Id") or "").strip()[:64]
                request_id_fn(req_id)
            try:
                result = infer_fn(payload)
            except ValueError as exc:
                self._send_json(422, {"error": str(exc)}, keep_alive=True)
                return
            except Exception as exc:
                if fatal_error_fn is not None:
                    # Record the fatal worker error BEFORE writing HTTP 500 so callers never observe
                    # a 500 response while fatal_box is still empty (and failed writes still record it).
                    fatal_error_fn(exc)
                    self._send_json(500, {"error": f"inference_failed: {type(exc).__name__}"}, keep_alive=False)
                    return
                self._send_json(500, {"error": f"inference_failed: {type(exc).__name__}: {exc}"}, keep_alive=False)
                return
            self._send_json(200, result, keep_alive=True)

    return _InferenceHTTPServer((host, port), _Handler, socket_timeout_s=socket_timeout_s)
