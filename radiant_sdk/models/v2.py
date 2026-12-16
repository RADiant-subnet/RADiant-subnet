"""Model contract v2: single-image HTTP inference API base class.

``ChestXRayClassifierInference`` replaces the v1 batched-volume contract
(``radiant_sdk.models.v1:ChestXRayClassifier``) for new campaigns such as
``testnet-cxr-002``.

Why v2 exists:
  1. **Zero ``/inputs`` disk lookahead:** During round evaluation, the miner
     sandbox mounts **no** ``/inputs`` volume at all. A separate lightweight
     CPU coordinator sandbox owns read-only access to the round's stripped
     16-bit PNG volume and calls the miner sandbox's ``POST /inference``
     route one base64-encoded PNG image at a time.
  2. **No batched inference:** Real clinical pre-screening serves one patient
     study at a time. Dropping ``run_batched_evaluation`` and ``batch_size``
     eliminates batch-coupled hacks and mirrors production deployment 1:1.
  3. **Production-ready API out of the box:** The base class and harness expose
     the exact ``GET /health`` and ``POST /inference`` HTTP contract, so any
     winning crown-holder model can be deployed immediately via
     ``radiant-sdk serve`` without writing wrapper glue.

During validator evaluation, the trusted parent harness owns the HTTP server
and spawns the miner's subclass inside an unprivileged worker subprocess
(keeping ``socket``/``http`` banned in miner ``model.py`` via gate ``g3``).
"""

from __future__ import annotations

import hmac
import json
import math
from abc import ABC, abstractmethod
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Callable, ClassVar, Mapping

import numpy as np

from ..png_codec import MAX_PNG_BYTES, decode_png_b64_uint16

V1_BASE_CLASS = "radiant_sdk.models.v1:ChestXRayClassifier"
INFERENCE_BASE_CLASS = "radiant_sdk.models.v2:ChestXRayClassifierInference"
DEFAULT_INFERENCE_PORT = 8000

REQUIRED_METHODS = (
    "load_model",
    "load_model_checkpoint",
    "predict",
    "map_to_labels",
)

# Max HTTP JSON body size for POST /inference (~86 MB covers base64 of 64 MB PNG + JSON framing).
MAX_INFERENCE_BODY_BYTES = ((MAX_PNG_BYTES + 2) // 3) * 4 + 65_536


def _validate_predictions(
    mapped: Any,
    labels: tuple[str, ...],
    decimals: int,
) -> dict[str, float]:
    if not isinstance(mapped, dict):
        raise ValueError(f"map_to_labels returned {type(mapped).__name__}, not dict")
    if set(mapped) != set(labels):
        missing = sorted(set(labels) - set(mapped))
        extra = sorted(set(mapped) - set(labels))
        raise ValueError(f"labels differ: missing {missing}, unexpected {extra}")
    out: dict[str, float] = {}
    for k in labels:
        v = mapped[k]
        if isinstance(v, bool) or not isinstance(v, (int, float, np.floating, np.integer)):
            raise ValueError(f"{k}: {type(v).__name__} is not a number")
        f = float(v)
        if not math.isfinite(f) or not 0.0 <= f <= 1.0:
            raise ValueError(f"{k}: {f} is not a probability in [0, 1]")
        out[k] = round(f, decimals)
    return out


class ChestXRayClassifierInference(ABC):
    """Single-image API-based chest X-ray classifier contract (v2)."""

    labels: ClassVar[tuple[str, ...]] = ()

    @abstractmethod
    def load_model(self, weights_dir: Path, device: str) -> None:
        """Build the model and load ``.safetensors`` weights from ``weights_dir`` onto ``device``.

        The validator harness never pre-imports ``torch`` before loading your solution
        (on either GPU or CPU sandboxes). Miners import only what their runtime needs
        (e.g., ``torch``, ``onnxruntime``, ``openvino``, ``tensorrt``, ``jax``, or ``numpy``).
        """

    @abstractmethod
    def load_model_checkpoint(self, path: Path) -> None:
        """Load one checkpoint file into the already-built model."""

    @abstractmethod
    def predict(self, image: np.ndarray) -> Any:
        """Run single-image inference on one 2-D ``uint16`` MONOCHROME2 chest X-ray array.

        Must be strictly stateless and deterministic across calls (no cross-request
        running statistics, online quantile adaptation, or active dropout).
        """

    @abstractmethod
    def map_to_labels(self, raw: Any) -> dict[str, float]:
        """Map one raw output from ``predict`` to ``{label: probability}`` for exactly ``self.labels``."""

    # ── Built-in /inference HTTP API (used directly in production & local testing) ──

    def handle_inference_request(
        self,
        payload: Mapping[str, Any],
        *,
        decimals: int = 3,
    ) -> dict[str, Any]:
        """Process one JSON ``POST /inference`` body ``{"image_base64": "<png_b64>"}``.

        Returns ``{"predictions": {label: float}, "labels": [...]}``.
        """
        if not isinstance(payload, Mapping):
            raise ValueError("request body must be a JSON object")
        image_b64 = payload.get("image_base64")
        if not isinstance(image_b64, str) or not image_b64.strip():
            raise ValueError("request body must contain a non-empty 'image_base64' string")
        pixels = decode_png_b64_uint16(image_b64)
        raw = self.predict(pixels)
        preds = _validate_predictions(self.map_to_labels(raw), tuple(self.labels), decimals)
        return {"predictions": preds, "labels": list(self.labels)}

    def create_http_server(
        self,
        *,
        host: str = "0.0.0.0",
        port: int = DEFAULT_INFERENCE_PORT,
        decimals: int = 3,
        auth_token: str = "",
    ) -> HTTPServer:
        """Create a stdlib single-concurrency HTTP server exposing ``GET /health`` and ``POST /inference``."""
        return create_inference_http_server(
            infer_fn=lambda payload: self.handle_inference_request(payload, decimals=decimals),
            labels=tuple(self.labels),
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
        server = self.create_http_server(host=host, port=port, decimals=decimals, auth_token=auth_token)
        try:
            server.serve_forever()
        finally:
            server.server_close()


def create_inference_http_server(
    *,
    infer_fn: Callable[[dict[str, Any]], dict[str, Any]],
    labels: tuple[str, ...],
    host: str = "0.0.0.0",
    port: int = DEFAULT_INFERENCE_PORT,
    auth_token: str = "",
    shutdown_fn: Callable[[], None] | None = None,
    fatal_error_fn: Callable[[BaseException], None] | None = None,
) -> HTTPServer:
    """Build a hardened, single-request-at-a-time HTTP/1.1 server for ``/health`` and ``/inference``.

    Shared by both ``ChestXRayClassifierInference.serve()`` (production) and the
    trusted validator parent harness (isolated sandbox evaluation).
    """

    class _Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            # Silence per-request stdout/stderr logging to prevent protocol pollution or log flooding.
            return

        def _send_json(self, status: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body, sort_keys=True).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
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
                        # Consume trailing CRLF (and optional trailer headers until blank line).
                        while True:
                            trailer = self.rfile.readline(1024)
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
            self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path not in ("/inference", "/shutdown"):
                self._send_json(404, {"error": "not_found"})
                return
            if not self._check_auth():
                self._send_json(401, {"error": "unauthorized"})
                return
            if path == "/shutdown":
                if shutdown_fn is None:
                    self._send_json(404, {"error": "not_found"})
                    return
                self._send_json(200, {"status": "shutting_down"})
                shutdown_fn()
                return

            body, body_status, body_err = self._read_request_body()
            if body is None:
                self._send_json(body_status, {"error": body_err})
                return
            try:
                payload = json.loads(body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                self._send_json(400, {"error": f"invalid_json: {exc}"})
                return
            if not isinstance(payload, dict):
                self._send_json(400, {"error": "request body must be a JSON object"})
                return
            try:
                result = infer_fn(payload)
            except ValueError as exc:
                self._send_json(422, {"error": str(exc)})
                return
            except Exception as exc:
                if fatal_error_fn is not None:
                    self._send_json(500, {"error": f"inference_failed: {type(exc).__name__}"})
                    fatal_error_fn(exc)
                    return
                self._send_json(500, {"error": f"inference_failed: {type(exc).__name__}: {exc}"})
                return
            self._send_json(200, result)

    class _ReusableHTTPServer(HTTPServer):
        allow_reuse_address = True

    return _ReusableHTTPServer((host, port), _Handler)


def is_inference_base_class(base_class: str | None) -> bool:
    """True when ``base_class`` selects the v2 single-image HTTP inference contract."""
    return str(base_class or "").strip() == INFERENCE_BASE_CLASS
