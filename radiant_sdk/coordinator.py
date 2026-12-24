"""Lightweight CPU round coordinator for single-image HTTP ``/inference`` evaluation.

Security & performance architecture:
  1. Runs ONLY in the validator-owned lightweight CPU coordinator Modal Sandbox —
     the **only** sandbox in a round with read-only access to ``/inputs``
     (metadata-stripped 16-bit grayscale ``<32hex>.png`` files).
  2. Miner sandboxes mount **no** ``/inputs`` volume at all, run with deny-all
     outbound network (``outbound_cidr_allowlist=[]`` + worker ``CLONE_NEWUSER|CLONE_NEWNET``
     empty Linux network namespace), and expose only a per-sandbox Bearer-authenticated
     ``POST /inference`` endpoint.
  3. Runs **three independently shuffled passes** (``DEFAULT_SHUFFLED_PASSES = 3``)
     against **three fresh, independent Miner Sandboxes** in parallel (one fresh
     sandbox per pass, zero shared RAM between passes), sharing a single read-only
     bounded RAM payload cache in the Coordinator. Because each pass starts with empty
     RAM, neither pixel-hash caching nor causal online running-stat adaptation can
     survive across passes: any pairwise drift > ``BATCH_INVARIANCE_TOL`` (0.01) or
     valid/error mismatch immediately halts all sandboxes and returns
     ``status="score_drift"`` / ``reason_code="SCORE_DRIFT"`` (scored ``0.0``).
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import hashlib
import http.client
import json
import os
import random
import re
import socket
import ssl
import statistics
import sys
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from . import reasons as R
from .bridge import BRIDGE_HEADER
from .harness import (
    BATCH_INVARIANCE_TOL,
    RESULT_PREFIX,
    STARTED_MARKER,
    _proto_write,
    _setup_protocol_channel,
    check_output,
)

PNG_VOLUME_FILE_RE = re.compile(r"^[0-9a-f]{32}\.png$")
_INFERENCE_TOKEN_ENV = "RADIANT_INFERENCE_TOKEN"
_INFERENCE_TOKENS_ENV = "RADIANT_INFERENCE_TOKENS"
_PROTO_TOKEN_ENV = "RADIANT_PROTO_TOKEN"
DEFAULT_SHUFFLED_PASSES = 3
DEFAULT_PER_REQUEST_TIMEOUT_S = 60.0
# Relative drift & threshold-flip guards (H-1): close micro-amplitude online calibration
# bypasses (e.g. compressing all scores into [0.195, 0.205] so raw drift stays <= 0.01).
RELATIVE_DRIFT_MAX_FRAC = 0.15
THRESHOLD_FLIP_MAX_FRAC = 0.05
THRESHOLD_FLIP_MIN_COUNT = 2
# Hard cap on any HTTP response body read from a miner sandbox (prevents response-bomb OOM).
MAX_RESPONSE_BYTES = 65_536
# Cap on Coordinator RAM payload cache inside the 4 GiB CPU sandbox.
MAX_PAYLOAD_CACHE_BYTES = 1536 * 1024 * 1024
# Minimum request duration (s) before an edge 504 or transport drop can be attributed
# to a miner-induced stall when the target slot also fails /shutdown and refuses to exit.
STALLED_PROXY_MIN_ELAPSED_S = 25.0


class _ConnectTimeoutError(TimeoutError):
    """TCP/TLS connect timeout before any HTTP request bytes were sent to the miner."""


def _quantile(sorted_vals: list[float], q: float) -> float:
    """Linear-interpolated quantile on a non-empty pre-sorted list (stdlib-only)."""
    n = len(sorted_vals)
    if n == 1:
        return sorted_vals[0]
    pos = max(0.0, min(1.0, q)) * (n - 1)
    lo = int(pos)
    hi = min(n - 1, lo + 1)
    frac = pos - lo
    return sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])


class _KeepAliveClient:
    """Persistent HTTP/1.1 Keep-Alive client with bounded response reads and wall-clock deadlines."""

    def __init__(self, base_url: str, *, auth_token: str = "", timeout: float = 30.0) -> None:
        parsed = urlparse(base_url.rstrip("/"))
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError(f"invalid target URL: {base_url!r}")
        self._scheme = parsed.scheme
        self._host = parsed.hostname
        self._port = parsed.port or (443 if parsed.scheme == "https" else 80)
        self._base_path = parsed.path.rstrip("/")
        self._auth_header = f"Bearer {auth_token}" if auth_token else ""
        self._timeout = float(timeout)
        self._conn: http.client.HTTPConnection | None = None
        self._ssl_ctx = ssl.create_default_context() if parsed.scheme == "https" else None
        self.last_response_from_bridge: bool = False

    def _connect(self, timeout: float) -> http.client.HTTPConnection:
        self.close()
        if self._scheme == "https":
            conn: http.client.HTTPConnection = http.client.HTTPSConnection(
                self._host, self._port, timeout=timeout, context=self._ssl_ctx,
            )
        else:
            conn = http.client.HTTPConnection(self._host, self._port, timeout=timeout)
        try:
            conn.connect()
        except (TimeoutError, socket.timeout) as exc:
            try:
                conn.close()
            except Exception:
                pass
            raise _ConnectTimeoutError(f"connect timed out: {exc}") from exc
        if conn.sock is not None:
            try:
                conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass
        self._conn = conn
        return conn

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

    def request_raw(
        self,
        method: str,
        path: str,
        *,
        body: bytes | None = None,
        extra_headers: dict[str, str] | None = None,
        timeout: float | None = None,
        retry_once: bool = True,
    ) -> tuple[int, dict[str, Any]]:
        req_timeout = max(0.1, float(timeout if timeout is not None else self._timeout))
        req_deadline = time.monotonic() + req_timeout
        full_path = self._base_path + path
        headers = {
            "Accept": "application/json",
            "Connection": "keep-alive",
        }
        if body is not None:
            headers["Content-Type"] = "application/json"
            headers["Content-Length"] = str(len(body))
        if self._auth_header:
            headers["Authorization"] = self._auth_header
        if extra_headers:
            headers.update(extra_headers)

        attempts = 2 if retry_once else 1
        last_exc: Exception | None = None
        for attempt in range(attempts):
            conn = self._conn
            reused = conn is not None
            rem = req_deadline - time.monotonic()
            if rem <= 0:
                self.close()
                raise TimeoutError("HTTP request exceeded wall-clock timeout")
            try:
                if conn is None:
                    conn = self._connect(rem)
                elif conn.sock is not None:
                    conn.sock.settimeout(rem)
                rem = req_deadline - time.monotonic()
                if rem <= 0:
                    raise TimeoutError("HTTP request exceeded wall-clock timeout")
                if conn.sock is not None:
                    conn.sock.settimeout(rem)
                conn.request(method, full_path, body=body, headers=headers)
                rem = req_deadline - time.monotonic()
                if rem <= 0:
                    raise TimeoutError("HTTP response headers exceeded wall-clock timeout")
                if conn.sock is not None:
                    conn.sock.settimeout(rem)
                resp = conn.getresponse()
                chunks: list[bytes] = []
                total_read = 0
                read_fn = getattr(resp, "read1", resp.read)
                while total_read <= MAX_RESPONSE_BYTES:
                    rem = req_deadline - time.monotonic()
                    if rem <= 0:
                        raise TimeoutError("HTTP response body exceeded wall-clock timeout")
                    if conn.sock is not None:
                        conn.sock.settimeout(rem)
                    to_read = min(4096, MAX_RESPONSE_BYTES + 1 - total_read)
                    chunk = read_fn(to_read)
                    if not chunk:
                        break
                    chunks.append(chunk)
                    total_read += len(chunk)
                if total_read > MAX_RESPONSE_BYTES:
                    self.close()
                    raise ValueError(f"miner HTTP response exceeded {MAX_RESPONSE_BYTES} byte cap")
                status = int(resp.status)
                conn_hdr = (resp.getheader("Connection") or "").lower()
                self.last_response_from_bridge = (resp.getheader(BRIDGE_HEADER) or "").strip() == "1"
                # Explicitly close the completed HTTPResponse (leaving the TCP socket open for
                # Keep-Alive reuse) to avoid ResponseNotReady on older Python 3.12 patch releases
                # where HTTPResponse.read1() did not auto-close on Content-Length EOF (gh-113199).
                resp.close()
                raw = b"".join(chunks)
                if conn_hdr == "close":
                    self.close()
                try:
                    parsed = json.loads(raw.decode("utf-8")) if raw else {}
                except (UnicodeDecodeError, json.JSONDecodeError):
                    parsed = {"error": raw.decode("utf-8", "replace")[:500]}
                if not isinstance(parsed, dict):
                    parsed = {"error": f"non-object JSON response ({type(parsed).__name__})"}
                return status, parsed
            except (http.client.RemoteDisconnected, http.client.CannotSendRequest, BrokenPipeError, ConnectionResetError) as exc:
                self.close()
                last_exc = exc
                if reused and attempt + 1 < attempts and time.monotonic() < req_deadline:
                    continue
                raise
            except Exception:
                self.close()
                raise
        assert last_exc is not None
        raise last_exc


class _MinerLoadError(RuntimeError):
    """Raised when a miner sandbox fails or times out during load_model()."""

    def __init__(self, code: str, detail: str, *, load_s: float = 0.0, observed_gpu: str | None = None) -> None:
        super().__init__(detail)
        self.code = code
        self.detail = detail
        self.load_s = float(load_s)
        self.observed_gpu = observed_gpu


def wait_for_health(
    client: _KeepAliveClient,
    *,
    timeout_s: float,
    poll_interval_s: float = 0.2,
    abort_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Wait until ``GET /health`` returns HTTP 200 and return its JSON payload."""
    deadline = time.monotonic() + max(1.0, timeout_s)
    last_err = "health endpoint not yet reachable"
    while time.monotonic() < deadline:
        if abort_event is not None and abort_event.is_set():
            return {}
        left = max(0.5, min(5.0, deadline - time.monotonic()))
        try:
            status, payload = client.request_raw("GET", "/health", timeout=left, retry_once=False)
            if status == 200 and payload.get("status") == "ok":
                return payload
            if status == 500 and client.last_response_from_bridge:
                raise _MinerLoadError(
                    R.sanitize_sandbox_reason(payload.get("reason_code"), default=R.LOAD_CRASH),
                    str(payload.get("error") or "miner failed during load_model")[:1000],
                )
            last_err = f"HTTP {status}: {payload}"
        except _MinerLoadError:
            raise
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
        time.sleep(min(poll_interval_s, max(0.05, deadline - time.monotonic())))
    raise TimeoutError(f"miner inference server did not become healthy within {timeout_s:.1f}s ({last_err})")


def trigger_load_and_wait(
    client: _KeepAliveClient,
    *,
    connect_timeout_s: float,
    load_timeout_s: float,
    poll_interval_s: float = 0.1,
    abort_event: threading.Event | None = None,
) -> tuple[float, str | None]:
    """Trigger ``POST /load`` on ``radiant_sdk/bridge.py`` and measure external ``load_s`` until ``/health`` 200.

    ``load_t0`` is anchored at the first ``POST /load`` attempt that connects past TCP/TLS
    (reset only on ``_ConnectTimeoutError`` before the bridge could receive the request), and
    retained across transport-drop retries so a lost ``202`` response followed by a ``200`` retry
    still measures the full load duration instead of collapsing to ``0.001``.

    Returns ``(load_s, observed_gpu)``.
    Raises ``_MinerLoadError`` for miner load crashes/timeouts (scored 0.0) and
    ``TimeoutError`` / ``RuntimeError`` for tunnel/infra unavailability (``infra_failed``).
    """
    conn_deadline = time.monotonic() + max(1.0, float(connect_timeout_s))
    last_err = "miner bridge /load not yet reachable"
    load_t0: float | None = None
    load_maybe_delivered = False
    initial_status: int | None = None
    initial_payload: dict[str, Any] = {}

    while time.monotonic() < conn_deadline:
        if abort_event is not None and abort_event.is_set():
            return 0.0, None
        left = max(0.5, min(5.0, conn_deadline - time.monotonic()))
        attempt_t0 = time.monotonic()
        if load_t0 is None:
            load_t0 = attempt_t0
        try:
            st, pl = client.request_raw("POST", "/load", body=b"{}", timeout=left, retry_once=False)
            if st == 401:
                raise RuntimeError("miner inference server rejected coordinator bearer token on /load")
            if st in (200, 202, 500) and (client.last_response_from_bridge or st in (200, 202)):
                load_maybe_delivered = True
                initial_status = st
                initial_payload = pl
                break
            # Non-bridge 502/503 before any attempt could have reached the bridge: reset load_t0
            # so edge/tunnel warmup does not eat into load_timeout_s.
            if not client.last_response_from_bridge and st in (502, 503):
                if not load_maybe_delivered:
                    load_t0 = None
            else:
                load_maybe_delivered = True
            last_err = f"HTTP {st}: {pl}"
        except (_ConnectTimeoutError, ConnectionRefusedError) as exc:
            # TCP/TLS connect timed out or was refused before request bytes were sent.
            # Clear load_t0 only if no earlier attempt may already have delivered /load.
            if not load_maybe_delivered:
                load_t0 = None
            last_err = f"{type(exc).__name__}: {exc}"
        except RuntimeError:
            raise
        except Exception as exc:
            # Connection reset/EOF after send may mean the bridge already started loading; preserve load_t0.
            load_maybe_delivered = True
            last_err = f"{type(exc).__name__}: {exc}"
        time.sleep(min(0.2, max(0.05, conn_deadline - time.monotonic())))

    if initial_status is None or load_t0 is None:
        raise TimeoutError(f"miner bridge did not accept /load within {connect_timeout_s:.1f}s ({last_err})")

    load_limit = max(1.0, float(load_timeout_s))
    if initial_status == 200 and initial_payload.get("status") == "ok":
        load_s = round(max(0.001, time.monotonic() - load_t0), 4)
        if load_s > load_limit:
            raise _MinerLoadError(
                R.LOAD_TIMEOUT,
                f"load_model exceeded {load_limit:.1f}s ({load_s:.2f}s)",
                load_s=load_s,
            )
        obs = initial_payload.get("observed_gpu")
        return load_s, (str(obs) if isinstance(obs, str) and obs.strip() else None)
    if initial_status == 500:
        raise _MinerLoadError(
            R.sanitize_sandbox_reason(initial_payload.get("reason_code"), default=R.LOAD_CRASH),
            str(initial_payload.get("error") or "miner failed during load_model")[:1000],
            load_s=round(max(0.001, time.monotonic() - load_t0), 4),
        )

    load_deadline = load_t0 + load_limit
    last_infra_err: str | None = None
    infra_err_since: float | None = None
    infra_grace_s = min(15.0, max(3.0, load_limit * 0.25))

    while True:
        if abort_event is not None and abort_event.is_set():
            return round(max(0.001, time.monotonic() - load_t0), 4), None
        now = time.monotonic()
        rem = load_deadline - now
        if rem <= 0.0:
            raise _MinerLoadError(
                R.LOAD_TIMEOUT,
                f"load_model exceeded {load_limit:.1f}s",
                load_s=round(now - load_t0, 4),
            )
        req_to = max(0.5, min(5.0, rem))
        try:
            st, pl = client.request_raw("GET", "/health", timeout=req_to, retry_once=False)
            if st == 401:
                raise RuntimeError("miner inference server rejected coordinator bearer token on /health")
            if st == 200 and pl.get("status") == "ok":
                load_s = round(max(0.001, time.monotonic() - load_t0), 4)
                if load_s > load_limit:
                    raise _MinerLoadError(
                        R.LOAD_TIMEOUT,
                        f"load_model exceeded {load_limit:.1f}s ({load_s:.2f}s)",
                        load_s=load_s,
                    )
                obs = pl.get("observed_gpu")
                return load_s, (str(obs) if isinstance(obs, str) and obs.strip() else None)
            if st == 500 and client.last_response_from_bridge:
                raise _MinerLoadError(
                    R.sanitize_sandbox_reason(pl.get("reason_code"), default=R.LOAD_CRASH),
                    str(pl.get("error") or "miner failed during load_model")[:1000],
                    load_s=round(max(0.001, time.monotonic() - load_t0), 4),
                )
            if st == 503 and client.last_response_from_bridge and pl.get("status") in ("idle", "loading"):
                last_infra_err = None
                infra_err_since = None
            else:
                last_infra_err = f"HTTP {st}: {pl}"
                if infra_err_since is None:
                    infra_err_since = time.monotonic()
        except (_MinerLoadError, RuntimeError):
            raise
        except Exception as exc:
            last_infra_err = f"{type(exc).__name__}: {exc}"
            if infra_err_since is None:
                infra_err_since = time.monotonic()

        if infra_err_since is not None and (time.monotonic() - infra_err_since) >= infra_grace_s:
            raise TimeoutError(f"miner tunnel unavailable during load_model ({last_infra_err})")

        sleep_for = min(poll_interval_s, max(0.02, load_deadline - time.monotonic()))
        if sleep_for > 0:
            time.sleep(sleep_for)


def _shuffled_passes(tokens: list[str], order_seed: str, passes: int) -> list[list[str]]:
    """Build ``passes`` distinct deterministic permutations of ``tokens`` from ``order_seed``."""
    base = sorted(tokens)
    n_passes = max(1, int(passes))
    seen: list[tuple[str, ...]] = []
    out: list[list[str]] = []
    for p_idx in range(n_passes):
        attempt = 0
        while True:
            digest = hashlib.sha256(f"{order_seed}:pass:{p_idx}:{attempt}".encode("utf-8")).digest()
            rng = random.Random(int.from_bytes(digest, "big"))
            perm = list(base)
            rng.shuffle(perm)
            key = tuple(perm)
            if len(base) <= 1 or key not in seen or attempt >= 32:
                seen.append(key)
                out.append(perm)
                break
            attempt += 1
    return out


def drive_inference_round(
    *,
    target_url: str = "",
    targets: list[tuple[str, str]] | None = None,
    inputs_dir: Path,
    expected_labels: tuple[str, ...],
    decimals: int,
    order_seed: str = "",
    auth_token: str = "",
    eval_timeout_s: float = 600.0,
    health_timeout_s: float = 30.0,
    load_timeout_s: float = 300.0,
    trigger_load: bool = False,
    passes: int = DEFAULT_SHUFFLED_PASSES,
    per_request_timeout_s: float = DEFAULT_PER_REQUEST_TIMEOUT_S,
    decision_threshold: float | None = None,
    require_hex_filenames: bool = True,
    shutdown_after: bool = True,
) -> dict[str, Any]:
    """Stream ``passes`` distinct shuffled passes to fresh miner sandbox(es) over HTTP/1.1 Keep-Alive.

    When ``targets`` has one ``(url, auth_token)`` per pass (the production 3-fresh-sandbox path),
    all passes execute concurrently against their dedicated fresh Miner Sandboxes while sharing a
    single read-only bounded RAM payload cache. When a single ``target_url`` is given, passes run
    sequentially against that endpoint.
    """
    paths = sorted(inputs_dir.glob("*.png"))
    if not paths:
        return {
            "status": "failed",
            "reason_code": R.SANDBOX_FAILED,
            "detail": f"no .png input files found in {inputs_dir}",
        }
    if require_hex_filenames:
        bad = [p.name for p in paths if not PNG_VOLUME_FILE_RE.fullmatch(p.name)]
        if bad:
            return {
                "status": "failed",
                "reason_code": R.SANDBOX_FAILED,
                "detail": f"unexpected non-token input files on round volume: {bad[:5]}",
            }

    resolved_targets: list[tuple[str, str]]
    if targets is not None:
        resolved_targets = [(str(u).strip(), str(t)) for u, t in targets]
    else:
        if not target_url.strip():
            return {
                "status": "failed",
                "reason_code": R.SANDBOX_FAILED,
                "detail": "no miner target_url provided",
            }
        resolved_targets = [(target_url.strip(), auth_token)]

    pass_orders = _shuffled_passes([p.stem for p in paths], order_seed, passes)
    if len(resolved_targets) not in (1, len(pass_orders)):
        return {
            "status": "failed",
            "reason_code": R.SANDBOX_FAILED,
            "detail": f"expected 1 or {len(pass_orders)} targets, got {len(resolved_targets)}",
        }

    # Pre-encode PNG JSON payloads into RAM up to a safe memory cap (1.5 GiB inside the 4 GiB
    # Coordinator) so normal 100-study CXR rounds stream all passes with zero disk/encode delay
    # while pathological oversized rounds fall back to on-demand encoding without OOMing.
    path_by_token: dict[str, Path] = {p.stem: p for p in paths}
    payload_cache: dict[str, bytes] = {}
    cached_bytes = 0
    for p in paths:
        est_size = ((p.stat().st_size + 2) // 3) * 4 + 32
        if cached_bytes + est_size <= MAX_PAYLOAD_CACHE_BYTES:
            b64 = base64.b64encode(p.read_bytes())
            body = b'{"image_base64":"' + b64 + b'"}'
            payload_cache[p.stem] = body
            cached_bytes += len(body)

    def _payload_for(token: str) -> bytes:
        cached = payload_cache.get(token)
        if cached is not None:
            return cached
        b64 = base64.b64encode(path_by_token[token].read_bytes())
        return b'{"image_base64":"' + b64 + b'"}'

    state_lock = threading.RLock()
    abort_event = threading.Event()
    terminal_error: list[dict[str, Any]] = []
    shutdown_failures: list[str] = []
    shutdown_failed_passes: set[int] = set()
    bridge_slow_requests: dict[str, float] = {}
    bridge_failed_reasons: list[str] = []

    pass0_preds: dict[str, dict[str, float] | None] = {}
    per_pass_preds: list[dict[str, dict[str, float]]] = [{} for _ in range(len(pass_orders))]
    per_pass_load_s: list[float] = []
    per_pass_eval_s: list[float] = []
    observed_gpus: list[str] = []
    seen_validity: dict[str, bool] = {}  # token -> True if valid dict, False if None
    min_preds: dict[str, dict[str, float]] = {}
    max_preds: dict[str, dict[str, float]] = {}
    drift_box = {"max_drift": 0.0}

    _TERMINAL_PRIORITY = {"infra_failed": 1, "failed": 2, "score_drift": 3}

    def _set_terminal(res: dict[str, Any]) -> None:
        with state_lock:
            # Always prioritize score_drift > failed > infra_failed over secondary abort errors.
            if not terminal_error or (
                _TERMINAL_PRIORITY.get(str(res.get("status")), 0)
                > _TERMINAL_PRIORITY.get(str(terminal_error[0].get("status")), 0)
            ):
                terminal_error[:] = [res]
        abort_event.set()

    def _record_prediction(pass_idx: int, token: str, parsed_pred: dict[str, float] | None) -> bool:
        """Record one study's prediction from pass `pass_idx` and check pairwise drift across all passes."""
        with state_lock:
            if abort_event.is_set():
                return False
            if pass_idx == 0:
                pass0_preds[token] = parsed_pred
            if parsed_pred is not None and 0 <= pass_idx < len(per_pass_preds):
                per_pass_preds[pass_idx][token] = dict(parsed_pred)

            is_valid = parsed_pred is not None
            prev_valid = seen_validity.get(token)
            if prev_valid is None:
                seen_validity[token] = is_valid
                if parsed_pred is not None:
                    min_preds[token] = dict(parsed_pred)
                    max_preds[token] = dict(parsed_pred)
                return True

            if prev_valid != is_valid:
                _set_terminal({
                    "status": "score_drift",
                    "reason_code": R.SCORE_DRIFT,
                    "detail": (
                        f"score drift across fresh shuffled passes (pass {pass_idx + 1}): "
                        "identical study alternated between valid output and error"
                    ),
                    "passes": len(pass_orders),
                })
                return False

            if parsed_pred is not None:
                mins = min_preds[token]
                maxs = max_preds[token]
                diff = 0.0
                lbl = expected_labels[0] if expected_labels else ""
                for label in expected_labels:
                    v = float(parsed_pred[label])
                    if v < mins[label]:
                        mins[label] = v
                    if v > maxs[label]:
                        maxs[label] = v
                    span = maxs[label] - mins[label]
                    if span > diff:
                        diff = span
                        lbl = label
                if diff > drift_box["max_drift"]:
                    drift_box["max_drift"] = diff
                if diff > BATCH_INVARIANCE_TOL + 1e-9:
                    _set_terminal({
                        "status": "score_drift",
                        "reason_code": R.SCORE_DRIFT,
                        "detail": (
                            f"score drift across fresh shuffled passes (pass {pass_idx + 1}, "
                            f"label={lbl!r}, diff={diff:.4f} > tol={BATCH_INVARIANCE_TOL:.4f}): "
                            "predictions must be deterministic and independent of study order"
                        ),
                        "passes": len(pass_orders),
                        "invariance_max_diff": round(diff, 6),
                    })
                    return False
            return True

    def _run_client_passes(
        target_url_item: str,
        target_token: str,
        assigned_passes: list[tuple[int, list[str]]],
        deadline_box: dict[str, float],
    ) -> None:
        client = _KeepAliveClient(target_url_item, auth_token=target_token, timeout=per_request_timeout_s)
        try:
            try:
                if trigger_load:
                    load_s_k, obs_gpu_k = trigger_load_and_wait(
                        client,
                        connect_timeout_s=health_timeout_s,
                        load_timeout_s=load_timeout_s,
                        abort_event=abort_event,
                    )
                    if not abort_event.is_set():
                        with state_lock:
                            per_pass_load_s.append(load_s_k)
                            if obs_gpu_k:
                                observed_gpus.append(obs_gpu_k)
                else:
                    h_payload = wait_for_health(client, timeout_s=health_timeout_s, abort_event=abort_event)
                    obs_gpu_k = h_payload.get("observed_gpu") if isinstance(h_payload, dict) else None
                    if isinstance(obs_gpu_k, str) and obs_gpu_k.strip():
                        with state_lock:
                            observed_gpus.append(obs_gpu_k.strip())
            except _MinerLoadError as exc:
                _set_terminal({
                    "status": "failed",
                    "reason_code": exc.code,
                    "failure_phase": "load",
                    "load_s": round(max(0.0, exc.load_s), 4),
                    "detail": str(exc)[:1000],
                })
                return
            except (TimeoutError, RuntimeError) as exc:
                _set_terminal({
                    "status": "infra_failed",
                    "reason_code": R.SANDBOX_FAILED,
                    "failure_phase": "load" if trigger_load else "health",
                    "detail": str(exc)[:1000],
                })
                return
            if abort_event.is_set():
                return

            with state_lock:
                if "t0" not in deadline_box:
                    deadline_box["t0"] = time.monotonic()

            for pass_idx, order in assigned_passes:
                pass_t0 = time.monotonic()
                pass_deadline = pass_t0 + max(1.0, float(eval_timeout_s))
                try:
                    for token in order:
                        if abort_event.is_set():
                            return
                        body = _payload_for(token)
                        left = pass_deadline - time.monotonic()
                        if left <= 0:
                            _set_terminal({
                                "status": "failed",
                                "reason_code": R.EVAL_TIMEOUT,
                                "eval_s": round(max(0.001, time.monotonic() - pass_t0), 4),
                                "detail": f"coordinator evaluation exceeded {eval_timeout_s:.1f}s (pass {pass_idx + 1}/{len(pass_orders)})",
                            })
                            return
                        req_timeout = min(float(per_request_timeout_s), max(0.1, left))
                        tok_digest = hashlib.sha256(token.encode("utf-8")).hexdigest()[:32]
                        req_id = f"p{pass_idx}-{tok_digest}"
                        req_t0 = time.monotonic()
                        try:
                            status, payload = client.request_raw(
                                "POST",
                                "/inference",
                                body=body,
                                extra_headers={
                                    "X-Radiant-Request-Id": req_id,
                                    "X-Radiant-Timeout": f"{req_timeout:.2f}",
                                },
                                timeout=req_timeout,
                            )
                        except _ConnectTimeoutError as exc:
                            # TCP/TLS connect timed out before sending /inference: tunnel/network infra, not miner compute.
                            _set_terminal({
                                "status": "infra_failed",
                                "reason_code": R.SANDBOX_FAILED,
                                "detail": f"connection to miner inference server timed out (pass {pass_idx + 1}): {exc}",
                            })
                            return
                        except (TimeoutError, socket.timeout):
                            _set_terminal({
                                "status": "failed",
                                "reason_code": R.EVAL_TIMEOUT,
                                "eval_s": round(max(0.001, time.monotonic() - pass_t0), 4),
                                "detail": f"inference request timed out for {token} (pass {pass_idx + 1})",
                            })
                            return
                        except ValueError as exc:
                            # Local response-cap violation (e.g. > MAX_RESPONSE_BYTES response bomb).
                            _set_terminal({
                                "status": "failed",
                                "reason_code": R.EVAL_CRASH,
                                "eval_s": round(max(0.001, time.monotonic() - pass_t0), 4),
                                "detail": f"invalid response from miner inference server: {exc}",
                            })
                            return
                        except Exception as exc:
                            # Transport/TLS/DNS/tunnel drops are infra unless modal_runner observes a miner crash or stall.
                            req_elapsed_s = time.monotonic() - req_t0
                            _set_terminal({
                                "status": "infra_failed",
                                "reason_code": R.SANDBOX_FAILED,
                                "detail": f"connection to miner inference server failed: {type(exc).__name__}: {exc}",
                                "request_elapsed_s": round(req_elapsed_s, 3),
                                "stalled_pass": pass_idx,
                                "stalled_request_id": req_id,
                            })
                            return
                        req_elapsed_s = time.monotonic() - req_t0
                        if time.monotonic() > pass_deadline:
                            _set_terminal({
                                "status": "failed",
                                "reason_code": R.EVAL_TIMEOUT,
                                "eval_s": round(max(0.001, time.monotonic() - pass_t0), 4),
                                "detail": f"coordinator evaluation exceeded {eval_timeout_s:.1f}s (pass {pass_idx + 1}/{len(pass_orders)})",
                            })
                            return
                        if status == 401:
                            # Bearer auth is enforced exclusively by the trusted bridge;
                            # HTTP 401 indicates token/tunnel routing mismatch, not miner code failure.
                            _set_terminal({
                                "status": "infra_failed",
                                "reason_code": R.SANDBOX_FAILED,
                                "detail": "miner inference server rejected coordinator bearer token",
                            })
                            return
                        if status == 500:
                            _set_terminal({
                                "status": "failed",
                                "reason_code": R.sanitize_sandbox_reason(payload.get("reason_code"), default=R.EVAL_CRASH),
                                "eval_s": round(max(0.001, time.monotonic() - pass_t0), 4),
                                "detail": str(payload.get("error") or "miner inference server returned HTTP 500")[:1000],
                            })
                            return
                        if status in (502, 503, 504):
                            # Modal tunnel/edge proxy errors (trusted bridge only emits 500 on worker crash/timeout).
                            # Record elapsed time, pass, & request ID so modal_runner can attribute prolonged 504 miner stalls.
                            _set_terminal({
                                "status": "infra_failed",
                                "reason_code": R.SANDBOX_FAILED,
                                "detail": str(payload.get("error") or f"miner tunnel proxy returned HTTP {status}")[:1000],
                                "http_status": status,
                                "request_elapsed_s": round(req_elapsed_s, 3),
                                "stalled_pass": pass_idx,
                                "stalled_request_id": req_id,
                            })
                            return

                        parsed_pred: dict[str, float] | None = None
                        if status == 200:
                            try:
                                parsed_pred = check_output(payload.get("predictions"), expected_labels, decimals)
                            except ValueError:
                                parsed_pred = None
                        elif status == 422:
                            parsed_pred = None
                        else:
                            # Unexpected non-422 4xx/other statuses (e.g. edge HTTP 429) must never
                            # fall through to parsed_pred=None (which would trigger false SCORE_DRIFT).
                            _set_terminal({
                                "status": "infra_failed",
                                "reason_code": R.SANDBOX_FAILED,
                                "detail": str(payload.get("error") or f"unexpected HTTP {status} from miner endpoint")[:1000],
                            })
                            return

                        if not _record_prediction(pass_idx, token, parsed_pred):
                            return
                finally:
                    pass_dt = round(max(0.001, time.monotonic() - pass_t0), 4)
                    with state_lock:
                        per_pass_eval_s.append(pass_dt)
        finally:
            if shutdown_after:
                last_shutdown_err: str | None = None
                shutdown_ok = False
                aborted = abort_event.is_set()
                max_attempts = 1 if aborted else 3
                shutdown_timeout = 2.0 if aborted else 5.0
                for attempt in range(max_attempts):
                    try:
                        s_status, s_payload = client.request_raw(
                            "POST",
                            "/shutdown",
                            body=b"{}",
                            timeout=shutdown_timeout,
                            retry_once=not aborted,
                        )
                        if s_status == 200:
                            raw_slow = s_payload.get("slow_requests") if isinstance(s_payload, dict) else None
                            if isinstance(raw_slow, dict):
                                with state_lock:
                                    for rk, rv in raw_slow.items():
                                        if isinstance(rk, str) and isinstance(rv, (int, float)) and not isinstance(rv, bool):
                                            bridge_slow_requests[rk[:64]] = max(
                                                bridge_slow_requests.get(rk[:64], 0.0), float(rv)
                                            )
                            raw_fail_code = (
                                s_payload.get("failed_reason_code")
                                if (isinstance(s_payload, dict) and client.last_response_from_bridge)
                                else None
                            )
                            if isinstance(raw_fail_code, str) and raw_fail_code in R.SANDBOX_REASON_CODES:
                                with state_lock:
                                    bridge_failed_reasons.append(raw_fail_code)
                            shutdown_ok = True
                            break
                        last_shutdown_err = f"HTTP {s_status}"
                    except Exception as exc:
                        last_shutdown_err = f"{type(exc).__name__}: {exc}"
                    if attempt + 1 < max_attempts:
                        time.sleep(0.25 * (attempt + 1))
                if not shutdown_ok:
                    with state_lock:
                        shutdown_failures.append(last_shutdown_err or "shutdown request failed")
                        shutdown_failed_passes.update(p_idx for p_idx, _ in assigned_passes)
            client.close()

    deadline_box: dict[str, float] = {}
    if len(resolved_targets) == 1:
        url0, tok0 = resolved_targets[0]
        _run_client_passes(url0, tok0, list(enumerate(pass_orders)), deadline_box)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(resolved_targets)) as pool:
            futs = [
                pool.submit(
                    _run_client_passes,
                    resolved_targets[p_idx][0],
                    resolved_targets[p_idx][1],
                    [(p_idx, pass_orders[p_idx])],
                    deadline_box,
                )
                for p_idx in range(len(pass_orders))
            ]
            for fut in futs:
                fut.result()

    median_load_s = round(statistics.median(per_pass_load_s), 4) if per_pass_load_s else 0.0
    max_eval_s = (
        round(max(per_pass_eval_s), 4)
        if per_pass_eval_s
        else round(max(0.001, time.monotonic() - deadline_box.get("t0", time.monotonic())), 4)
    )
    obs_gpu = observed_gpus[0] if observed_gpus else None

    if terminal_error:
        out = dict(terminal_error[0])
        out.setdefault("load_s", median_load_s)
        if out.get("failure_phase") == "load":
            out["eval_s"] = 0.0
        else:
            existing_eval = out.get("eval_s")
            existing_val = float(existing_eval) if isinstance(existing_eval, (int, float)) and not isinstance(existing_eval, bool) else 0.0
            out["eval_s"] = max(existing_val, max_eval_s)
        if obs_gpu and "observed_gpu" not in out:
            out["observed_gpu"] = obs_gpu
        if out.get("status") == "infra_failed" and shutdown_failures:
            out["shutdown_failed"] = True
            out["shutdown_failed_passes"] = sorted(shutdown_failed_passes)
        if out.get("status") == "infra_failed" and bridge_slow_requests:
            out["slow_requests"] = dict(bridge_slow_requests)
        if out.get("status") == "infra_failed" and bridge_failed_reasons:
            out["bridge_failed_reason"] = bridge_failed_reasons[0]
        return out

    # Post-pass H-1 drift checks across all valid studies (only when >= 2 passes ran).
    # Evaluated BEFORE returning a shutdown-phase infra failure so confirmed drift across
    # completed inference passes always classifies as score_drift (matching raw-drift priority):
    # 1) Span-normalized (relative) drift catches micro-amplitude transductive calibration
    #    (e.g. compressing outputs into [0.195, 0.205] so absolute drift stays <= 0.01) as well
    #    as constant-pass-0 baselines (span == 0.0) that drift > max(2*ULP, 0.002) on later passes.
    # 2) Threshold-flip check catches nontrivial (> 1 ULP) order-dependent crossings of the F-beta
    #    decision boundary (and 1-ULP collapsed-span binary boundary flips) while allowing benign
    #    1-ULP rounding jitter on well-spread calibrated models.
    if len(pass_orders) >= 2 and min_preds:
        ulp = 10.0 ** (-max(0, int(decimals)))
        # Strictly above 1 ULP (so benign 1-ULP rounding jitter never triggers, while >=2-ULP
        # drift on compressed-span or constant-baseline outputs is caught immediately).
        min_rel_drift = max(ulp, 0.001)
        valid_tokens = [tok for tok, pred in pass0_preds.items() if pred is not None and tok in min_preds]
        n_valid = len(valid_tokens)
        for label in expected_labels:
            if n_valid == 0:
                break
            ranked = sorted((float(pass0_preds[tok][label]), tok) for tok in valid_tokens)  # type: ignore[index]
            p0_sorted = [v for v, _ in ranked]
            label_span = p0_sorted[-1] - p0_sorted[0]
            max_lbl_drift = max(max_preds[tok][label] - min_preds[tok][label] for _, tok in ranked)
            # Full-span check (covers discarded tail extremes and constant-baseline drift).
            if (
                max_lbl_drift > min_rel_drift + 1e-9
                and max_lbl_drift > RELATIVE_DRIFT_MAX_FRAC * label_span + 1e-9
            ):
                ratio_val = (max_lbl_drift / label_span) if label_span > 0.0 else float("inf")
                return {
                    "status": "score_drift",
                    "reason_code": R.SCORE_DRIFT,
                    "load_s": median_load_s,
                    "eval_s": max_eval_s,
                    "detail": (
                        f"span-normalized score drift across fresh shuffled passes "
                        f"(label={label!r}, max_drift={max_lbl_drift:.4f}, span={label_span:.4f}, "
                        f"ratio={ratio_val:.2f} > {RELATIVE_DRIFT_MAX_FRAC:.2f}): "
                        "predictions must be deterministic and independent of study order"
                    ),
                    "passes": len(pass_orders),
                    "invariance_max_diff": round(max(drift_box["max_drift"], max_lbl_drift), 6),
                }
            # Trimmed-span check: match drift strictly to the retained non-trimmed studies so
            # planting extreme 0.0/1.0 anchors cannot hide central micro-band drift, while
            # ultra-sparse honest extremes (e.g. 2 positives jittering by 0.002) never false-positive.
            if n_valid >= 10:
                trim_k = max(1, min(4, n_valid // 25))
                retained = ranked[trim_k : n_valid - trim_k]
                robust_span = retained[-1][0] - retained[0][0]
                trimmed_max_drift = max(max_preds[tok][label] - min_preds[tok][label] for _, tok in retained)
                if (
                    trimmed_max_drift > min_rel_drift + 1e-9
                    and trimmed_max_drift > RELATIVE_DRIFT_MAX_FRAC * robust_span + 1e-9
                ):
                    ratio_val = (trimmed_max_drift / robust_span) if robust_span > 0.0 else float("inf")
                    return {
                        "status": "score_drift",
                        "reason_code": R.SCORE_DRIFT,
                        "load_s": median_load_s,
                        "eval_s": max_eval_s,
                        "detail": (
                            f"span-normalized score drift across fresh shuffled passes "
                            f"(label={label!r}, max_drift={trimmed_max_drift:.4f}, span={robust_span:.4f}, "
                            f"ratio={ratio_val:.2f} > {RELATIVE_DRIFT_MAX_FRAC:.2f}): "
                            "predictions must be deterministic and independent of study order"
                        ),
                        "passes": len(pass_orders),
                        "invariance_max_diff": round(max(drift_box["max_drift"], trimmed_max_drift), 6),
                    }
            # Catch anchored micro-band drift even when >4 extreme anchors are planted at each tail
            # (or when 2+ extreme anchors also drift to inflate max(cluster_p0) - min(cluster_p0)):
            # evaluate BOTH full and trimmed/IQR spans of the drifting studies themselves.
            drifting_p0 = sorted(
                (float(pass0_preds[tok][label]), max_preds[tok][label] - min_preds[tok][label])  # type: ignore[index]
                for tok in valid_tokens
                if (max_preds[tok][label] - min_preds[tok][label]) > min_rel_drift + 1e-9
            )
            drifting_any_p0 = sorted(
                (float(pass0_preds[tok][label]), max_preds[tok][label] - min_preds[tok][label])  # type: ignore[index]
                for tok in valid_tokens
                if (max_preds[tok][label] - min_preds[tok][label]) >= ulp - 1e-9
            )
            cluster_pairs: list[tuple[float, float]] | None = None
            if (
                max_lbl_drift > 2.0 * min_rel_drift + 1e-9
                and len(drifting_p0) >= max(5, int(0.15 * n_valid))
            ):
                cluster_pairs = drifting_p0
            elif (
                max_lbl_drift > min_rel_drift + 1e-9
                and len(drifting_any_p0) >= max(8, int(0.25 * n_valid))
            ):
                cluster_pairs = drifting_any_p0
            if cluster_pairs is not None:
                c_vals = [v for v, _ in cluster_pairs]
                drifting_span = c_vals[-1] - c_vals[0]
                c_trim = max(1, min(4, len(cluster_pairs) // 10))
                if len(cluster_pairs) > 2 * c_trim:
                    retained_cluster = cluster_pairs[c_trim : len(cluster_pairs) - c_trim]
                    trimmed_span = retained_cluster[-1][0] - retained_cluster[0][0]
                    trimmed_drift = max(d for _, d in retained_cluster)
                else:
                    trimmed_span = drifting_span
                    trimmed_drift = max_lbl_drift
                iqr_hit = False
                iqr_span = trimmed_span
                if len(cluster_pairs) >= 8:
                    q1_idx = len(cluster_pairs) // 4
                    q3_idx = (3 * len(cluster_pairs)) // 4
                    iqr_slice = cluster_pairs[q1_idx : q3_idx + 1]
                    iqr_span = iqr_slice[-1][0] - iqr_slice[0][0]
                    iqr_med_drift = statistics.median(d for _, d in iqr_slice)
                    if (
                        iqr_med_drift > 2.0 * min_rel_drift + 1e-9
                        and iqr_med_drift > 0.25 * iqr_span + 1e-9
                    ):
                        iqr_hit = True
                if (
                    max_lbl_drift > 0.25 * drifting_span + 1e-9
                    or (
                        trimmed_drift > min_rel_drift + 1e-9
                        and trimmed_drift > 0.25 * trimmed_span + 1e-9
                    )
                    or iqr_hit
                ):
                    eff_span = min(drifting_span, trimmed_span, iqr_span) if iqr_hit else min(drifting_span, trimmed_span)
                    return {
                        "status": "score_drift",
                        "reason_code": R.SCORE_DRIFT,
                        "load_s": median_load_s,
                        "eval_s": max_eval_s,
                        "detail": (
                            f"clustered micro-band score drift across fresh shuffled passes "
                            f"(label={label!r}, max_drift={max_lbl_drift:.4f}, "
                            f"drifting_count={len(cluster_pairs)}/{n_valid}, drifting_span={eff_span:.4f}): "
                            "predictions must be deterministic and independent of study order"
                        ),
                        "passes": len(pass_orders),
                        "invariance_max_diff": round(max(drift_box["max_drift"], max_lbl_drift), 6),
                    }
            # Pairwise rank-inversion check: catches order-dependent transductive re-ranking
            # across fresh shuffled passes even when predictions are spread or anchored.
            # Requires opposite-direction ordering by >= 2 ULP (>= 4 ULP relative swing),
            # so benign 1-ULP rounding jitter produces zero inversions.
            if n_valid >= 10 and max_lbl_drift > min_rel_drift + 1e-9:
                inv_margin = max(2.0 * ulp, 0.002) - 1e-9
                total_pairs = n_valid * (n_valid - 1) // 2
                max_inv_pairs = 0
                for a in range(len(per_pass_preds)):
                    pa = [float(per_pass_preds[a][tok][label]) for tok in valid_tokens]
                    for b in range(a + 1, len(per_pass_preds)):
                        pb = [float(per_pass_preds[b][tok][label]) for tok in valid_tokens]
                        inv = 0
                        for i in range(n_valid):
                            pai = pa[i]
                            pbi = pb[i]
                            for j in range(i + 1, n_valid):
                                da = pai - pa[j]
                                if da >= inv_margin:
                                    if pb[j] - pbi >= inv_margin:
                                        inv += 1
                                elif -da >= inv_margin:
                                    if pbi - pb[j] >= inv_margin:
                                        inv += 1
                        if inv > max_inv_pairs:
                            max_inv_pairs = inv
                if max_inv_pairs >= max(10, int(0.05 * total_pairs)):
                    return {
                        "status": "score_drift",
                        "reason_code": R.SCORE_DRIFT,
                        "load_s": median_load_s,
                        "eval_s": max_eval_s,
                        "detail": (
                            f"pairwise rank-inversion score drift across fresh shuffled passes "
                            f"(label={label!r}, inverted_pairs={max_inv_pairs}/{total_pairs}, "
                            f"max_drift={max_lbl_drift:.4f}): "
                            "predictions must be deterministic and independent of study order"
                        ),
                        "passes": len(pass_orders),
                        "invariance_max_diff": round(max(drift_box["max_drift"], max_lbl_drift), 6),
                    }
            if decision_threshold is not None:
                thr = float(decision_threshold)
                flips = 0
                nontrivial_flips = 0
                for tok in valid_tokens:
                    lo = min_preds[tok][label]
                    hi = max_preds[tok][label]
                    if lo < thr <= hi:
                        flips += 1
                        if (hi - lo) > ulp + 1e-9:
                            nontrivial_flips += 1
                iqr_span = (
                    _quantile(p0_sorted, 0.75) - _quantile(p0_sorted, 0.25)
                    if n_valid >= 8
                    else label_span
                )
                max_bidir_flips = 0
                for a in range(len(per_pass_preds)):
                    preds_a = per_pass_preds[a]
                    for b in range(a + 1, len(per_pass_preds)):
                        preds_b = per_pass_preds[b]
                        up_flips = 0
                        down_flips = 0
                        for tok in valid_tokens:
                            pa_d = preds_a.get(tok)
                            pb_d = preds_b.get(tok)
                            if pa_d is None or pb_d is None:
                                continue
                            va = pa_d[label]
                            vb = pb_d[label]
                            if va < thr <= vb:
                                up_flips += 1
                            elif vb < thr <= va:
                                down_flips += 1
                        bidir = min(up_flips, down_flips)
                        if bidir > max_bidir_flips:
                            max_bidir_flips = bidir
                max_allowed_flips = max(THRESHOLD_FLIP_MIN_COUNT, int(THRESHOLD_FLIP_MAX_FRAC * n_valid))
                # Require only >=2 opposing flips in both directions on a pass pair:
                # pass-global GPU/cuBLAS rounding bias is monotonic (bidir == 0), while
                # benign random 1-ULP FP16 jitter on well-spread outputs almost never
                # produces >=2 up AND >=2 down flips simultaneously, closing 1-ULP
                # causal online threshold-calibration attacks on 100-study rounds.
                bidir_limit = THRESHOLD_FLIP_MIN_COUNT
                if (
                    nontrivial_flips >= 2
                    or (min(label_span, iqr_span) <= 2.0 * ulp + 1e-9 and flips > max_allowed_flips)
                    or max_bidir_flips >= bidir_limit
                ):
                    return {
                        "status": "score_drift",
                        "reason_code": R.SCORE_DRIFT,
                        "load_s": median_load_s,
                        "eval_s": max_eval_s,
                        "detail": (
                            f"threshold-flip score drift across fresh shuffled passes "
                            f"(label={label!r}, threshold={thr:g}, flips={flips}/{n_valid}, "
                            f"nontrivial_flips={nontrivial_flips}, bidir_flips={max_bidir_flips}): "
                            "predictions must be deterministic and independent of study order"
                        ),
                        "passes": len(pass_orders),
                        "invariance_max_diff": round(max(drift_box["max_drift"], max_lbl_drift), 6),
                    }

    if shutdown_failures:
        return {
            "status": "infra_failed",
            "reason_code": R.SANDBOX_FAILED,
            "failure_phase": "shutdown",
            "shutdown_failed": True,
            "shutdown_failed_passes": sorted(shutdown_failed_passes),
            "detail": f"failed to shut down miner inference server cleanly: {'; '.join(shutdown_failures)[:500]}",
        }

    failed_items = sum(1 for v in pass0_preds.values() if v is None)
    result_out: dict[str, Any] = {
        "status": "completed",
        "mode": "coordinator",
        "load_s": median_load_s,
        "eval_s": max_eval_s,
        "per_pass_load_s": [round(x, 4) for x in per_pass_load_s],
        "per_pass_eval_s": [round(x, 4) for x in per_pass_eval_s],
        "items": len(paths),
        "passes": len(pass_orders),
        "fresh_sandboxes": len(resolved_targets),
        "invariance_max_diff": round(drift_box["max_drift"], 6),
        "failed_items": failed_items,
        "predictions": pass0_preds,
    }
    if obs_gpu:
        result_out["observed_gpu"] = obs_gpu
    return result_out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m radiant_sdk.coordinator")
    p.add_argument("--target-url", default="", help="Single miner sandbox base URL (legacy/local tests)")
    p.add_argument("--target-urls", default="", help="Comma-separated fresh miner sandbox URLs (1 per pass)")
    p.add_argument("--inputs", default="/inputs", help="Read-only directory containing <32hex>.png round images")
    p.add_argument("--labels", required=True, help="Comma-separated campaign labels")
    p.add_argument("--decimals", type=int, default=3)
    p.add_argument("--order-seed", default="")
    p.add_argument("--passes", type=int, default=DEFAULT_SHUFFLED_PASSES)
    p.add_argument("--eval-timeout", type=float, default=600.0)
    p.add_argument("--health-timeout", type=float, default=30.0)
    p.add_argument("--load-timeout", type=float, default=300.0)
    p.add_argument("--trigger-load", action="store_true")
    p.add_argument("--per-request-timeout", type=float, default=DEFAULT_PER_REQUEST_TIMEOUT_S)
    p.add_argument("--decision-threshold", type=float, default=None)
    p.add_argument("--no-shutdown", action="store_true")
    args = p.parse_args(argv)

    proto_token = os.environ.pop(_PROTO_TOKEN_ENV, "")
    single_token = os.environ.pop(_INFERENCE_TOKEN_ENV, "")
    raw_tokens = os.environ.pop(_INFERENCE_TOKENS_ENV, "")
    _setup_protocol_channel(proto_token)
    _proto_write(STARTED_MARKER)

    urls = [u.strip() for u in (args.target_urls or "").split(",") if u.strip()]
    if not urls and args.target_url.strip():
        urls = [args.target_url.strip()]

    tokens: list[str] = []
    if raw_tokens.strip():
        try:
            parsed_toks = json.loads(raw_tokens)
            if isinstance(parsed_toks, list):
                tokens = [str(t) for t in parsed_toks]
        except json.JSONDecodeError:
            tokens = [t.strip() for t in raw_tokens.split(",") if t.strip()]
    if not tokens:
        tokens = [single_token] * len(urls)
    if len(tokens) != len(urls):
        result: dict[str, Any] = {
            "status": "failed",
            "reason_code": R.SANDBOX_FAILED,
            "detail": f"target_urls ({len(urls)}) and auth tokens ({len(tokens)}) length mismatch",
        }
    else:
        expected_labels = tuple(lbl.strip() for lbl in args.labels.split(",") if lbl.strip())
        result = drive_inference_round(
            targets=list(zip(urls, tokens)),
            inputs_dir=Path(args.inputs),
            expected_labels=expected_labels,
            decimals=args.decimals,
            order_seed=args.order_seed,
            eval_timeout_s=args.eval_timeout,
            health_timeout_s=args.health_timeout,
            load_timeout_s=args.load_timeout,
            trigger_load=args.trigger_load,
            passes=args.passes,
            per_request_timeout_s=args.per_request_timeout,
            decision_threshold=args.decision_threshold,
            shutdown_after=not args.no_shutdown,
        )
    sys.stdout.flush()
    sys.stderr.flush()
    _proto_write(RESULT_PREFIX + json.dumps(result, sort_keys=True))
    os._exit(0 if result.get("status") == "completed" else 1)


if __name__ == "__main__":
    main()
