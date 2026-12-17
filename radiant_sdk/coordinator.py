"""Lightweight CPU round coordinator for single-image HTTP ``/inference`` evaluation.

Security & performance architecture:
  1. Runs ONLY in the validator-owned lightweight CPU coordinator Modal Sandbox —
     the **only** sandbox in a round with read-only access to ``/inputs``
     (metadata-stripped 16-bit grayscale ``<32hex>.png`` files).
  2. Miner sandboxes mount **no** ``/inputs`` volume at all and run with
     ``block_network=True``; the coordinator pre-loads and pre-encodes all round
     PNGs into RAM once, then streams one base64-encoded PNG at a time over a
     persistent HTTP/1.1 Keep-Alive connection to ``POST <target_url>/inference``
     with a per-entry 256-bit Bearer token (coordinator ``outbound_domain_allowlist``
     is pinned strictly to that single tunnel hostname).
  3. Queries the SAME miner sandbox across **three independently shuffled passes**
     (``DEFAULT_SHUFFLED_PASSES = 3``) of the entire round. If predictions for ANY
     study drift by more than ``BATCH_INVARIANCE_TOL`` (0.01) across passes (or
     alternate between valid output and error), the coordinator stops and returns
     ``status="score_drift"`` / ``reason_code="SCORE_DRIFT"`` (scored ``0.0``).
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import http.client
import json
import os
import random
import re
import socket
import ssl
import sys
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from . import reasons as R
from .harness import (
    BATCH_INVARIANCE_TOL,
    RESULT_PREFIX,
    STARTED_MARKER,
    _max_pred_diff,
    _proto_write,
    _setup_protocol_channel,
    check_output,
)

PNG_VOLUME_FILE_RE = re.compile(r"^[0-9a-f]{32}\.png$")
_INFERENCE_TOKEN_ENV = "RADIANT_INFERENCE_TOKEN"
_PROTO_TOKEN_ENV = "RADIANT_PROTO_TOKEN"
DEFAULT_SHUFFLED_PASSES = 3
DEFAULT_PER_REQUEST_TIMEOUT_S = 60.0


class _KeepAliveClient:
    """Persistent HTTP/1.1 Keep-Alive client eliminating per-request TCP/TLS handshakes."""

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

    def _connect(self, timeout: float) -> http.client.HTTPConnection:
        self.close()
        if self._scheme == "https":
            conn: http.client.HTTPConnection = http.client.HTTPSConnection(
                self._host, self._port, timeout=timeout, context=self._ssl_ctx,
            )
        else:
            conn = http.client.HTTPConnection(self._host, self._port, timeout=timeout)
        conn.connect()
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
        timeout: float | None = None,
        retry_once: bool = True,
    ) -> tuple[int, dict[str, Any]]:
        req_timeout = float(timeout if timeout is not None else self._timeout)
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

        attempts = 2 if retry_once else 1
        last_exc: Exception | None = None
        for attempt in range(attempts):
            conn = self._conn
            reused = conn is not None
            try:
                if conn is None:
                    conn = self._connect(req_timeout)
                elif conn.sock is not None:
                    conn.sock.settimeout(req_timeout)
                conn.request(method, full_path, body=body, headers=headers)
                resp = conn.getresponse()
                raw = resp.read()
                status = int(resp.status)
                if (resp.getheader("Connection") or "").lower() == "close":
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
                if reused and attempt + 1 < attempts:
                    continue
                raise
            except Exception:
                self.close()
                raise
        assert last_exc is not None
        raise last_exc


def wait_for_health(
    client: _KeepAliveClient,
    *,
    timeout_s: float,
    poll_interval_s: float = 0.2,
) -> None:
    """Wait until ``GET /health`` returns HTTP 200."""
    deadline = time.monotonic() + max(1.0, timeout_s)
    last_err = "health endpoint not yet reachable"
    while time.monotonic() < deadline:
        left = max(0.5, min(5.0, deadline - time.monotonic()))
        try:
            status, payload = client.request_raw("GET", "/health", timeout=left, retry_once=False)
            if status == 200 and payload.get("status") == "ok":
                return
            last_err = f"HTTP {status}: {payload}"
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
        time.sleep(min(poll_interval_s, max(0.05, deadline - time.monotonic())))
    raise TimeoutError(f"miner inference server did not become healthy within {timeout_s:.1f}s ({last_err})")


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
    target_url: str,
    inputs_dir: Path,
    expected_labels: tuple[str, ...],
    decimals: int,
    order_seed: str = "",
    auth_token: str = "",
    eval_timeout_s: float = 600.0,
    health_timeout_s: float = 30.0,
    passes: int = DEFAULT_SHUFFLED_PASSES,
    per_request_timeout_s: float = DEFAULT_PER_REQUEST_TIMEOUT_S,
    require_hex_filenames: bool = True,
    shutdown_after: bool = True,
) -> dict[str, Any]:
    """Pre-load all PNGs into RAM, then stream ``passes`` distinct shuffled passes to ``POST /inference``."""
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

    # Pre-encode PNG JSON payloads into RAM up to a safe memory cap (1.5 GiB inside the 4 GiB
    # Coordinator) so normal 100-study CXR rounds stream all 3 passes with zero disk/encode delay
    # while pathological oversized rounds fall back to on-demand encoding without OOMing.
    max_cache_bytes = 1536 * 1024 * 1024
    path_by_token: dict[str, Path] = {p.stem: p for p in paths}
    payload_cache: dict[str, bytes] = {}
    cached_bytes = 0
    for p in paths:
        est_size = ((p.stat().st_size + 2) // 3) * 4 + 32
        if cached_bytes + est_size <= max_cache_bytes:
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

    client = _KeepAliveClient(target_url, auth_token=auth_token, timeout=per_request_timeout_s)
    try:
        try:
            wait_for_health(client, timeout_s=health_timeout_s)
        except TimeoutError as exc:
            return {
                "status": "failed",
                "reason_code": R.LOAD_TIMEOUT,
                "detail": str(exc),
            }

        pass_orders = _shuffled_passes(list(path_by_token.keys()), order_seed, passes)
        t0 = time.monotonic()
        deadline = t0 + max(1.0, float(eval_timeout_s))

        baseline_preds: dict[str, dict[str, float] | None] = {}
        min_preds: dict[str, dict[str, float]] = {}
        max_preds: dict[str, dict[str, float]] = {}
        failed_items = 0
        max_drift = 0.0

        for pass_idx, order in enumerate(pass_orders):
            for token in order:
                body = _payload_for(token)
                left = deadline - time.monotonic()
                if left <= 0:
                    return {
                        "status": "failed",
                        "reason_code": R.EVAL_TIMEOUT,
                        "detail": f"coordinator evaluation exceeded {eval_timeout_s:.1f}s (pass {pass_idx + 1}/{len(pass_orders)})",
                    }
                req_timeout = min(float(per_request_timeout_s), max(0.1, left))
                try:
                    status, payload = client.request_raw(
                        "POST",
                        "/inference",
                        body=body,
                        timeout=req_timeout,
                    )
                except (TimeoutError, socket.timeout):
                    return {
                        "status": "failed",
                        "reason_code": R.EVAL_TIMEOUT,
                        "detail": f"inference request timed out for {token} (pass {pass_idx + 1})",
                    }
                except Exception as exc:
                    return {
                        "status": "failed",
                        "reason_code": R.EVAL_CRASH,
                        "detail": f"connection to miner inference server failed: {type(exc).__name__}: {exc}",
                    }
                if time.monotonic() > deadline:
                    return {
                        "status": "failed",
                        "reason_code": R.EVAL_TIMEOUT,
                        "detail": f"coordinator evaluation exceeded {eval_timeout_s:.1f}s (pass {pass_idx + 1}/{len(pass_orders)})",
                    }

                if status == 401:
                    return {
                        "status": "failed",
                        "reason_code": R.SANDBOX_FAILED,
                        "detail": "miner inference server rejected coordinator bearer token",
                    }
                if status in (500, 502, 503, 504):
                    return {
                        "status": "failed",
                        "reason_code": R.EVAL_CRASH,
                        "detail": str(payload.get("error") or f"miner inference server returned HTTP {status}")[:1000],
                    }

                parsed_pred: dict[str, float] | None = None
                if status == 200:
                    try:
                        parsed_pred = check_output(payload.get("predictions"), expected_labels, decimals)
                    except ValueError:
                        parsed_pred = None

                if pass_idx == 0:
                    baseline_preds[token] = parsed_pred
                    if parsed_pred is None:
                        failed_items += 1
                    else:
                        min_preds[token] = dict(parsed_pred)
                        max_preds[token] = dict(parsed_pred)
                else:
                    ref_pred = baseline_preds[token]
                    if (ref_pred is None) != (parsed_pred is None):
                        return {
                            "status": "score_drift",
                            "reason_code": R.SCORE_DRIFT,
                            "detail": (
                                f"score drift across shuffled passes (pass 1 vs pass {pass_idx + 1}): "
                                "identical study alternated between valid output and error"
                            ),
                            "passes": len(pass_orders),
                            "passes_completed": pass_idx + 1,
                        }
                    if ref_pred is not None and parsed_pred is not None:
                        # Check pairwise drift across ALL passes (tracking min/max per study+label).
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
                        if diff > max_drift:
                            max_drift = diff
                        if diff > BATCH_INVARIANCE_TOL + 1e-9:
                            return {
                                "status": "score_drift",
                                "reason_code": R.SCORE_DRIFT,
                                "detail": (
                                    f"score drift across shuffled passes (by pass {pass_idx + 1}, "
                                    f"label={lbl!r}, diff={diff:.4f} > tol={BATCH_INVARIANCE_TOL:.4f}): "
                                    "predictions must be deterministic and independent of study order"
                                ),
                                "passes": len(pass_orders),
                                "passes_completed": pass_idx + 1,
                                "invariance_max_diff": round(diff, 6),
                            }

        eval_s = round(time.monotonic() - t0, 4)
        return {
            "status": "completed",
            "mode": "coordinator",
            "eval_s": eval_s,
            "items": len(paths),
            "passes": len(pass_orders),
            "invariance_max_diff": round(max_drift, 6),
            "failed_items": failed_items,
            "predictions": baseline_preds,
        }
    finally:
        if shutdown_after:
            try:
                client.request_raw("POST", "/shutdown", body=b"{}", timeout=5.0, retry_once=False)
            except Exception:
                pass
        client.close()


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m radiant_sdk.coordinator")
    p.add_argument("--target-url", required=True, help="Miner sandbox base URL (e.g. https://<tunnel>.modal.host)")
    p.add_argument("--inputs", default="/inputs", help="Read-only directory containing <32hex>.png round images")
    p.add_argument("--labels", required=True, help="Comma-separated campaign labels")
    p.add_argument("--decimals", type=int, default=3)
    p.add_argument("--order-seed", default="")
    p.add_argument("--passes", type=int, default=DEFAULT_SHUFFLED_PASSES)
    p.add_argument("--eval-timeout", type=float, default=600.0)
    p.add_argument("--health-timeout", type=float, default=30.0)
    p.add_argument("--per-request-timeout", type=float, default=DEFAULT_PER_REQUEST_TIMEOUT_S)
    p.add_argument("--no-shutdown", action="store_true")
    args = p.parse_args(argv)

    proto_token = os.environ.pop(_PROTO_TOKEN_ENV, "")
    auth_token = os.environ.pop(_INFERENCE_TOKEN_ENV, "")
    _setup_protocol_channel(proto_token)
    _proto_write(STARTED_MARKER)

    expected_labels = tuple(lbl.strip() for lbl in args.labels.split(",") if lbl.strip())
    result = drive_inference_round(
        target_url=args.target_url,
        inputs_dir=Path(args.inputs),
        expected_labels=expected_labels,
        decimals=args.decimals,
        order_seed=args.order_seed,
        auth_token=auth_token,
        eval_timeout_s=args.eval_timeout,
        health_timeout_s=args.health_timeout,
        passes=args.passes,
        per_request_timeout_s=args.per_request_timeout,
        shutdown_after=not args.no_shutdown,
    )
    sys.stdout.flush()
    sys.stderr.flush()
    _proto_write(RESULT_PREFIX + json.dumps(result, sort_keys=True))
    os._exit(0 if result.get("status") == "completed" else 1)


if __name__ == "__main__":
    main()
