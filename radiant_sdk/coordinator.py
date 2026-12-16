"""Lightweight CPU round coordinator for v2 single-image ``/inference`` evaluation.

Security boundary enforced by this module:
  1. Runs ONLY in the validator-owned lightweight CPU coordinator Modal Sandbox —
     the **only** sandbox in a v2 round with read-only access to ``/inputs``
     (stripped 16-bit grayscale ``<32hex>.png`` files).
  2. Miner sandboxes mount **no** ``/inputs`` volume at all and run with
     ``block_network=True``; the coordinator sends one base64-encoded PNG at a
     time to ``POST <target_url>/inference`` with a per-entry 256-bit Bearer
     token over Modal's encrypted TLS tunnel (``outbound_domain_allowlist`` on
     the coordinator is pinned strictly to that single tunnel hostname).
  3. Injects hidden duplicate real-study probes into the shuffled request stream
     (sent early and late as indistinguishable single-image requests) and fails
     the entry with ``BAD_OUTPUT`` if predictions on identical images drift by
     more than ``BATCH_INVARIANCE_TOL`` (closing online stateful/quantile drift
     and ``qualify``-vs-``run`` mode detection).
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from . import reasons as R
from .harness import (
    BATCH_INVARIANCE_TOL,
    RESULT_PREFIX,
    STARTED_MARKER,
    _max_pred_diff,
    _order_paths,
    _proto_write,
    _setup_protocol_channel,
    check_output,
)

PNG_VOLUME_FILE_RE = re.compile(r"^[0-9a-f]{32}\.png$")
_INFERENCE_TOKEN_ENV = "RADIANT_INFERENCE_TOKEN"
_PROTO_TOKEN_ENV = "RADIANT_PROTO_TOKEN"
DEFAULT_INVARIANCE_PROBES = 3
DEFAULT_PER_REQUEST_TIMEOUT_S = 60.0


def _http_json(
    method: str,
    url: str,
    *,
    body: dict[str, Any] | None = None,
    auth_token: str = "",
    timeout: float = 30.0,
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    if auth_token:
        headers["Authorization"] = f"Bearer {auth_token}"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            status = int(resp.status)
    except urllib.error.HTTPError as exc:
        raw = exc.read()
        status = int(exc.code)
    try:
        parsed = json.loads(raw.decode("utf-8")) if raw else {}
    except (UnicodeDecodeError, json.JSONDecodeError):
        parsed = {"error": raw.decode("utf-8", "replace")[:500]}
    if not isinstance(parsed, dict):
        parsed = {"error": f"non-object JSON response ({type(parsed).__name__})"}
    return status, parsed


def wait_for_health(
    base_url: str,
    *,
    timeout_s: float,
    poll_interval_s: float = 0.25,
) -> None:
    """Wait until ``GET <base_url>/health`` returns HTTP 200."""
    health_url = base_url.rstrip("/") + "/health"
    deadline = time.monotonic() + max(1.0, timeout_s)
    last_err = "health endpoint not yet reachable"
    while time.monotonic() < deadline:
        left = max(0.5, min(5.0, deadline - time.monotonic()))
        try:
            status, payload = _http_json("GET", health_url, timeout=left)
            if status == 200 and payload.get("status") == "ok":
                return
            last_err = f"HTTP {status}: {payload}"
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
        time.sleep(min(poll_interval_s, max(0.05, deadline - time.monotonic())))
    raise TimeoutError(f"miner inference server did not become healthy within {timeout_s:.1f}s ({last_err})")


def _schedule_requests_with_probes(
    paths: list[Path],
    order_seed: str,
    num_probes: int,
) -> list[tuple[Path, bool]]:
    """Return ``[(path, is_repeat_probe), ...]`` with hidden duplicate probes spaced across the stream."""
    ordered = _order_paths(paths, order_seed)
    n = len(ordered)
    if n == 0 or num_probes <= 0:
        return [(p, False) for p in ordered]

    k = min(num_probes, n)
    try:
        seed_val: int | str = int(order_seed, 16) ^ 0x5A5A5A5A if order_seed else 0
    except ValueError:
        seed_val = f"probes:{order_seed}"
    rng = random.Random(seed_val)

    # Pick k distinct probe indices from the first half so repeats land well after them in the second half.
    early_end = max(k, n // 2)
    probe_indices = sorted(rng.sample(range(early_end), k))
    schedule: list[tuple[Path, bool]] = [(p, False) for p in ordered]

    # Insert repeat copies into random positions in the back half of the stream.
    for p_idx in probe_indices:
        probe_path = ordered[p_idx]
        min_pos = min(len(schedule), max(p_idx + 2, len(schedule) // 2))
        insert_pos = rng.randint(min_pos, len(schedule))
        schedule.insert(insert_pos, (probe_path, True))
    return schedule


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
    invariance_probes: int = DEFAULT_INVARIANCE_PROBES,
    per_request_timeout_s: float = DEFAULT_PER_REQUEST_TIMEOUT_S,
    require_hex_filenames: bool = True,
    shutdown_after: bool = True,
) -> dict[str, Any]:
    """Iterate ``inputs_dir`` PNGs 1-by-1 against ``target_url/inference`` and return a harness-style result dict."""
    base_url = target_url.rstrip("/")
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

    try:
        wait_for_health(base_url, timeout_s=health_timeout_s)
    except TimeoutError as exc:
        return {
            "status": "failed",
            "reason_code": R.LOAD_TIMEOUT,
            "detail": str(exc),
        }

    schedule = _schedule_requests_with_probes(paths, order_seed, invariance_probes)
    infer_url = base_url + "/inference"
    t0 = time.monotonic()
    deadline = t0 + max(1.0, float(eval_timeout_s))

    predictions: dict[str, dict[str, float] | None] = {}
    probe_repeats: list[tuple[str, dict[str, float] | None]] = []
    failed_items = 0
    errors: list[str] = []

    try:
        for path, is_repeat in schedule:
            left = deadline - time.monotonic()
            if left <= 0:
                return {
                    "status": "failed",
                    "reason_code": R.EVAL_TIMEOUT,
                    "detail": f"coordinator evaluation exceeded {eval_timeout_s:.1f}s",
                }
            token = path.stem
            raw_png = path.read_bytes()
            image_b64 = base64.b64encode(raw_png).decode("ascii")
            req_timeout = min(float(per_request_timeout_s), max(1.0, left))
            try:
                status, payload = _http_json(
                    "POST",
                    infer_url,
                    body={"image_base64": image_b64},
                    auth_token=auth_token,
                    timeout=req_timeout,
                )
            except TimeoutError:
                return {
                    "status": "failed",
                    "reason_code": R.EVAL_TIMEOUT,
                    "detail": f"inference request timed out for {token}",
                }
            except urllib.error.URLError as exc:
                reason = getattr(exc, "reason", exc)
                if isinstance(reason, TimeoutError):
                    return {
                        "status": "failed",
                        "reason_code": R.EVAL_TIMEOUT,
                        "detail": f"inference request timed out for {token}: {reason}",
                    }
                return {
                    "status": "failed",
                    "reason_code": R.EVAL_CRASH,
                    "detail": f"connection to miner inference server failed: {exc}",
                }
            except Exception as exc:
                return {
                    "status": "failed",
                    "reason_code": R.EVAL_CRASH,
                    "detail": f"inference request failed: {type(exc).__name__}: {exc}",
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
                except ValueError as exc:
                    errors.append(f"{token}: {exc}")
                    parsed_pred = None
            else:
                errors.append(f"{token}: HTTP {status}: {payload.get('error', '')}")
                parsed_pred = None

            if is_repeat:
                probe_repeats.append((token, parsed_pred))
            else:
                predictions[token] = parsed_pred
                if parsed_pred is None:
                    failed_items += 1
    finally:
        if shutdown_after:
            try:
                _http_json("POST", base_url + "/shutdown", body={}, auth_token=auth_token, timeout=5.0)
            except Exception:
                pass

    # Verify hidden in-round repeat probes match within BATCH_INVARIANCE_TOL.
    max_diff = 0.0
    for token, repeat_pred in probe_repeats:
        first_pred = predictions.get(token)
        if (first_pred is None) != (repeat_pred is None):
            return {
                "status": "failed",
                "reason_code": R.BAD_OUTPUT,
                "detail": (
                    "in-round invariance check failed: repeat inference on an identical study "
                    "alternated between valid output and error (ensure deterministic stateless predict())"
                ),
            }
        if first_pred is not None and repeat_pred is not None:
            diff, lbl = _max_pred_diff(first_pred, repeat_pred, expected_labels)
            if diff > max_diff:
                max_diff = diff
            if diff > BATCH_INVARIANCE_TOL + 1e-9:
                return {
                    "status": "failed",
                    "reason_code": R.BAD_OUTPUT,
                    "detail": (
                        f"in-round invariance check failed (label={lbl!r}, diff={diff:.4f} > "
                        f"tol={BATCH_INVARIANCE_TOL:.4f}): predictions drifted across identical studies "
                        "(ensure model.eval(), deterministic inference, and no stateful cross-request adaptation)"
                    ),
                }

    eval_s = round(time.monotonic() - t0, 4)
    return {
        "status": "completed",
        "mode": "coordinator",
        "eval_s": eval_s,
        "items": len(paths),
        "probes": len(probe_repeats),
        "invariance_max_diff": round(max_diff, 6),
        "failed_items": failed_items,
        "predictions": predictions,
    }


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m radiant_sdk.coordinator")
    p.add_argument("--target-url", required=True, help="Miner sandbox base URL (e.g. https://<tunnel>.modal.host)")
    p.add_argument("--inputs", default="/inputs", help="Read-only directory containing <32hex>.png round images")
    p.add_argument("--labels", required=True, help="Comma-separated campaign labels")
    p.add_argument("--decimals", type=int, default=3)
    p.add_argument("--order-seed", default="")
    p.add_argument("--eval-timeout", type=float, default=600.0)
    p.add_argument("--health-timeout", type=float, default=30.0)
    p.add_argument("--invariance-probes", type=int, default=DEFAULT_INVARIANCE_PROBES)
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
        invariance_probes=args.invariance_probes,
        per_request_timeout_s=args.per_request_timeout,
        shutdown_after=not args.no_shutdown,
    )
    sys.stdout.flush()
    sys.stderr.flush()
    _proto_write(RESULT_PREFIX + json.dumps(result, sort_keys=True))
    os._exit(0 if result.get("status") == "completed" else 1)


if __name__ == "__main__":
    main()
