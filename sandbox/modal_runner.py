"""Isolated offline Modal Sandbox runner for round evaluation entries (R6 — Option B).

Every round entry runs as a clean paired multi-sandbox isolation boundary:
  1. **``passes`` Fresh Miner Sandboxes (default 3, parallel)** running the pure-stdlib
     root netns bridge (``/usr/local/bin/python -S -P /opt/radiant/radiant_sdk/bridge.py``):
     - ``outbound_cidr_allowlist=[]`` + worker ``CLONE_NEWUSER|CLONE_NEWNET`` empty Linux
       network namespace (blocking IPv4, IPv6, cloud metadata, and Modal's DNS ``172.21.0.1:53``)
     - ``secrets=[]``, ``include_oidc_identity_token=False``, and **ZERO mounted volumes**
       (never mounts ``/inputs``)
     - Exposes only ``encrypted_ports=[8000]`` guarded by a unique per-sandbox 256-bit Bearer
       token (``RADIANT_INFERENCE_TOKEN``) — **NO ``RADIANT_PROTO_TOKEN``**, **NO stdout
       result parsing**, **NO ``SIGSTOP``/``SIGCONT``**, **NO ``/dev/shm`` temp files**, and
       **NO timing or billing trust in the Miner Sandbox**
  2. **1 Lightweight CPU Coordinator Sandbox** (``radiant_sdk.coordinator``, clean validator image):
     - The **only** sandbox mounting ``/inputs`` (read-only metadata-free 16-bit ``<32hex>.png``)
     - ``outbound_cidr_allowlist=[]`` + ``outbound_domain_allowlist=[tunnel_host_0..2]``, ``secrets=[]``
     - Triggers ``POST /load`` and polls ``GET /health`` per sandbox in parallel, measuring
       ``host_load_s`` (median across passes) externally
     - Immediately begins streaming 3 independently shuffled 1-by-1 ``POST /inference`` passes
       upon each sandbox's ``/health`` 200 (zero idle gap), measuring ``host_eval_s``
       (``max(pass_0_eval_s, pass_1_eval_s, pass_2_eval_s)``) externally
     - Enforces raw, full-span, trimmed-span, robust clustered micro-band, and threshold-flip
       drift checks, returning ``status='score_drift'`` (``SCORE_DRIFT``, scored ``0.0``) on
       any stateful or order-dependent behavior
"""

from __future__ import annotations

import concurrent.futures
import json
import logging
import math
import queue
import re
import secrets
import threading
import time
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

from radiant_sdk import reasons as R
from radiant_sdk.bridge import STARTED_MARKER
from radiant_sdk.coordinator import DEFAULT_SHUFFLED_PASSES, STALLED_PROXY_MIN_ELAPSED_S
from radiant_sdk.harness import RESULT_PREFIX, WORKER_PYTHON
from radiant_sdk.models.v1 import DEFAULT_INFERENCE_PORT
from radiant_sdk.validate import HARNESS_REQUIREMENTS, SYSTEM_PYTHON, eval_timeout_for, parse_result, start_sandbox

from . import submission_app_name
from .pricing import CURRENT_PRICING_VERSION, compute_cost_usd, normalize_observed_gpu

logger = logging.getLogger("radiant.sandbox")
BRIDGE_SCRIPT = "/opt/radiant/radiant_sdk/bridge.py"
POST_EOF_WAIT_S = 30.0
COORDINATOR_CPUS = 2.0
COORDINATOR_MEMORY_MIB = 4096  # holds 100 pre-encoded 16-bit CXR JSON payloads in RAM with zero disk delay
COORDINATOR_TUNNEL_TIMEOUT_S = 30.0
MAX_ROUND_RESULT_LINES = 16
MAX_ROUND_RESULT_BYTES: int | None = None  # optional override; otherwise sized dynamically per campaign
_MIN_ROUND_RESULT_BYTES = 256_000
_HARD_MAX_ROUND_RESULT_BYTES = 32_000_000
_VALID_TAG_RE = re.compile(r"^[a-zA-Z0-9._-]{1,63}$")


def _max_round_result_bytes(manifest: dict[str, Any], expected_item_count: int | None) -> int:
    """Compute a tight per-round result byte cap sized to the campaign's items and labels."""
    if MAX_ROUND_RESULT_BYTES is not None:
        return MAX_ROUND_RESULT_BYTES
    n_items = (
        int(expected_item_count)
        if expected_item_count is not None
        else int((manifest.get("rounds") or {}).get("round_sample_size", 100))
    )
    labels = manifest.get("labels") or ()
    per_item = 64 + sum(len(str(lbl)) + 16 for lbl in labels)
    return max(_MIN_ROUND_RESULT_BYTES, min(_HARD_MAX_ROUND_RESULT_BYTES, 65_536 + max(1, n_items) * per_item * 2))


class _TrackedStdout:
    """Wrap sandbox stdout iteration to record stream read errors instead of masking them as EOF."""

    def __init__(self, inner: Any, state: dict[str, BaseException | None]) -> None:
        self._inner = inner
        self._state = state

    def __iter__(self):
        try:
            for chunk in self._inner:
                yield chunk
        except Exception as exc:
            self._state["error"] = exc
            raise


class _TrackedSandbox:
    """Sandbox proxy carrying per-sandbox stream-error state across ``start_sandbox``."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self._stream_state: dict[str, BaseException | None] = {"error": None}

    @property
    def stdout(self) -> _TrackedStdout:
        return _TrackedStdout(self._inner.stdout, self._stream_state)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class _TrackedSandboxNamespace:
    def __init__(self, inner_sandbox_cls: Any) -> None:
        self._inner = inner_sandbox_cls

    def create(self, *args: Any, **kwargs: Any) -> _TrackedSandbox:
        return _TrackedSandbox(self._inner.create(*args, **kwargs))

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class _TrackedModal:
    def __init__(self, inner_modal: Any) -> None:
        self._inner = inner_modal
        self.Sandbox = _TrackedSandboxNamespace(inner_modal.Sandbox)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def _bounded_wait(sb: Any, timeout_s: float) -> tuple[bool, BaseException | None]:
    """Wait for ``sb.wait(raise_on_termination=False)`` up to ``timeout_s`` seconds."""
    err_box: list[BaseException] = []

    def _run_wait() -> None:
        try:
            sb.wait(raise_on_termination=False)
        except BaseException as exc:
            err_box.append(exc)

    th = threading.Thread(target=_run_wait, daemon=True)
    th.start()
    th.join(max(0.0, timeout_s))
    if th.is_alive():
        return False, None
    return True, (err_box[0] if err_box else None)


def _poll_exit_code(sb: Any) -> int | None:
    """Best-effort non-blocking check for whether a Modal Sandbox has already exited."""
    if sb is None:
        return None
    poll_fn = getattr(sb, "poll", None)
    if callable(poll_fn):
        try:
            rc = poll_fn()
            if isinstance(rc, int) and not isinstance(rc, bool):
                return rc
        except Exception:
            pass
    raw_rc = getattr(sb, "returncode", None)
    if isinstance(raw_rc, int) and not isinstance(raw_rc, bool):
        return raw_rc
    return None


def _sanitize_predictions(
    raw_preds: dict[Any, Any],
    *,
    labels: tuple[str, ...],
    decimals: int,
    max_entries: int,
) -> dict[str, dict[str, float] | None] | None:
    """Validate and bound sandbox-returned predictions on the host before returning or storing."""
    if len(raw_preds) > max_entries:
        return None
    cleaned: dict[str, dict[str, float] | None] = {}
    for k, v in raw_preds.items():
        if not isinstance(k, str) or not (1 <= len(k) <= 128):
            continue
        if v is None or not isinstance(v, dict):
            cleaned[k] = None
            continue
        item: dict[str, float] = {}
        ok = True
        for lbl in labels:
            if lbl not in v:
                ok = False
                break
            val = v[lbl]
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                ok = False
                break
            try:
                fv = float(val)
            except OverflowError:
                ok = False
                break
            if not math.isfinite(fv) or not 0.0 <= fv <= 1.0:
                ok = False
                break
            item[lbl] = round(fv, decimals)
        cleaned[k] = item if ok else None
    return cleaned


@dataclass(frozen=True)
class SandboxEvalOutcome:
    status: str  # 'scored' | 'failed' | 'score_drift' | 'infra_failed'
    reason_code: str | None
    gpu_requested: str | None
    gpu_observed: str | None
    host_load_s: float
    host_eval_s: float
    sandbox_wall_s: float
    cost_usd: float
    predictions: dict[str, dict[str, float] | None]  # volume_token -> {label: prob} | None
    failed_items: int
    cpus_requested: int = 0
    memory_mib_requested: int = 0
    pricing_version: str = CURRENT_PRICING_VERSION


def build_coordinator_image(modal_mod: Any) -> Any:
    """Build the lightweight CPU Modal image for the round Coordinator Sandbox (stdlib + hash-pinned numpy + radiant_sdk)."""
    img = modal_mod.Image.debian_slim(python_version="3.12")
    if hasattr(img, "add_local_file") and hasattr(img, "run_commands"):
        return (
            img.add_local_file(str(HARNESS_REQUIREMENTS), "/tmp/harness-requirements.txt", copy=True)
            .run_commands(
                f"{SYSTEM_PYTHON} -m pip install --no-deps --require-hashes --only-binary=:all: --no-cache-dir "
                "-r /tmp/harness-requirements.txt && /bin/rm -f /tmp/harness-requirements.txt"
            )
            .add_local_python_source("radiant_sdk")
        )
    return img.pip_install("numpy==2.2.6").add_local_python_source("radiant_sdk")


def _drain_protocol_queue(
    sb: Any,
    q: queue.Queue,
    *,
    started_marker: str,
    result_prefix: str,
    deadline: float,
    max_result_bytes: int,
) -> dict[str, Any]:
    """Read bounded authenticated protocol lines from the Coordinator sandbox stdout queue."""
    lines: list[str] = []
    result_bytes = 0
    result_overflow = False
    finished_at: float | None = None
    stream_error: BaseException | None = None
    timed_out = False
    pending = ""
    discard_line = False
    max_non_result_line = max(4096, len(started_marker) + 16, len(result_prefix) + 16)

    def _handle_line(line: str) -> None:
        nonlocal result_bytes, result_overflow
        stripped = line.strip()
        if stripped == started_marker:
            return
        if line.startswith(result_prefix):
            if len(lines) < MAX_ROUND_RESULT_LINES and (result_bytes + len(line)) <= max_result_bytes:
                lines.append(line)
                result_bytes += len(line)
            else:
                result_overflow = True

    while True:
        left = deadline - time.monotonic()
        if left <= 0:
            timed_out = True
            break
        try:
            chunk = q.get(timeout=min(1.0, left))
        except queue.Empty:
            continue
        if isinstance(chunk, BaseException):
            stream_error = chunk
            break
        if chunk is None:
            if pending and not discard_line:
                _handle_line(pending)
            pending = ""
            discard_line = False
            finished_at = time.monotonic()
            break
        if discard_line:
            nl = chunk.find("\n")
            if nl == -1:
                continue
            discard_line = False
            chunk = chunk[nl + 1:]
            if not chunk:
                continue
        combined = pending + chunk
        parts = combined.split("\n")
        for complete in parts[:-1]:
            _handle_line(complete + "\n")
            if result_overflow:
                break
        if result_overflow:
            break
        rem = parts[-1]
        if rem.startswith(result_prefix) or result_prefix.startswith(rem):
            if len(rem) > max_result_bytes:
                result_overflow = True
                break
            pending = rem
        elif len(rem) > max_non_result_line:
            pending = ""
            discard_line = True
        else:
            pending = rem

    if stream_error is None:
        st_err = getattr(sb, "_stream_state", {}).get("error")
        if st_err is not None:
            stream_error = st_err
    return {
        "lines": lines,
        "result_overflow": result_overflow,
        "finished_at": finished_at,
        "stream_error": stream_error,
        "timed_out": timed_out,
    }


def _finite_nonneg(val: Any) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val) and float(val) >= 0.0:
        return float(val)
    return None


def run_round_entry(
    *,
    image_id: str,
    volume_name: str,
    gpu: str | None,
    cpus: int,
    manifest: dict[str, Any],
    total_megapixels: float,
    order_seed: str,
    memory_mib: int | None = None,
    expected_item_count: int | None = None,
    submission_id: int | None = None,
    gpu_wait_s: float = 900.0,
    restart_after_s: float = 120.0,
    app_name: str = "",
    modal_environment: str = "",
    passes: int = DEFAULT_SHUFFLED_PASSES,
) -> SandboxEvalOutcome:
    """Run one contender across ``passes`` fresh netns-bridged Miner Sandboxes driven by 1 CPU Coordinator."""
    import modal

    limits = manifest["limits"]
    harness_cfg = manifest["harness"]
    pricing_version = str((manifest.get("scoring_rule") or {}).get("pricing_version") or CURRENT_PRICING_VERSION)
    max_mem_mib = int((manifest.get("hardware") or {}).get("max_memory_mib", 4096))
    resolved_mem_mib = int(memory_mib) if memory_mib is not None else max_mem_mib
    n_passes = max(1, int(passes))

    load_limit = float(limits["model_load_timeout_s"])
    eval_timeout_s = eval_timeout_for(limits, total_megapixels)

    coord_proto_token = secrets.token_hex(16)
    coord_prefix = f"{coord_proto_token} "
    coord_started_marker = coord_prefix + STARTED_MARKER
    coord_result_prefix = coord_prefix + RESULT_PREFIX

    miner_cmd = [
        SYSTEM_PYTHON, "-S", "-P", BRIDGE_SCRIPT,
        "--worker-python", WORKER_PYTHON,
        "--host", "0.0.0.0",
        "--port", str(DEFAULT_INFERENCE_PORT),
        "--labels", ",".join(manifest["labels"]),
        "--decimals", str(harness_cfg["prediction_decimals"]),
        "--load-timeout", str(load_limit),
        "--eval-timeout", str(eval_timeout_s),
        "--require-netns",
    ]
    if gpu is None:
        miner_cmd += ["--device", "cpu"]

    env_name = modal_environment or None
    campaign_id = manifest.get("campaign_id")
    resolved_app_name = app_name
    if not resolved_app_name:
        if campaign_id and submission_id is not None:
            resolved_app_name = submission_app_name(str(campaign_id), submission_id, "eval")
        else:
            resolved_app_name = "radiant-round-eval"

    def _infra_fail(code: str) -> SandboxEvalOutcome:
        return SandboxEvalOutcome(
            status="infra_failed",
            reason_code=code,
            gpu_requested=gpu,
            gpu_observed=gpu,
            host_load_s=0.0,
            host_eval_s=0.0,
            sandbox_wall_s=0.0,
            cost_usd=0.0,
            predictions={},
            failed_items=0,
            cpus_requested=cpus,
            memory_mib_requested=resolved_mem_mib,
            pricing_version=pricing_version,
        )

    try:
        app = modal.App.lookup(resolved_app_name, create_if_missing=True, environment_name=env_name)
        image = modal.Image.from_id(image_id)
        vol = modal.Volume.from_name(volume_name, create_if_missing=False, version=2, environment_name=env_name)
        coord_image = build_coordinator_image(modal)
    except Exception:
        return _infra_fail(R.SANDBOX_START_FAILED)

    tags: dict[str, str] = {"purpose": "radiant-round"}
    if campaign_id and _VALID_TAG_RE.fullmatch(str(campaign_id)):
        tags["campaign_id"] = str(campaign_id)
    if isinstance(submission_id, int) and not isinstance(submission_id, bool):
        tags["submission_id"] = str(submission_id)

    # Launch `n_passes` fresh Miner Sandboxes in parallel (zero shared RAM, zero volumes,
    # zero timing/protocol trust — only the pure-stdlib root netns bridge + unique Bearer token).
    miner_slots: list[dict[str, Any]] = [
        {
            "pass_idx": pass_idx,
            "infer_auth_token": secrets.token_hex(32),
            "sb": None,
            "tunnel_url": "",
            "tunnel_host": "",
            "infra_error": None,
        }
        for pass_idx in range(n_passes)
    ]

    def _boot_miner_bridge(slot: dict[str, Any]) -> None:
        miner_kwargs = dict(
            app=app,
            image=image,
            gpu=gpu,
            cpu=(float(cpus), float(cpus)),
            memory=(resolved_mem_mib, resolved_mem_mib),
            outbound_cidr_allowlist=[],
            encrypted_ports=[DEFAULT_INFERENCE_PORT],
            timeout=int(gpu_wait_s + load_limit + eval_timeout_s + 300),
            env={"RADIANT_INFERENCE_TOKEN": slot["infer_auth_token"]},
            secrets=[],
            include_oidc_identity_token=False,
            workdir="/solution",
            tags={**tags, "pass": str(slot["pass_idx"] + 1)},
        )
        try:
            sb_k, _q_k, _started_k = start_sandbox(
                _TrackedModal(modal),
                miner_cmd,
                miner_kwargs,
                gpu=gpu,
                wait_s=gpu_wait_s,
                restart_after_s=restart_after_s,
                started_marker=STARTED_MARKER,
            )
        except R.InfraUnavailable as exc:
            slot["infra_error"] = exc.code
            return
        slot["sb"] = sb_k
        try:
            tunnels = sb_k.tunnels(timeout=COORDINATOR_TUNNEL_TIMEOUT_S)
            tunnel = tunnels[DEFAULT_INFERENCE_PORT]
            t_url = str(getattr(tunnel, "url", "") or "").strip()
            t_host = (urlparse(t_url).hostname or "").strip()
            if not t_url or not t_host:
                raise RuntimeError("empty miner tunnel url or hostname")
        except Exception as exc:
            logger.warning(
                "failed to resolve miner encrypted tunnel pass %d (gpu=%s): %s",
                slot["pass_idx"] + 1,
                gpu,
                exc,
            )
            slot["infra_error"] = R.SANDBOX_START_FAILED
            return
        slot["tunnel_url"] = t_url
        slot["tunnel_host"] = t_host

    coord_sb: Any = None
    max_result_bytes = _max_round_result_bytes(manifest, expected_item_count)
    coord_exit_code: int | None = None
    miner_poll_rcs: list[int | None] = []

    try:
        if n_passes == 1:
            _boot_miner_bridge(miner_slots[0])
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=n_passes) as boot_pool:
                futs = [boot_pool.submit(_boot_miner_bridge, s) for s in miner_slots]
                for fut in futs:
                    fut.result()

        for s in miner_slots:
            if s["infra_error"] is not None:
                return _infra_fail(s["infra_error"])

        tunnel_urls = [str(s["tunnel_url"]) for s in miner_slots]
        tunnel_hosts = list(dict.fromkeys(str(s["tunnel_host"]) for s in miner_slots))
        infer_auth_tokens = [str(s["infer_auth_token"]) for s in miner_slots]

        # Launch 1 clean CPU Coordinator Sandbox — the ONLY sandbox mounting /inputs and
        # the sole source of truth for load_s, eval_s, predictions, drift, and timeouts.
        coord_cmd = [
            "python", "-P", "-m", "radiant_sdk.coordinator",
            "--target-urls", ",".join(tunnel_urls),
            "--inputs", "/inputs",
            "--labels", ",".join(manifest["labels"]),
            "--decimals", str(harness_cfg["prediction_decimals"]),
            "--order-seed", order_seed,
            "--passes", str(n_passes),
            "--trigger-load",
            "--load-timeout", str(load_limit),
            "--eval-timeout", str(eval_timeout_s),
            # Cap strictly below Modal's tunnel proxy upstream timeout so a sleeping miner hits
            # EVAL_TIMEOUT (scored 0.0) before the edge proxy can return HTTP 504 (infra_failed).
            "--per-request-timeout", str(min(45.0, max(10.0, eval_timeout_s))),
        ]
        fbeta_threshold = ((manifest.get("scoring_rule") or {}).get("fbeta") or {}).get("threshold")
        if isinstance(fbeta_threshold, (int, float)) and not isinstance(fbeta_threshold, bool):
            coord_cmd.extend(["--decision-threshold", str(float(fbeta_threshold))])
        coord_tags = dict(tags)
        coord_tags["purpose"] = "radiant-round-coordinator"
        coord_kwargs = dict(
            app=app,
            image=coord_image,
            gpu=None,
            cpu=(COORDINATOR_CPUS, COORDINATOR_CPUS),
            memory=(COORDINATOR_MEMORY_MIB, COORDINATOR_MEMORY_MIB),
            volumes={"/inputs": vol.read_only()},
            outbound_cidr_allowlist=[],
            outbound_domain_allowlist=tunnel_hosts,
            timeout=int(load_limit + eval_timeout_s + COORDINATOR_TUNNEL_TIMEOUT_S + 180),
            env={
                "RADIANT_PROTO_TOKEN": coord_proto_token,
                "RADIANT_INFERENCE_TOKENS": json.dumps(infer_auth_tokens),
            },
            secrets=[],
            include_oidc_identity_token=False,
            tags=coord_tags,
        )

        try:
            coord_sb, coord_q, coord_started = start_sandbox(
                _TrackedModal(modal),
                coord_cmd,
                coord_kwargs,
                gpu=None,
                wait_s=min(gpu_wait_s, 180.0),
                restart_after_s=restart_after_s,
                started_marker=coord_started_marker,
            )
        except R.InfraUnavailable as exc:
            return _infra_fail(exc.code)

        outer_deadline = coord_started + load_limit + eval_timeout_s + COORDINATOR_TUNNEL_TIMEOUT_S + 120.0
        coord_phase = _drain_protocol_queue(
            coord_sb,
            coord_q,
            started_marker=coord_started_marker,
            result_prefix=coord_result_prefix,
            deadline=outer_deadline,
            max_result_bytes=max_result_bytes,
        )
        coord_wait_error: str | None = None
        if not coord_phase["timed_out"] and coord_phase["stream_error"] is None and not coord_phase["result_overflow"]:
            completed, wait_exc = _bounded_wait(coord_sb, POST_EOF_WAIT_S)
            if not completed:
                coord_wait_error = "coordinator sandbox wait timed out after stdout EOF"
            elif wait_exc is not None:
                coord_wait_error = f"{type(wait_exc).__name__}: {wait_exc}"
            elif hasattr(coord_sb, "returncode"):
                coord_exit_code = coord_sb.returncode
            else:
                coord_exit_code = 0

        # Snapshot non-blocking miner exit codes before finally: terminates sandboxes so
        # container-level OOM kills (exit 137) are attributed to miner failure, not infra_failed.
        miner_poll_rcs = [_poll_exit_code(s["sb"]) for s in miner_slots]
        finished_at = coord_phase["finished_at"] or time.monotonic()
    finally:
        if coord_sb is not None:
            try:
                coord_sb.terminate()
            except Exception:
                pass
        for s in miner_slots:
            if s["sb"] is not None:
                try:
                    s["sb"].terminate()
                except Exception:
                    pass

    if coord_phase["stream_error"] is not None or coord_wait_error is not None:
        logger.warning(
            "coordinator sandbox infra interruption (gpu=%s): %s",
            gpu,
            coord_phase["stream_error"] or coord_wait_error,
        )
        return _infra_fail(R.SANDBOX_FAILED)

    raw_coord_wall_s = max(0.001, finished_at - coord_started)

    if coord_phase["timed_out"] or coord_phase["result_overflow"]:
        reason = R.EVAL_TIMEOUT if coord_phase["timed_out"] else R.BAD_OUTPUT
        wall_s = round(raw_coord_wall_s, 4)
        return SandboxEvalOutcome(
            status="failed",
            reason_code=reason,
            gpu_requested=gpu,
            gpu_observed=gpu,
            host_load_s=0.0,
            host_eval_s=wall_s,
            sandbox_wall_s=wall_s,
            cost_usd=compute_cost_usd(
                gpu, wall_s, cpus=cpus, memory_mib=resolved_mem_mib, pricing_version=pricing_version,
            ),
            predictions={},
            failed_items=0,
            cpus_requested=cpus,
            memory_mib_requested=resolved_mem_mib,
            pricing_version=pricing_version,
        )

    try:
        coord_result = parse_result("".join(coord_phase["lines"]), prefix=coord_prefix)
    except R.SolutionRejected as exc:
        logger.warning("coordinator exited without valid RADIANT_RESULT (gpu=%s): %s", gpu, exc)
        return _infra_fail(R.SANDBOX_FAILED)

    observed_gpu = normalize_observed_gpu(coord_result.get("observed_gpu"), gpu)
    reported_load = _finite_nonneg(coord_result.get("load_s"))
    reported_eval = _finite_nonneg(coord_result.get("eval_s"))
    host_load_s = round(reported_load if reported_load is not None else 0.0, 4)
    host_eval_s = round(
        min(raw_coord_wall_s, max(0.001, reported_eval))
        if (reported_eval is not None and reported_eval > 0.0)
        else (0.0 if coord_result.get("failure_phase") == "load" else raw_coord_wall_s),
        4,
    )
    rounded_wall_s = round(max(0.001, host_load_s + host_eval_s), 4)
    cost_usd = compute_cost_usd(
        gpu,
        rounded_wall_s,
        cpus=cpus,
        memory_mib=resolved_mem_mib,
        pricing_version=pricing_version,
    )

    if coord_result.get("status") == "score_drift":
        return SandboxEvalOutcome(
            status="score_drift",
            reason_code=R.SCORE_DRIFT,
            gpu_requested=gpu,
            gpu_observed=observed_gpu,
            host_load_s=host_load_s,
            host_eval_s=host_eval_s,
            sandbox_wall_s=rounded_wall_s,
            cost_usd=cost_usd,
            predictions={},
            failed_items=0,
            cpus_requested=cpus,
            memory_mib_requested=resolved_mem_mib,
            pricing_version=pricing_version,
        )

    if coord_result.get("status") == "infra_failed":
        # Cross-check container-level miner crashes (e.g. OOM exit 137) and prolonged stalls
        # so a malicious miner cannot force infra_failed on demand to void a leader round.
        failure_phase = coord_result.get("failure_phase")
        crashed_rcs = [rc for rc in miner_poll_rcs if rc is not None and rc not in (0, -15, 143)]
        bridge_failed_reason = coord_result.get("bridge_failed_reason")
        if (
            isinstance(bridge_failed_reason, str)
            and bridge_failed_reason in R.SANDBOX_REASON_CODES
            and failure_phase != "shutdown"
        ):
            logger.warning(
                "bridge /shutdown confirmed worker failure (%s) during coordinator infra_failed; scoring failed (gpu=%s)",
                bridge_failed_reason,
                gpu,
            )
            return SandboxEvalOutcome(
                status="failed",
                reason_code=bridge_failed_reason,
                gpu_requested=gpu,
                gpu_observed=observed_gpu,
                host_load_s=host_load_s,
                host_eval_s=host_eval_s,
                sandbox_wall_s=rounded_wall_s,
                cost_usd=cost_usd,
                predictions={},
                failed_items=0,
                cpus_requested=cpus,
                memory_mib_requested=resolved_mem_mib,
                pricing_version=pricing_version,
            )
        if crashed_rcs and failure_phase != "shutdown":
            crash_reason = R.LOAD_CRASH if failure_phase == "load" else R.EVAL_CRASH
            logger.warning(
                "miner sandbox exited non-zero (%s) during coordinator infra_failed; scoring failed/%s (gpu=%s)",
                crashed_rcs,
                crash_reason,
                gpu,
            )
            return SandboxEvalOutcome(
                status="failed",
                reason_code=crash_reason,
                gpu_requested=gpu,
                gpu_observed=observed_gpu,
                host_load_s=host_load_s,
                host_eval_s=host_eval_s,
                sandbox_wall_s=rounded_wall_s,
                cost_usd=cost_usd,
                predictions={},
                failed_items=0,
                cpus_requested=cpus,
                memory_mib_requested=resolved_mem_mib,
                pricing_version=pricing_version,
            )
        req_elapsed_raw = coord_result.get("request_elapsed_s")
        req_elapsed_s = float(req_elapsed_raw) if isinstance(req_elapsed_raw, (int, float)) else 0.0
        stalled_pass = coord_result.get("stalled_pass")
        stalled_req_id = coord_result.get("stalled_request_id")
        shutdown_failed_passes = coord_result.get("shutdown_failed_passes") or []
        slow_requests = coord_result.get("slow_requests") if isinstance(coord_result.get("slow_requests"), dict) else {}
        confirmed_slow_req = (
            isinstance(stalled_req_id, str)
            and isinstance(slow_requests.get(stalled_req_id), (int, float))
            and not isinstance(slow_requests.get(stalled_req_id), bool)
            and float(slow_requests[stalled_req_id]) >= STALLED_PROXY_MIN_ELAPSED_S
        )
        if (
            failure_phase != "shutdown"
            and coord_result.get("http_status") in (504, None)
            and req_elapsed_s >= STALLED_PROXY_MIN_ELAPSED_S
            and (
                confirmed_slow_req
                or (
                    coord_result.get("shutdown_failed")
                    and (stalled_pass is None or stalled_pass in shutdown_failed_passes)
                )
            )
        ):
            logger.warning(
                "attributing prolonged stalled request (%.1fs, pass=%r) to miner EVAL_TIMEOUT (gpu=%s)",
                req_elapsed_s,
                stalled_pass,
                gpu,
            )
            return SandboxEvalOutcome(
                status="failed",
                reason_code=R.EVAL_TIMEOUT,
                gpu_requested=gpu,
                gpu_observed=observed_gpu,
                host_load_s=host_load_s,
                host_eval_s=host_eval_s,
                sandbox_wall_s=rounded_wall_s,
                cost_usd=cost_usd,
                predictions={},
                failed_items=0,
                cpus_requested=cpus,
                memory_mib_requested=resolved_mem_mib,
                pricing_version=pricing_version,
            )
        logger.warning(
            "coordinator reported infrastructure failure (gpu=%s): %s",
            gpu,
            coord_result.get("detail") or coord_result.get("reason_code"),
        )
        return _infra_fail(R.SANDBOX_FAILED)

    if coord_result.get("status") != "completed":
        default_reason = R.LOAD_CRASH if coord_result.get("failure_phase") == "load" else R.EVAL_CRASH
        coord_reason = R.sanitize_sandbox_reason(coord_result.get("reason_code"), default=default_reason)
        return SandboxEvalOutcome(
            status="failed",
            reason_code=coord_reason,
            gpu_requested=gpu,
            gpu_observed=observed_gpu,
            host_load_s=host_load_s,
            host_eval_s=host_eval_s,
            sandbox_wall_s=rounded_wall_s,
            cost_usd=cost_usd,
            predictions={},
            failed_items=0,
            cpus_requested=cpus,
            memory_mib_requested=resolved_mem_mib,
            pricing_version=pricing_version,
        )

    if coord_exit_code != 0:
        logger.warning(
            "coordinator sandbox exited with non-zero/missing returncode=%r despite completed result (gpu=%s)",
            coord_exit_code,
            gpu,
        )
        return _infra_fail(R.SANDBOX_FAILED)

    raw_preds = coord_result.get("predictions")
    labels = tuple(manifest["labels"])
    decimals = int(harness_cfg["prediction_decimals"])
    if expected_item_count is not None and expected_item_count > 0:
        sample_size = int(expected_item_count)
    else:
        rounds_cfg = manifest.get("rounds") or {}
        sampling_cfg = manifest.get("sampling") or {}
        sample_size = int(rounds_cfg.get("round_sample_size") or sampling_cfg.get("sample_size") or 100)
    max_entries = max(256, sample_size * 4)
    clean_preds = (
        _sanitize_predictions(raw_preds, labels=labels, decimals=decimals, max_entries=max_entries)
        if isinstance(raw_preds, dict)
        else None
    )
    if clean_preds is None:
        return SandboxEvalOutcome(
            status="failed",
            reason_code=R.BAD_OUTPUT,
            gpu_requested=gpu,
            gpu_observed=observed_gpu,
            host_load_s=host_load_s,
            host_eval_s=host_eval_s,
            sandbox_wall_s=rounded_wall_s,
            cost_usd=cost_usd,
            predictions={},
            failed_items=0,
            cpus_requested=cpus,
            memory_mib_requested=resolved_mem_mib,
            pricing_version=pricing_version,
        )

    raw_failed = coord_result.get("failed_items")
    failed_items = raw_failed if isinstance(raw_failed, int) and not isinstance(raw_failed, bool) else 0
    failed_items = max(0, min(failed_items, max_entries))

    return SandboxEvalOutcome(
        status="scored",
        reason_code=None,
        gpu_requested=gpu,
        gpu_observed=observed_gpu,
        host_load_s=host_load_s,
        host_eval_s=host_eval_s,
        sandbox_wall_s=rounded_wall_s,
        cost_usd=cost_usd,
        predictions=clean_preds,
        failed_items=failed_items,
        cpus_requested=cpus,
        memory_mib_requested=resolved_mem_mib,
        pricing_version=pricing_version,
    )
