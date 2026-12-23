"""Isolated offline Modal Sandbox runner for round evaluation entries (R6).

Every round entry runs as a paired multi-sandbox isolation boundary:
  1. **``passes`` Fresh Miner Sandboxes (default 3, parallel)** (``radiant_sdk.harness serve``):
     - ``outbound_cidr_allowlist=[]`` + worker ``CLONE_NEWUSER|CLONE_NEWNET`` empty Linux netns,
       ``secrets=[]``, ``include_oidc_identity_token=False``
     - Mount **NO ``/inputs`` volume** — evaluation images never exist on disk or in RAM before request time
     - Each pass runs in its own **fresh** Miner Sandbox (zero shared RAM between passes, defeating
       both pixel-hash caching and causal online running-stat adaptation!)
     - Each exposes only ``encrypted_ports=[8000]`` guarded by a unique per-sandbox 256-bit Bearer token
     - Trusted parent harness (``/opt/radiant-venv``) measures exact per-pass worker ``predict()+map_to_labels()``
       duration (``infer_s``); the host scores ``max(pass_1_infer_s, pass_2_infer_s, pass_3_infer_s)``
       so Coordinator/HTTP/PNG transport never bottlenecks benchmarks AND caching can never fake a speedup.
  2. **1 Lightweight Coordinator CPU Sandbox** (``radiant_sdk.coordinator``):
     - Lightweight CPU-only sandbox — the **only** sandbox with read-only ``/inputs`` access (metadata-free
       16-bit grayscale ``<32hex>.png`` files)
     - ``outbound_domain_allowlist=[tunnel_host_0, tunnel_host_1, tunnel_host_2]``, ``secrets=[]``
     - Pre-encodes round PNGs once into a bounded 1.5 GiB RAM cache and concurrently streams **3 independently
       shuffled passes** over HTTP/1.1 Keep-Alive to the 3 fresh Miner Sandboxes; any pairwise drift > 0.01
       immediately halts all sandboxes and yields ``status='score_drift'`` (``SCORE_DRIFT``, scored ``0.0``).
"""

from __future__ import annotations

import concurrent.futures
import json
import logging
import math
import queue
import re
import secrets
import statistics
import threading
import time
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

from radiant_sdk import reasons as R
from radiant_sdk.coordinator import DEFAULT_SHUFFLED_PASSES, STALLED_PROXY_MIN_ELAPSED_S
from radiant_sdk.harness import HARNESS_PYTHON, LOADED_MARKER, RESULT_PREFIX, STARTED_MARKER, WORKER_PYTHON
from radiant_sdk.models.v1 import DEFAULT_INFERENCE_PORT
from radiant_sdk.validate import HARNESS_REQUIREMENTS, eval_timeout_for, parse_result, start_sandbox

from . import submission_app_name
from .pricing import CURRENT_PRICING_VERSION, compute_cost_usd, normalize_observed_gpu

logger = logging.getLogger("radiant.sandbox")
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
                "/usr/local/bin/python -m pip install --no-deps --require-hashes --only-binary=:all: --no-cache-dir "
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
    loaded_marker: str | None = None,
    stop_on_loaded: bool = False,
) -> dict[str, Any]:
    """Read bounded protocol lines from a sandbox stdout queue until EOF, deadline, overflow, or LOADED_MARKER."""
    lines: list[str] = []
    result_bytes = 0
    result_overflow = False
    loaded_at: float | None = None
    finished_at: float | None = None
    timed_out = False
    stream_error: BaseException | None = None
    pending_line = ""
    discard_line = False
    max_line_buf = max(
        max_result_bytes,
        len(started_marker) + 64,
        (len(loaded_marker) + 64) if loaded_marker else 0,
    )

    def _handle_line(text: str) -> bool:
        nonlocal loaded_at, result_bytes, result_overflow
        stripped = text.strip()
        if stripped == started_marker:
            return False
        if loaded_marker and stripped == loaded_marker:
            if loaded_at is None:
                loaded_at = time.monotonic()
            return stop_on_loaded
        if text.startswith(result_prefix):
            if len(lines) < MAX_ROUND_RESULT_LINES and (result_bytes + len(text)) <= max_result_bytes:
                lines.append(text)
                result_bytes += len(text)
            else:
                result_overflow = True
                return True
        return False

    while True:
        left = deadline - time.monotonic()
        if left <= 0:
            timed_out = True
            break
        try:
            chunk = q.get(timeout=left)
        except queue.Empty:
            timed_out = True
            break
        if isinstance(chunk, BaseException):
            stream_error = chunk
            break
        if chunk is None:
            stream_state = getattr(sb, "_stream_state", None)
            if isinstance(stream_state, dict) and stream_state.get("error") is not None:
                stream_error = stream_state["error"]
                break
            if pending_line:
                _handle_line(pending_line)
                pending_line = ""
            finished_at = time.monotonic()
            break
        pos = 0
        stop_now = False
        while pos < len(chunk):
            nl = chunk.find("\n", pos)
            if discard_line:
                if nl == -1:
                    break
                discard_line = False
                pos = nl + 1
                continue
            if nl != -1:
                line = pending_line + chunk[pos : nl + 1]
                pending_line = ""
                pos = nl + 1
                if _handle_line(line):
                    stop_now = True
                    break
            else:
                tail = chunk[pos:]
                if len(pending_line) + len(tail) > max_line_buf:
                    candidate = (pending_line + tail)[: len(result_prefix)]
                    if candidate.startswith(result_prefix):
                        result_overflow = True
                        stop_now = True
                    else:
                        pending_line = ""
                        discard_line = True
                else:
                    pending_line += tail
                break
        if stop_now or result_overflow:
            break

    return {
        "lines": lines,
        "result_overflow": result_overflow,
        "loaded_at": loaded_at,
        "finished_at": finished_at,
        "timed_out": timed_out,
        "stream_error": stream_error,
    }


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
    app_name: str | None = None,
    gpu_wait_s: float = 900.0,
    restart_after_s: float = 120.0,
    modal_environment: str = "",
    passes: int = DEFAULT_SHUFFLED_PASSES,
) -> SandboxEvalOutcome:
    """Run one contender's Miner Sandbox paired with a CPU Coordinator Sandbox across ``passes`` shuffled passes."""
    import modal

    limits = manifest["limits"]
    harness_cfg = manifest["harness"]
    max_mem_mib = int(manifest["hardware"]["max_memory_mib"])
    resolved_mem_mib = int(memory_mib) if memory_mib is not None else max_mem_mib
    pricing_version = str((manifest.get("scoring_rule") or {}).get("pricing_version") or CURRENT_PRICING_VERSION)
    n_passes = max(1, int(passes))
    load_limit = float(limits["model_load_timeout_s"])
    # Each fresh Miner Sandbox runs 1 shuffled pass concurrently, with transport margin.
    eval_timeout_s = eval_timeout_for(limits, total_megapixels)

    coord_proto_token = secrets.token_hex(16)
    coord_prefix = f"{coord_proto_token} "
    coord_started_marker = coord_prefix + STARTED_MARKER
    coord_result_prefix = coord_prefix + RESULT_PREFIX

    miner_cmd = [
        HARNESS_PYTHON, "-P", "-m", "radiant_sdk.harness", "serve",
        "--worker-python", WORKER_PYTHON,
        "--host", "0.0.0.0",
        "--port", str(DEFAULT_INFERENCE_PORT),
        "--labels", ",".join(manifest["labels"]),
        "--decimals", str(harness_cfg["prediction_decimals"]),
        "--load-timeout", str(load_limit),
        "--eval-timeout", str(eval_timeout_s),
        "--check-isolation",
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

    # Launch `n_passes` independent fresh Miner Sandboxes in parallel (zero shared RAM between passes).
    # Each mounts NO `/inputs` volume, enforces deny-all outbound network (`outbound_cidr_allowlist=[]`
    # + worker `CLONE_NEWUSER|CLONE_NEWNET` empty netns), and exposes `encrypted_ports=[8000]`
    # guarded by its own unique 256-bit Bearer token.
    miner_slots: list[dict[str, Any]] = []
    for pass_idx in range(n_passes):
        p_tok = secrets.token_hex(16)
        pfx = f"{p_tok} "
        miner_slots.append({
            "pass_idx": pass_idx,
            "proto_token": p_tok,
            "prefix": pfx,
            "started_marker": pfx + STARTED_MARKER,
            "loaded_marker": pfx + LOADED_MARKER,
            "result_prefix": pfx + RESULT_PREFIX,
            "infer_auth_token": secrets.token_hex(32),
            "sb": None,
            "q": None,
            "started": None,
            "loaded_at": None,
            "load_s": None,
            "tunnel_url": "",
            "tunnel_host": "",
            "lines": [],
            "drain_done": threading.Event(),
            "drain_lock": threading.Lock(),
            "drain_state": {"lines": [], "finished_at": None, "stream_error": None},
            "stream_error_snapshot": None,
            "eof_snapshot": False,
            "terminating": False,
            "exit_code": None,
            "wait_error": None,
            "wait_timed_out": False,
            "load_failure": None,
            "infra_error": None,
        })

    def _boot_and_load_miner(slot: dict[str, Any]) -> None:
        miner_kwargs = dict(
            app=app,
            image=image,
            gpu=gpu,
            cpu=(float(cpus), float(cpus)),
            memory=(resolved_mem_mib, resolved_mem_mib),
            outbound_cidr_allowlist=[],
            encrypted_ports=[DEFAULT_INFERENCE_PORT],
            # Include gpu_wait_s headroom so an early-scheduled miner sandbox does not hit its
            # container timeout or pre-first-request watchdog while sibling GPU sandboxes queue.
            timeout=int(gpu_wait_s + load_limit + eval_timeout_s + 300),
            env={
                "RADIANT_PROTO_TOKEN": slot["proto_token"],
                "RADIANT_INFERENCE_TOKEN": slot["infer_auth_token"],
                "RADIANT_STARTUP_WAIT_S": str(int(max(180.0, gpu_wait_s + 180.0))),
            },
            secrets=[],
            include_oidc_identity_token=False,
            workdir="/solution",
            tags={**tags, "pass": str(slot["pass_idx"] + 1)},
        )
        try:
            sb_k, q_k, started_k = start_sandbox(
                _TrackedModal(modal),
                miner_cmd,
                miner_kwargs,
                gpu=gpu,
                wait_s=gpu_wait_s,
                restart_after_s=restart_after_s,
                started_marker=slot["started_marker"],
            )
        except R.InfraUnavailable as exc:
            slot["infra_error"] = exc.code
            return
        slot["sb"] = sb_k
        slot["q"] = q_k
        slot["started"] = started_k

        # Phase 1: wait for load_model() -> LOADED_MARKER within load_limit.
        load_phase = _drain_protocol_queue(
            sb_k,
            q_k,
            started_marker=slot["started_marker"],
            result_prefix=slot["result_prefix"],
            deadline=started_k + load_limit + 2.0,
            max_result_bytes=65_536,
            loaded_marker=slot["loaded_marker"],
            stop_on_loaded=True,
        )
        slot["lines"].extend(load_phase["lines"])
        loaded_at_k: float | None = load_phase["loaded_at"]
        if load_phase["stream_error"] is not None:
            logger.warning("miner sandbox pass %d stream error during load (gpu=%s): %s", slot["pass_idx"] + 1, gpu, load_phase["stream_error"])
            slot["infra_error"] = R.SANDBOX_FAILED
            return

        if loaded_at_k is None:
            finished_at_k = load_phase["finished_at"] or time.monotonic()
            wall_s = round(max(0.001, finished_at_k - started_k), 4)
            reason = R.LOAD_TIMEOUT if load_phase["timed_out"] else R.LOAD_CRASH
            obs_gpu = gpu
            if slot["lines"]:
                try:
                    mres = parse_result("".join(slot["lines"]), prefix=slot["prefix"])
                    obs_gpu = normalize_observed_gpu(mres.get("observed_gpu"), gpu)
                    reason = R.sanitize_sandbox_reason(mres.get("reason_code"), default=reason)
                except R.SolutionRejected as exc:
                    reason = exc.code
            slot["load_failure"] = (reason, obs_gpu, wall_s, wall_s)
            return

        load_s_k = round(loaded_at_k - started_k, 4)
        if load_s_k > load_limit:
            wall_s = round(max(0.001, time.monotonic() - started_k), 4)
            slot["load_failure"] = (R.LOAD_TIMEOUT, gpu, load_s_k, wall_s)
            return

        slot["loaded_at"] = loaded_at_k
        slot["load_s"] = load_s_k

        # Phase 2: resolve encrypted TLS tunnel URL for this fresh Miner Sandbox.
        try:
            tunnels = sb_k.tunnels(timeout=COORDINATOR_TUNNEL_TIMEOUT_S)
            tunnel = tunnels[DEFAULT_INFERENCE_PORT]
            t_url = str(getattr(tunnel, "url", "") or "").strip()
            t_host = (urlparse(t_url).hostname or "").strip()
            if not t_url or not t_host:
                raise RuntimeError("empty miner tunnel url or hostname")
        except Exception as exc:
            logger.warning("failed to resolve miner encrypted tunnel pass %d (gpu=%s): %s", slot["pass_idx"] + 1, gpu, exc)
            # Drain any already-buffered result lines and check if the sandbox exited non-zero
            # after LOADED_MARKER. A miner-caused crash between load and tunnel readiness must
            # score 0.0 (failed), never infra_failed (which would void a leader round).
            post_phase = _drain_protocol_queue(
                sb_k,
                q_k,
                started_marker=slot["started_marker"],
                result_prefix=slot["result_prefix"],
                deadline=time.monotonic() + 0.25,
                max_result_bytes=65_536,
                loaded_marker=None,
                stop_on_loaded=False,
            )
            slot["lines"].extend(post_phase["lines"])
            mres_post: dict[str, Any] = {}
            if slot["lines"]:
                try:
                    mres_post = parse_result("".join(slot["lines"]), prefix=slot["prefix"])
                except R.SolutionRejected:
                    mres_post = {}
            poll_rc: int | None = None
            poll_fn = getattr(sb_k, "poll", None)
            if callable(poll_fn):
                try:
                    raw_poll = poll_fn()
                    if isinstance(raw_poll, int):
                        poll_rc = raw_poll
                except Exception:
                    poll_rc = None
            if poll_rc is None:
                raw_rc = getattr(sb_k, "returncode", None)
                if isinstance(raw_rc, int):
                    poll_rc = raw_rc
            if mres_post.get("status") == "failed" or (poll_rc is not None and poll_rc not in (0, -15, 143)):
                wall_s = round(max(0.001, time.monotonic() - started_k), 4)
                obs_gpu = normalize_observed_gpu(mres_post.get("observed_gpu"), gpu)
                reason = R.sanitize_sandbox_reason(mres_post.get("reason_code"), default=R.EVAL_CRASH)
                slot["load_failure"] = (reason, obs_gpu, load_s_k, wall_s)
                return
            slot["infra_error"] = R.SANDBOX_START_FAILED
            return
        slot["tunnel_url"] = t_url
        slot["tunnel_host"] = t_host

    coord_sb: Any = None
    max_result_bytes = _max_round_result_bytes(manifest, expected_item_count)
    coord_exit_code: int | None = None

    try:
        if n_passes == 1:
            _boot_and_load_miner(miner_slots[0])
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=n_passes) as boot_pool:
                futs = [boot_pool.submit(_boot_and_load_miner, s) for s in miner_slots]
                for fut in futs:
                    fut.result()

        # Check for miner load failures first, then infra failures.
        for s in miner_slots:
            if s["load_failure"] is not None:
                reason, obs_gpu, l_s, w_s = s["load_failure"]
                cost_usd = compute_cost_usd(
                    gpu, w_s, cpus=cpus, memory_mib=resolved_mem_mib, pricing_version=pricing_version,
                )
                return SandboxEvalOutcome(
                    status="failed",
                    reason_code=reason,
                    gpu_requested=gpu,
                    gpu_observed=obs_gpu,
                    host_load_s=l_s,
                    host_eval_s=0.0,
                    sandbox_wall_s=w_s,
                    cost_usd=cost_usd,
                    predictions={},
                    failed_items=0,
                    cpus_requested=cpus,
                    memory_mib_requested=resolved_mem_mib,
                    pricing_version=pricing_version,
                )
        for s in miner_slots:
            if s["infra_error"] is not None:
                return _infra_fail(s["infra_error"])

        host_load_s = round(statistics.median(float(s["load_s"]) for s in miner_slots), 4)
        tunnel_urls = [str(s["tunnel_url"]) for s in miner_slots]
        tunnel_hosts = list(dict.fromkeys(str(s["tunnel_host"]) for s in miner_slots))
        infer_auth_tokens = [str(s["infer_auth_token"]) for s in miner_slots]

        # Phase 3: start 1 lightweight CPU Coordinator Sandbox — the ONLY sandbox with /inputs.
        # Coordinator startup runs before the inference deadline starts so Modal cold-start
        # latency on the CPU Coordinator never eats into the miner's inference budget.
        coord_cmd = [
            "python", "-P", "-m", "radiant_sdk.coordinator",
            "--target-urls", ",".join(tunnel_urls),
            "--inputs", "/inputs",
            "--labels", ",".join(manifest["labels"]),
            "--decimals", str(harness_cfg["prediction_decimals"]),
            "--order-seed", order_seed,
            "--passes", str(n_passes),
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
            timeout=int(eval_timeout_s + COORDINATOR_TUNNEL_TIMEOUT_S + 180),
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

        # Allow headroom for Coordinator volume pre-encoding + 30s /health wait so honest miners
        # are never falsely killed by the host outer deadline before Coordinator eval finishes.
        eval_deadline = coord_started + eval_timeout_s + COORDINATOR_TUNNEL_TIMEOUT_S + 120.0

        for s in miner_slots:
            def _bg_drain(slot: dict[str, Any] = s) -> None:
                try:
                    res = _drain_protocol_queue(
                        slot["sb"],
                        slot["q"],
                        started_marker=slot["started_marker"],
                        result_prefix=slot["result_prefix"],
                        deadline=eval_deadline + 15.0,
                        max_result_bytes=65_536,
                    )
                    with slot["drain_lock"]:
                        slot["drain_state"].update(res)
                        if not slot["terminating"] and res.get("stream_error") is not None:
                            slot["stream_error_snapshot"] = res["stream_error"]
                finally:
                    slot["drain_done"].set()

            threading.Thread(target=_bg_drain, daemon=True).start()

        # Phase 4: read Coordinator's authenticated RADIANT_RESULT across all fresh shuffled passes.
        coord_phase = _drain_protocol_queue(
            coord_sb,
            coord_q,
            started_marker=coord_started_marker,
            result_prefix=coord_result_prefix,
            deadline=eval_deadline,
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

        confirmed_score_drift = False
        if (
            not coord_phase["timed_out"]
            and coord_phase["stream_error"] is None
            and not coord_phase["result_overflow"]
            and coord_wait_error is None
        ):
            try:
                early_coord = parse_result("".join(coord_phase["lines"]), prefix=coord_prefix)
                confirmed_score_drift = early_coord.get("status") == "score_drift"
            except R.SolutionRejected:
                confirmed_score_drift = False

        if confirmed_score_drift:
            # Confirmed SCORE_DRIFT: skip waiting on potentially hung miner sandboxes and
            # snapshot whatever lines already arrived before finally: terminates them.
            for s in miner_slots:
                with s["drain_lock"]:
                    s["lines"].extend(s["drain_state"].get("lines") or [])
        else:
            for s in miner_slots:
                s["drain_done"].wait(timeout=min(POST_EOF_WAIT_S, 15.0))
                m_done, m_wait_exc = _bounded_wait(s["sb"], min(POST_EOF_WAIT_S, 15.0))
                if m_done and m_wait_exc is None:
                    s["exit_code"] = getattr(s["sb"], "returncode", 0)
                    if not s["drain_done"].is_set():
                        # Process exited during _bounded_wait: let the stdout drain flush its
                        # final RADIANT_RESULT line so exit_code and parsed result match.
                        s["drain_done"].wait(timeout=min(POST_EOF_WAIT_S, 5.0))
                elif m_wait_exc is not None:
                    s["wait_error"] = f"{type(m_wait_exc).__name__}: {m_wait_exc}"
                    s["exit_code"] = None
                else:
                    s["wait_timed_out"] = True
                    s["exit_code"] = None
            # Snapshot lines, pre-termination stream errors, and true stdout EOF across all slots
            # after all miner waits finish and immediately before finally: terminates sandboxes.
            for s in miner_slots:
                with s["drain_lock"]:
                    s["lines"].extend(s["drain_state"].get("lines") or [])
                    s["stream_error_snapshot"] = s["drain_state"].get("stream_error")
                    s["eof_snapshot"] = (
                        s["drain_state"].get("finished_at") is not None
                        and not s["drain_state"].get("timed_out", False)
                        and s["drain_state"].get("stream_error") is None
                    )

        finished_at = coord_phase["finished_at"] or time.monotonic()
    finally:
        if coord_sb is not None:
            try:
                coord_sb.terminate()
            except Exception:
                pass
        for s in miner_slots:
            with s["drain_lock"]:
                s["terminating"] = True
                if s["stream_error_snapshot"] is None:
                    s["stream_error_snapshot"] = s["drain_state"].get("stream_error")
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

    if not confirmed_score_drift:
        miner_wait_error = next((s["wait_error"] for s in miner_slots if s["wait_error"] is not None), None)
        miner_stream_error = next(
            (s["stream_error_snapshot"] for s in miner_slots if s["stream_error_snapshot"] is not None),
            None,
        )
        if miner_wait_error is not None or miner_stream_error is not None:
            logger.warning(
                "round sandbox infra interruption (gpu=%s): %s",
                gpu,
                miner_wait_error or miner_stream_error,
            )
            return _infra_fail(R.SANDBOX_FAILED)

    # Best-effort parse of each fresh Miner Sandbox's trusted parent RADIANT_RESULT.
    miner_results: list[dict[str, Any]] = []
    per_pass_infer_s: list[float] = []
    observed_gpu = gpu
    for s in miner_slots:
        mres: dict[str, Any] = {}
        if s["lines"]:
            try:
                mres = parse_result("".join(s["lines"]), prefix=s["prefix"])
            except R.SolutionRejected:
                mres = {}
        miner_results.append(mres)
        if mres.get("observed_gpu"):
            observed_gpu = normalize_observed_gpu(mres.get("observed_gpu"), gpu)
        raw_inf = mres.get("infer_s")
        if (
            isinstance(raw_inf, (int, float))
            and not isinstance(raw_inf, bool)
            and math.isfinite(raw_inf)
            and float(raw_inf) > 0.0
        ):
            per_pass_infer_s.append(float(raw_inf))
    miner_result = next((m for m in miner_results if m.get("status") == "failed"), miner_results[0] if miner_results else {})

    # Pure single-pass miner benchmark timing:
    #   host_eval_s = max(pass_1_infer_s, pass_2_infer_s, pass_3_infer_s)
    # Using max() across independent fresh sandboxes excludes Modal HTTP/TLS/PNG transport overhead
    # while making caching speed cheats impossible (cannot discount Pass 1 via fast Passes 2-3).
    raw_host_eval_s = max(0.001, finished_at - coord_started)
    if per_pass_infer_s:
        single_pass_eval_s = min(raw_host_eval_s, max(0.001, max(per_pass_infer_s)))
    else:
        single_pass_eval_s = raw_host_eval_s

    host_eval_s = round(single_pass_eval_s, 4)
    rounded_wall_s = round(max(0.001, host_load_s + host_eval_s), 4)
    cost_usd = compute_cost_usd(
        gpu,
        rounded_wall_s,
        cpus=cpus,
        memory_mib=resolved_mem_mib,
        pricing_version=pricing_version,
    )

    known_nonzero = [s["exit_code"] for s in miner_slots if s["exit_code"] not in (0, None)]
    if known_nonzero:
        miner_exit_code = known_nonzero[0]
    elif any(s["exit_code"] is None for s in miner_slots):
        miner_exit_code = None
    else:
        miner_exit_code = 0

    if coord_phase["timed_out"] or coord_phase["result_overflow"]:
        return SandboxEvalOutcome(
            status="failed",
            reason_code=R.BAD_OUTPUT if coord_phase["result_overflow"] else R.EVAL_TIMEOUT,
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

    try:
        coord_result = parse_result("".join(coord_phase["lines"]), prefix=coord_prefix)
    except R.SolutionRejected as exc:
        return SandboxEvalOutcome(
            status="failed",
            reason_code=exc.code,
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
        if coord_result.get("failure_phase") != "shutdown":
            raw_failed_passes = coord_result.get("shutdown_failed_passes")
            if isinstance(raw_failed_passes, list):
                shutdown_failed_passes = {
                    int(p) for p in raw_failed_passes if isinstance(p, int) and not isinstance(p, bool)
                }
            else:
                shutdown_failed_passes = (
                    {int(s["pass_idx"]) for s in miner_slots}
                    if coord_result.get("shutdown_failed")
                    else set()
                )
            independent_crash_reason: str | None = None
            independent_crash_rc: int | None = None
            for slot, mres in zip(miner_slots, miner_results):
                m_status = mres.get("status")
                m_reason = mres.get("reason_code")
                slot_rc = slot["exit_code"]
                slot_shutdown_failed = int(slot["pass_idx"]) in shutdown_failed_passes
                watchdog_idle = mres.get("watchdog_idle")
                # If /shutdown could not be delivered to THIS slot during an infra outage
                # and the harness serve watchdog expired while idle (no in-flight request;
                # legacy harness images omit watchdog_idle), keep infra_failed rather than
                # penalizing an honest miner. An active-request timeout (watchdog_idle=False)
                # or any failure on a slot whose /shutdown succeeded is still penalized.
                if (
                    slot_shutdown_failed
                    and m_status == "failed"
                    and m_reason == R.EVAL_TIMEOUT
                    and watchdog_idle is not False
                ):
                    continue
                if m_status == "failed" or slot_rc not in (0, None):
                    independent_crash_reason = R.sanitize_sandbox_reason(m_reason, default=R.EVAL_CRASH)
                    independent_crash_rc = slot_rc
                    break
            # Defense-in-depth for P0-4: if the Coordinator hit a prolonged (>= 25s) HTTP 504 or
            # proxy drop on a specific pass AND either:
            #   (a) that exact slot failed /shutdown and remained wedged (exit_code is None), OR
            #   (b) that slot's trusted parent harness measured a single-request predict() duration
            #       >= 25s (closes precision-sleep attacks that finish right after a 30s proxy 504
            #       and still answer /shutdown cleanly),
            # attribute as EVAL_TIMEOUT so a malicious miner cannot force infra_failed / void_leader_infra.
            if independent_crash_reason is None:
                stalled_pass = coord_result.get("stalled_pass")
                stalled_req_id = coord_result.get("stalled_request_id")
                req_elapsed = coord_result.get("request_elapsed_s")
                http_status = coord_result.get("http_status")
                if (
                    isinstance(stalled_pass, int)
                    and not isinstance(stalled_pass, bool)
                    and isinstance(req_elapsed, (int, float))
                    and not isinstance(req_elapsed, bool)
                    and float(req_elapsed) >= STALLED_PROXY_MIN_ELAPSED_S
                    and http_status in (504, None)
                ):
                    for slot, mres in zip(miner_slots, miner_results):
                        if int(slot["pass_idx"]) != stalled_pass:
                            continue
                        is_wedged = (
                            stalled_pass in shutdown_failed_passes
                            and slot["exit_code"] is None
                            and mres.get("status") != "completed"
                        )
                        slow_reqs = mres.get("slow_requests")
                        raw_req_s = (
                            slow_reqs.get(stalled_req_id)
                            if (isinstance(slow_reqs, dict) and isinstance(stalled_req_id, str) and stalled_req_id)
                            else None
                        )
                        single_req_stalled = (
                            isinstance(raw_req_s, (int, float))
                            and not isinstance(raw_req_s, bool)
                            and math.isfinite(raw_req_s)
                            and float(raw_req_s) >= STALLED_PROXY_MIN_ELAPSED_S
                        )
                        if is_wedged or single_req_stalled:
                            independent_crash_reason = R.EVAL_TIMEOUT
                            independent_crash_rc = slot["exit_code"]
                            break
            if independent_crash_reason is not None:
                logger.warning(
                    "coordinator hit transport/proxy error caused by miner sandbox failure (gpu=%s, rc=%r, reason=%s): %s",
                    gpu,
                    independent_crash_rc,
                    independent_crash_reason,
                    coord_result.get("detail") or coord_result.get("reason_code"),
                )
                return SandboxEvalOutcome(
                    status="failed",
                    reason_code=independent_crash_reason,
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
        coord_reason = R.sanitize_sandbox_reason(coord_result.get("reason_code"), default=R.EVAL_CRASH)
        if coord_reason == R.EVAL_CRASH and miner_result.get("status") == "failed":
            coord_reason = R.sanitize_sandbox_reason(miner_result.get("reason_code"), default=R.EVAL_CRASH)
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

    if miner_exit_code != 0:
        # If the Coordinator already completed all passes cleanly (including HTTP 200 /shutdown)
        # and every missing exit code was caused by a Modal post-EOF wait() RPC timeout — i.e.,
        # stdout reached true EOF before termination (eof_snapshot is True, not a drain deadline
        # or post-terminate stream close) with no miner slot reporting a crash — treat as
        # infra_failed rather than falsely scoring 0.0. If stdout never reached EOF before
        # termination, the container hung inside the sandbox and scores 0.0 (failed).
        if (
            miner_exit_code is None
            and all(
                s["wait_timed_out"] and s["eof_snapshot"]
                for s in miner_slots
                if s["exit_code"] is None
            )
            and not any(m.get("status") == "failed" for m in miner_results)
        ):
            logger.warning(
                "miner sandbox wait timed out after clean coordinator completion (gpu=%s); treating as infra_failed",
                gpu,
            )
            return _infra_fail(R.SANDBOX_FAILED)
        logger.warning(
            "miner inference sandbox exited with non-zero/unavailable returncode=%r after coordinator completion (gpu=%s)",
            miner_exit_code,
            gpu,
        )
        return SandboxEvalOutcome(
            status="failed",
            reason_code=R.SANDBOX_FAILED if miner_exit_code is None else R.EVAL_CRASH,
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
