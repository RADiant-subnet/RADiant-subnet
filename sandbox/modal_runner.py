"""Isolated offline Modal Sandbox runner for round evaluation entries (R6).

Every round entry (leader and each challenger) gets its own fresh Modal Sandbox:
  - ``block_network=True``, ``secrets=[]``, ``include_oidc_identity_token=False``
  - Mounts ONLY the ephemeral label-free per-round Volume read-only at ``/inputs``
  - Active isolation probe (``--check-isolation``) verifies zero network/DNS/secrets
  - Unique per-sandbox ``--order-seed`` shuffles input evaluation order
  - External host-clock timing measures ``host_load_s`` and ``host_eval_s`` from
    outside the sandbox so miner code cannot fake its own speed or bypass timeouts
  - Round sandbox stdout/stderr is NEVER persisted or shown to miners; failures
    surface only as stable reason codes.
"""

from __future__ import annotations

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
from radiant_sdk.harness import HARNESS_PYTHON, LOADED_MARKER, RESULT_PREFIX, STARTED_MARKER, WORKER_PYTHON
from radiant_sdk.models.v2 import DEFAULT_INFERENCE_PORT, is_inference_base_class
from radiant_sdk.validate import eval_timeout_for, parse_result, start_sandbox

from . import submission_app_name
from .pricing import CURRENT_PRICING_VERSION, compute_cost_usd, normalize_observed_gpu

logger = logging.getLogger("radiant.sandbox")
POST_EOF_WAIT_S = 30.0
COORDINATOR_CPUS = 2.0
COORDINATOR_MEMORY_MIB = 2048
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
    # Per-item JSON: `"<32-char token>": {"<label>": 0.123, ...}, ` plus 2x safety margin.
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
    """Wait for ``sb.wait(raise_on_termination=False)`` up to ``timeout_s`` seconds.

    Returns ``(completed, error)`` where ``completed`` is False on timeout.
    """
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
    """Validate and bound sandbox-returned predictions on the host before returning or storing.

    Returns ``None`` if the outer map exceeds ``max_entries`` (forged/bloated payload).
    Each entry is narrowed strictly to ``labels`` with finite floats in ``[0, 1]`` or ``None``.
    """
    if len(raw_preds) > max_entries:
        return None
    cleaned: dict[str, dict[str, float] | None] = {}
    for k, v in raw_preds.items():
        if not isinstance(k, str) or not (1 <= len(k) <= 128):
            continue
        if v is None:
            cleaned[k] = None
            continue
        if not isinstance(v, dict):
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
    status: str  # 'scored' | 'failed' | 'infra_failed'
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
    """Build the lightweight CPU Modal image for the v2 round Coordinator Sandbox.

    Uses only Python 3.12 stdlib + ``numpy==2.2.6`` + ``radiant_sdk`` so the coordinator
    image builds once, caches globally on Modal, and cold-starts in ~1-2 seconds.
    """
    return (
        modal_mod.Image.debian_slim(python_version="3.12")
        .pip_install("numpy==2.2.6")
        .add_local_python_source("radiant_sdk")
    )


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


def _run_inference_round_entry(
    *,
    modal: Any,
    image_id: str,
    volume_name: str,
    gpu: str | None,
    cpus: int,
    manifest: dict[str, Any],
    total_megapixels: float,
    order_seed: str,
    resolved_mem_mib: int,
    pricing_version: str,
    expected_item_count: int | None,
    submission_id: int | None,
    app_name: str | None,
    gpu_wait_s: float,
    restart_after_s: float,
    modal_environment: str,
) -> SandboxEvalOutcome:
    """Run one v2 ``ChestXRayClassifierInference`` entry via a Miner Sandbox + CPU Coordinator Sandbox.

    Security architecture:
      - **Miner Sandbox:** ``block_network=True``, **NO ``/inputs`` volume**, exposes only
        ``encrypted_ports=[8000]`` guarded by a per-entry random 256-bit Bearer token.
      - **Coordinator CPU Sandbox:** the **only** sandbox with read-only ``/inputs`` access,
        ``outbound_domain_allowlist=[miner_tunnel_host]``, streams one base64 16-bit PNG at
        a time to ``POST /inference`` with hidden in-round duplicate invariance probes.
    """
    limits = manifest["limits"]
    harness_cfg = manifest["harness"]
    base_class = str((manifest.get("solution") or {}).get("base_class") or "")
    load_limit = float(limits["model_load_timeout_s"])
    eval_timeout_s = eval_timeout_for(limits, total_megapixels)

    miner_proto_token = secrets.token_hex(16)
    miner_prefix = f"{miner_proto_token} "
    miner_started_marker = miner_prefix + STARTED_MARKER
    miner_loaded_marker = miner_prefix + LOADED_MARKER
    miner_result_prefix = miner_prefix + RESULT_PREFIX

    coord_proto_token = secrets.token_hex(16)
    coord_prefix = f"{coord_proto_token} "
    coord_started_marker = coord_prefix + STARTED_MARKER
    coord_result_prefix = coord_prefix + RESULT_PREFIX

    infer_auth_token = secrets.token_hex(32)

    miner_cmd = [
        HARNESS_PYTHON, "-P", "-m", "radiant_sdk.harness", "serve",
        "--worker-python", WORKER_PYTHON,
        "--base-class", base_class,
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

    # Miner Sandbox: ZERO volumes mounted (/inputs does not exist), block_network=True,
    # encrypted_ports=[8000] authenticated by per-entry Bearer token.
    miner_kwargs = dict(
        app=app,
        image=image,
        gpu=gpu,
        cpu=(float(cpus), float(cpus)),
        memory=(resolved_mem_mib, resolved_mem_mib),
        block_network=True,
        encrypted_ports=[DEFAULT_INFERENCE_PORT],
        timeout=int(load_limit + eval_timeout_s + 180),
        env={
            "RADIANT_PROTO_TOKEN": miner_proto_token,
            "RADIANT_INFERENCE_TOKEN": infer_auth_token,
        },
        secrets=[],
        include_oidc_identity_token=False,
        workdir="/solution",
        tags=tags,
    )

    try:
        sb, miner_q, started = start_sandbox(
            _TrackedModal(modal),
            miner_cmd,
            miner_kwargs,
            gpu=gpu,
            wait_s=gpu_wait_s,
            restart_after_s=restart_after_s,
            started_marker=miner_started_marker,
        )
    except R.InfraUnavailable as exc:
        return _infra_fail(exc.code)

    coord_sb: Any = None
    max_result_bytes = _max_round_result_bytes(manifest, expected_item_count)
    miner_lines: list[str] = []
    miner_exit_code: int | None = 0
    miner_drain_done = threading.Event()
    miner_drain_state: dict[str, Any] = {"lines": [], "finished_at": None, "stream_error": None}

    try:
        # Phase 1: wait for Miner Sandbox load_model() -> LOADED_MARKER within load_limit.
        load_phase = _drain_protocol_queue(
            sb,
            miner_q,
            started_marker=miner_started_marker,
            result_prefix=miner_result_prefix,
            deadline=started + load_limit + 2.0,
            max_result_bytes=65_536,
            loaded_marker=miner_loaded_marker,
            stop_on_loaded=True,
        )
        miner_lines.extend(load_phase["lines"])
        loaded_at: float | None = load_phase["loaded_at"]

        if load_phase["stream_error"] is not None:
            logger.warning("miner sandbox stream error during load (gpu=%s): %s", gpu, load_phase["stream_error"])
            return _infra_fail(R.SANDBOX_FAILED)

        if loaded_at is None:
            finished_at = load_phase["finished_at"] or time.monotonic()
            wall_s = max(0.001, finished_at - started)
            rounded_wall_s = round(wall_s, 4)
            cost_usd = compute_cost_usd(
                gpu, rounded_wall_s, cpus=cpus, memory_mib=resolved_mem_mib, pricing_version=pricing_version,
            )
            reason = R.LOAD_TIMEOUT if load_phase["timed_out"] else R.LOAD_CRASH
            observed_gpu = gpu
            if miner_lines:
                try:
                    mres = parse_result("".join(miner_lines), prefix=miner_prefix)
                    observed_gpu = normalize_observed_gpu(mres.get("observed_gpu"), gpu)
                    reason = R.sanitize_sandbox_reason(mres.get("reason_code"), default=reason)
                except R.SolutionRejected as exc:
                    reason = exc.code
            return SandboxEvalOutcome(
                status="failed",
                reason_code=reason,
                gpu_requested=gpu,
                gpu_observed=observed_gpu,
                host_load_s=rounded_wall_s,
                host_eval_s=0.0,
                sandbox_wall_s=rounded_wall_s,
                cost_usd=cost_usd,
                predictions={},
                failed_items=0,
                cpus_requested=cpus,
                memory_mib_requested=resolved_mem_mib,
                pricing_version=pricing_version,
            )

        host_load_s = round(loaded_at - started, 4)
        if host_load_s > load_limit:
            wall_s = max(0.001, time.monotonic() - started)
            rounded_wall_s = round(wall_s, 4)
            cost_usd = compute_cost_usd(
                gpu, rounded_wall_s, cpus=cpus, memory_mib=resolved_mem_mib, pricing_version=pricing_version,
            )
            return SandboxEvalOutcome(
                status="failed",
                reason_code=R.LOAD_TIMEOUT,
                gpu_requested=gpu,
                gpu_observed=gpu,
                host_load_s=host_load_s,
                host_eval_s=0.0,
                sandbox_wall_s=rounded_wall_s,
                cost_usd=cost_usd,
                predictions={},
                failed_items=0,
                cpus_requested=cpus,
                memory_mib_requested=resolved_mem_mib,
                pricing_version=pricing_version,
            )

        # Phase 2: resolve encrypted TLS tunnel URL for Miner's /inference HTTP server.
        try:
            tunnels = sb.tunnels(timeout=COORDINATOR_TUNNEL_TIMEOUT_S)
            tunnel = tunnels[DEFAULT_INFERENCE_PORT]
            tunnel_url = str(getattr(tunnel, "url", "") or "").strip()
            tunnel_host = (urlparse(tunnel_url).hostname or "").strip()
            if not tunnel_url or not tunnel_host:
                raise RuntimeError("empty miner tunnel url or hostname")
        except Exception as exc:
            logger.warning("failed to resolve miner encrypted tunnel (gpu=%s): %s", gpu, exc)
            return _infra_fail(R.SANDBOX_START_FAILED)

        # Drain Miner Sandbox stdout in the background so it never blocks while serving /inference.
        eval_deadline = loaded_at + eval_timeout_s + 30.0

        def _bg_drain_miner() -> None:
            try:
                res = _drain_protocol_queue(
                    sb,
                    miner_q,
                    started_marker=miner_started_marker,
                    result_prefix=miner_result_prefix,
                    deadline=eval_deadline + 15.0,
                    max_result_bytes=65_536,
                )
                miner_drain_state.update(res)
            finally:
                miner_drain_done.set()

        miner_drain_thread = threading.Thread(target=_bg_drain_miner, daemon=True)
        miner_drain_thread.start()

        # Phase 3: start lightweight CPU Coordinator Sandbox — the ONLY sandbox with /inputs.
        coord_cmd = [
            "python", "-P", "-m", "radiant_sdk.coordinator",
            "--target-url", tunnel_url,
            "--inputs", "/inputs",
            "--labels", ",".join(manifest["labels"]),
            "--decimals", str(harness_cfg["prediction_decimals"]),
            "--order-seed", order_seed,
            "--eval-timeout", str(eval_timeout_s),
            "--per-request-timeout", str(min(120.0, max(10.0, eval_timeout_s))),
        ]
        coord_tags = dict(tags)
        coord_tags["purpose"] = "radiant-round-coordinator"
        coord_kwargs = dict(
            app=app,
            image=coord_image,
            gpu=None,
            cpu=(COORDINATOR_CPUS, COORDINATOR_CPUS),
            memory=(COORDINATOR_MEMORY_MIB, COORDINATOR_MEMORY_MIB),
            volumes={"/inputs": vol.read_only()},
            outbound_domain_allowlist=[tunnel_host],
            timeout=int(eval_timeout_s + 120),
            env={
                "RADIANT_PROTO_TOKEN": coord_proto_token,
                "RADIANT_INFERENCE_TOKEN": infer_auth_token,
            },
            secrets=[],
            include_oidc_identity_token=False,
            tags=coord_tags,
        )

        try:
            coord_sb, coord_q, _coord_started = start_sandbox(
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

        # Phase 4: read Coordinator's authenticated RADIANT_RESULT.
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

        # Allow Miner Sandbox to finish its /shutdown clean exit handshake.
        miner_drain_done.wait(timeout=min(POST_EOF_WAIT_S, 15.0))
        miner_lines.extend(miner_drain_state.get("lines") or [])
        m_done, m_wait_exc = _bounded_wait(sb, min(POST_EOF_WAIT_S, 15.0))
        if m_done and m_wait_exc is None and hasattr(sb, "returncode"):
            miner_exit_code = sb.returncode
        elif not m_done:
            miner_exit_code = None

        finished_at = coord_phase["finished_at"] or miner_drain_state.get("finished_at") or time.monotonic()
    finally:
        if coord_sb is not None:
            try:
                coord_sb.terminate()
            except Exception:
                pass
        try:
            sb.terminate()
        except Exception:
            pass

    if coord_phase["stream_error"] is not None or coord_wait_error is not None:
        logger.warning(
            "coordinator sandbox infra interruption (gpu=%s): %s",
            gpu,
            coord_phase["stream_error"] if coord_phase["stream_error"] is not None else coord_wait_error,
        )
        return _infra_fail(R.SANDBOX_FAILED)

    wall_s = max(0.001, finished_at - started)
    rounded_wall_s = round(wall_s, 4)
    host_eval_s = round(max(0.001, finished_at - loaded_at), 4)
    cost_usd = compute_cost_usd(
        gpu,
        rounded_wall_s,
        cpus=cpus,
        memory_mib=resolved_mem_mib,
        pricing_version=pricing_version,
    )

    # Best-effort parse of Miner's RADIANT_RESULT (observed_gpu + exact crash/timeout reason code).
    miner_result: dict[str, Any] = {}
    if miner_lines:
        try:
            miner_result = parse_result("".join(miner_lines), prefix=miner_prefix)
        except R.SolutionRejected:
            miner_result = {}
    observed_gpu = normalize_observed_gpu(miner_result.get("observed_gpu"), gpu)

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

    if miner_exit_code != 0:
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

    if not math.isfinite(host_eval_s) or host_eval_s <= 0:
        host_eval_s = max(0.001, rounded_wall_s)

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


def run_round_entry(
    *,
    image_id: str,
    volume_name: str,
    gpu: str | None,
    cpus: int,
    batch_size: int | None = None,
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
) -> SandboxEvalOutcome:
    """Run one contender's built Modal image against a read-only per-round Volume."""
    import modal

    limits = manifest["limits"]
    harness_cfg = manifest["harness"]
    max_mem_mib = int(manifest["hardware"]["max_memory_mib"])
    resolved_mem_mib = int(memory_mib) if memory_mib is not None else max_mem_mib
    pricing_version = str((manifest.get("scoring_rule") or {}).get("pricing_version") or CURRENT_PRICING_VERSION)

    base_class = str((manifest.get("solution") or {}).get("base_class") or "")
    if is_inference_base_class(base_class):
        return _run_inference_round_entry(
            modal=modal,
            image_id=image_id,
            volume_name=volume_name,
            gpu=gpu,
            cpus=cpus,
            manifest=manifest,
            total_megapixels=total_megapixels,
            order_seed=order_seed,
            resolved_mem_mib=resolved_mem_mib,
            pricing_version=pricing_version,
            expected_item_count=expected_item_count,
            submission_id=submission_id,
            app_name=app_name,
            gpu_wait_s=gpu_wait_s,
            restart_after_s=restart_after_s,
            modal_environment=modal_environment,
        )

    load_limit = float(limits["model_load_timeout_s"])
    eval_timeout_s = eval_timeout_for(limits, total_megapixels)

    token = secrets.token_hex(16)
    prefix = f"{token} "
    started_marker = prefix + STARTED_MARKER
    loaded_marker = prefix + LOADED_MARKER

    resolved_batch_size = int(batch_size) if batch_size is not None else 1
    cmd = [
        HARNESS_PYTHON, "-P", "-m", "radiant_sdk.harness", "run",
        "--worker-python", WORKER_PYTHON,
        "--inputs", "/inputs",
        "--labels", ",".join(manifest["labels"]),
        "--batch-size", str(resolved_batch_size),
        "--decimals", str(harness_cfg["prediction_decimals"]),
        "--load-timeout", str(load_limit),
        "--eval-timeout", str(eval_timeout_s),
        "--order-seed", order_seed,
        "--check-isolation",
    ]
    # Omit --device on GPU sandboxes (defaults to 'auto', which probes NVML/nvidia-smi
    # in the parent harness before STARTED_MARKER without importing torch, and stays
    # compatible with already-built Modal images from ongoing campaigns).
    if gpu is None:
        cmd += ["--device", "cpu"]

    env_name = modal_environment or None
    campaign_id = manifest.get("campaign_id")
    resolved_app_name = app_name
    if not resolved_app_name:
        if campaign_id and submission_id is not None:
            resolved_app_name = submission_app_name(str(campaign_id), submission_id, "eval")
        else:
            resolved_app_name = "radiant-round-eval"
    try:
        app = modal.App.lookup(resolved_app_name, create_if_missing=True, environment_name=env_name)
        image = modal.Image.from_id(image_id)
        vol = modal.Volume.from_name(volume_name, create_if_missing=False, version=2, environment_name=env_name)
    except Exception as exc:
        return SandboxEvalOutcome(
            status="infra_failed",
            reason_code=R.SANDBOX_START_FAILED,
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
        )

    tags: dict[str, str] = {"purpose": "radiant-round"}
    if campaign_id and _VALID_TAG_RE.fullmatch(str(campaign_id)):
        tags["campaign_id"] = str(campaign_id)
    if isinstance(submission_id, int) and not isinstance(submission_id, bool):
        tags["submission_id"] = str(submission_id)

    kwargs = dict(
        app=app,
        image=image,
        gpu=gpu,
        cpu=(float(cpus), float(cpus)),
        memory=(resolved_mem_mib, resolved_mem_mib),
        volumes={"/inputs": vol.read_only()},
        block_network=True,
        timeout=int(load_limit + eval_timeout_s + 120),
        env={"RADIANT_PROTO_TOKEN": token},
        secrets=[],
        include_oidc_identity_token=False,
        workdir="/solution",
        tags=tags,
    )

    try:
        sb, q, started = start_sandbox(
            _TrackedModal(modal),
            cmd,
            kwargs,
            gpu=gpu,
            wait_s=gpu_wait_s,
            restart_after_s=restart_after_s,
            started_marker=started_marker,
        )
    except R.InfraUnavailable as exc:
        return SandboxEvalOutcome(
            status="infra_failed",
            reason_code=exc.code,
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
        )

    lines: list[str] = []
    result_bytes = 0
    max_result_bytes = _max_round_result_bytes(manifest, expected_item_count)
    result_overflow = False
    loaded_at: float | None = None
    finished_at: float | None = None
    load_deadline = started + load_limit + 2.0
    total_deadline = started + load_limit + eval_timeout_s + 30.0
    eval_deadline = total_deadline
    timeout_reason: str | None = None
    stream_error: BaseException | None = None
    wait_infra_error: str | None = None
    exit_code: int | None = 0
    result_prefix = prefix + RESULT_PREFIX
    pending_line = ""
    discard_line = False
    max_line_buf = max(max_result_bytes, len(started_marker) + 64, len(loaded_marker) + 64)

    def _handle_round_line(text: str) -> None:
        nonlocal loaded_at, eval_deadline, result_bytes, result_overflow
        stripped = text.strip()
        if stripped == started_marker:
            return
        if stripped == loaded_marker:
            if loaded_at is None:
                loaded_at = time.monotonic()
                eval_deadline = min(total_deadline, loaded_at + eval_timeout_s + 15.0)
            return
        # Only retain protocol result lines; round stdout is NEVER shown to miners.
        if text.startswith(result_prefix):
            if len(lines) < MAX_ROUND_RESULT_LINES and (result_bytes + len(text)) <= max_result_bytes:
                lines.append(text)
                result_bytes += len(text)
            else:
                result_overflow = True

    try:
        while True:
            now = time.monotonic()
            active_deadline = eval_deadline if loaded_at is not None else load_deadline
            left = active_deadline - now
            if left <= 0:
                timeout_reason = R.LOAD_TIMEOUT if loaded_at is None else R.EVAL_TIMEOUT
                break
            try:
                chunk = q.get(timeout=left)
            except queue.Empty:
                timeout_reason = R.LOAD_TIMEOUT if loaded_at is None else R.EVAL_TIMEOUT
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
                    _handle_round_line(pending_line)
                    pending_line = ""
                finished_at = time.monotonic()
                break
            pos = 0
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
                    _handle_round_line(line)
                    if result_overflow:
                        break
                else:
                    tail = chunk[pos:]
                    if len(pending_line) + len(tail) > max_line_buf:
                        candidate = (pending_line + tail)[: len(result_prefix)]
                        if candidate.startswith(result_prefix):
                            result_overflow = True
                        else:
                            pending_line = ""
                            discard_line = True
                    else:
                        pending_line += tail
                    break
            if result_overflow:
                break
        if timeout_reason is None and stream_error is None and not result_overflow:
            completed, wait_exc = _bounded_wait(sb, POST_EOF_WAIT_S)
            if not completed:
                wait_infra_error = "sandbox wait timed out after stdout EOF"
            elif wait_exc is not None:
                wait_infra_error = f"{type(wait_exc).__name__}: {wait_exc}"
            else:
                finished_at = finished_at or time.monotonic()
                if hasattr(sb, "returncode"):
                    exit_code = sb.returncode
    finally:
        try:
            sb.terminate()
        except Exception:
            pass

    if stream_error is not None or wait_infra_error is not None:
        logger.warning(
            "round sandbox infra interruption (gpu=%s): %s",
            gpu,
            stream_error if stream_error is not None else wait_infra_error,
        )
        return SandboxEvalOutcome(
            status="infra_failed",
            reason_code=R.SANDBOX_FAILED,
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
        )

    wall_s = max(0.001, (finished_at or time.monotonic()) - started)
    rounded_wall_s = round(wall_s, 4)
    host_load_s = round((loaded_at - started), 4) if loaded_at is not None else rounded_wall_s
    host_eval_s = round(max(0.001, (finished_at or time.monotonic()) - loaded_at), 4) if loaded_at is not None else 0.0
    # Price from host-requested GPU/CPU/RAM and persisted rounded_wall_s so auditors reproduce cost_usd bit-for-bit.
    cost_usd = compute_cost_usd(
        gpu,
        rounded_wall_s,
        cpus=cpus,
        memory_mib=resolved_mem_mib,
        pricing_version=pricing_version,
    )

    if timeout_reason is not None or result_overflow:
        return SandboxEvalOutcome(
            status="failed",
            reason_code=R.BAD_OUTPUT if result_overflow else timeout_reason,
            gpu_requested=gpu,
            gpu_observed=gpu,
            host_load_s=host_load_s,
            host_eval_s=host_eval_s,
            sandbox_wall_s=rounded_wall_s,
            cost_usd=cost_usd,
            predictions={},
            failed_items=0,
            cpus_requested=cpus,
            memory_mib_requested=resolved_mem_mib,
        )

    try:
        result = parse_result("".join(lines), prefix=prefix)
    except R.SolutionRejected as exc:
        return SandboxEvalOutcome(
            status="failed",
            reason_code=exc.code,
            gpu_requested=gpu,
            gpu_observed=gpu,
            host_load_s=host_load_s,
            host_eval_s=host_eval_s,
            sandbox_wall_s=rounded_wall_s,
            cost_usd=cost_usd,
            predictions={},
            failed_items=0,
            cpus_requested=cpus,
            memory_mib_requested=resolved_mem_mib,
        )

    observed_gpu = normalize_observed_gpu(result.get("observed_gpu"), gpu)

    if result.get("status") != "completed":
        return SandboxEvalOutcome(
            status="failed",
            reason_code=R.sanitize_sandbox_reason(result.get("reason_code"), default=R.EVAL_CRASH),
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
        )

    if exit_code != 0:
        logger.warning(
            "round sandbox exited with non-zero/unavailable returncode=%r after completed marker (gpu=%s)",
            exit_code,
            gpu,
        )
        return SandboxEvalOutcome(
            status="failed",
            reason_code=R.SANDBOX_FAILED if exit_code is None else R.EVAL_CRASH,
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
        )

    if loaded_at is None or host_load_s > load_limit:
        return SandboxEvalOutcome(
            status="failed",
            reason_code=R.LOAD_TIMEOUT if loaded_at is not None else R.SANDBOX_FAILED,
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
        )

    raw_preds = result.get("predictions")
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
        )

    # Validate external host eval time is finite and positive (used for relative speed S_i).
    if not math.isfinite(host_eval_s) or host_eval_s <= 0:
        host_eval_s = max(0.001, rounded_wall_s)

    raw_failed = result.get("failed_items")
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
