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

from radiant_sdk import reasons as R
from radiant_sdk.harness import HARNESS_PYTHON, LOADED_MARKER, RESULT_PREFIX, STARTED_MARKER, WORKER_PYTHON
from radiant_sdk.validate import eval_timeout_for, parse_result, start_sandbox

from . import submission_app_name
from .pricing import CURRENT_PRICING_VERSION, compute_cost_usd, normalize_observed_gpu

logger = logging.getLogger("radiant.sandbox")
POST_EOF_WAIT_S = 30.0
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


def run_round_entry(
    *,
    image_id: str,
    volume_name: str,
    gpu: str | None,
    cpus: int,
    batch_size: int,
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
    load_limit = float(limits["model_load_timeout_s"])
    eval_timeout_s = eval_timeout_for(limits, total_megapixels)

    token = secrets.token_hex(16)
    prefix = f"{token} "
    started_marker = prefix + STARTED_MARKER
    loaded_marker = prefix + LOADED_MARKER

    cmd = [
        HARNESS_PYTHON, "-P", "-m", "radiant_sdk.harness", "run",
        "--worker-python", WORKER_PYTHON,
        "--inputs", "/inputs",
        "--labels", ",".join(manifest["labels"]),
        "--batch-size", str(batch_size),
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
