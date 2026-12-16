"""The validator-owned entrypoint that runs a solution inside the sandbox.

    python -m radiant_sdk.harness qualify --solution /solution --weights /weights \
        --labels tuberculosis,silicosis --batch-size 5 --load-timeout 60 --decimals 3

Modes:
    qualify  gate g8 and ``radiant-sdk validate``: no evaluation data. Runs
             per-run randomized synthetic uint16 X-ray-sized arrays, enforces
             5-way single-vs-batched prediction invariance, checks every
             output, and prints a report. Its whole log is shown to the miner.
    run      a round (R6): reads .npy uint16 images from --inputs and returns
             predictions only. Its log is never shown to the miner.

The last stdout line is ``RADIANT_RESULT <json>``. The clock for
``model_load_timeout`` starts before the solution's module is imported and
stops when ``load_model`` returns, so import-time work counts. Container
start and image pull happen before this process exists and never count.
The validator also times the sandbox from outside; the harness's own timings
are for the miner's report.
"""

from __future__ import annotations

import argparse
import ctypes
import importlib.util
import inspect
import json
import math
import os
import pwd
import secrets
import select
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

from . import reasons as R
from .models.v1 import ChestXRayClassifier
from .models.v2 import (
    DEFAULT_INFERENCE_PORT,
    INFERENCE_BASE_CLASS,
    V1_BASE_CLASS,
    ChestXRayClassifierInference,
    create_inference_http_server,
    is_inference_base_class,
)
from .png_codec import decode_png_b64_uint16, encode_uint16_png_b64

RESULT_PREFIX = "RADIANT_RESULT "
# Printed first, so the caller can tell "the container started" from "still waiting for a GPU".
STARTED_MARKER = "RADIANT_HARNESS_STARTED"
# Printed once import + load_model complete, so the host times loading externally.
LOADED_MARKER = "RADIANT_HARNESS_LOADED"
# Hermetic trusted parent venv and default miner worker Python inside Modal images.
# Miner wheels install into WORKER_PYTHON's site-packages and never touch HARNESS_VENV.
HARNESS_VENV = "/opt/radiant-venv"
HARNESS_PYTHON = f"{HARNESS_VENV}/bin/python"
WORKER_PYTHON = "/usr/local/bin/python"

_PROTO_OUT = None
_PROTO_PREFIX = ""
_PROTO_TOKEN_ENV = "RADIANT_PROTO_TOKEN"
_INFERENCE_TOKEN_ENV = "RADIANT_INFERENCE_TOKEN"
_FORBIDDEN_ENV = (
    "MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET", "MODAL_IDENTITY_TOKEN",
    "HF_TOKEN", "HF_PIN_TOKEN", "AWS_SECRET_ACCESS_KEY",
    "RADIANT_S3_SECRET_KEY", "RADIANT_DATABASE_URL",
    "DATAHIVE_API_KEY", "DATAHIVE_DEMO_API_KEY",
    "RADIANT_AUDIT_HMAC_SECRET", "RADIANT_SHUFFLE_SECRET",
    _INFERENCE_TOKEN_ENV,
)

# Public warmup set: sizes like real chest X-rays, including non-square and
# odd sizes, so a miner's resizing is exercised.
WARMUP_SHAPES = ((2500, 2048), (2048, 2048), (3000, 2500), (1760, 2140), (1024, 1024), (2836, 2336),
                 (2048, 1662), (2500, 3000))

# Maximum tolerated absolute probability delta for the same probe image across
# single-image inference, opposite-context batches, and repeat single inference.
# Accommodates legitimate GPU fp16/bf16 cuDNN jitter (~1e-3) while decisively
# rejecting batch z-scoring, quantile normalization, or forgotten model.eval().
BATCH_INVARIANCE_TOL = 0.01


def _synth_cxr_image(
    h: int,
    w: int,
    rng: np.random.Generator,
    *,
    exposure_scale: float = 1.0,
    exposure_bias: float = 0.0,
) -> np.ndarray:
    """Synthesize one chest-X-ray-like 2-D uint16 array with randomized geometry & intensity."""
    yy = np.arange(h, dtype=np.float32)[:, None]
    xx = np.arange(w, dtype=np.float32)[None, :]
    cx = np.float32(w * rng.uniform(0.47, 0.53))
    cy = np.float32(h * rng.uniform(0.47, 0.53))
    dx = (xx - cx) / np.float32(rng.uniform(0.40, 0.50) * w)
    dy = (yy - cy) / np.float32(rng.uniform(0.50, 0.60) * h)
    img = np.exp(-(dx * dx + dy * dy))
    img *= np.float32(rng.uniform(2100.0, 2600.0) * exposure_scale)
    img += np.float32(rng.uniform(750.0, 1050.0) * exposure_scale + exposure_bias)
    lx = (np.abs(xx - cx) - np.float32(rng.uniform(0.18, 0.22) * w)) / np.float32(rng.uniform(0.11, 0.15) * w)
    ly = (yy - np.float32(rng.uniform(0.42, 0.48) * h)) / np.float32(rng.uniform(0.26, 0.34) * h)
    lungs = np.exp(-(lx * lx + ly * ly))
    lungs *= np.float32(rng.uniform(1300.0, 1650.0) * exposure_scale)
    img -= lungs
    del lungs
    noise = rng.standard_normal((h, w), dtype=np.float32)
    noise *= np.float32(rng.uniform(45.0, 85.0))
    img += noise
    del noise
    np.clip(img, 0, 4095, out=img)
    return img.astype(np.uint16)


def _iter_warmup_images(
    n: int = len(WARMUP_SHAPES),
    seed: int | None = 20261127,
    *,
    jitter_shapes: bool = False,
):
    """Yield synthetic chest-X-ray-like uint16 arrays one at a time with minimal peak RAM.

    When ``seed is None``, draws fresh OS entropy via ``secrets`` so miners cannot
    fingerprint qualification fixtures.
    """
    actual_seed = int.from_bytes(secrets.token_bytes(16), "big") if seed is None else seed
    rng = np.random.default_rng(actual_seed)
    shapes = (WARMUP_SHAPES * (n // len(WARMUP_SHAPES) + 1))[:n]
    for h, w in shapes:
        if jitter_shapes:
            h = max(256, int(h + rng.integers(-64, 65)))
            w = max(256, int(w + rng.integers(-64, 65)))
        yield _synth_cxr_image(h, w, rng)


def warmup_images(n: int = len(WARMUP_SHAPES), seed: int = 20261127) -> list[np.ndarray]:
    """Synthetic chest-X-ray-like uint16 arrays: a bright mediastinum, darker lungs, noise."""
    return list(_iter_warmup_images(n=n, seed=seed))


def _proto_write(line: str) -> None:
    stream = _PROTO_OUT if _PROTO_OUT is not None else sys.stdout
    stream.write(_PROTO_PREFIX + line + "\n")
    stream.flush()


def _setup_protocol_channel(token: str) -> None:
    """Move protocol output onto a duplicated private fd and send miner stdout to stderr.

    Miner prints and C-level writes to fd 1 then land on stderr (captured in
    qualification logs) and can never forge a protocol line on stdout.
    """
    global _PROTO_OUT, _PROTO_PREFIX
    _PROTO_PREFIX = f"{token} " if token else ""
    try:
        saved_fd = os.dup(1)
        os.set_inheritable(saved_fd, False)
        os.dup2(2, 1)
        sys.stdout = sys.stderr
        _PROTO_OUT = os.fdopen(saved_fd, "w", buffering=1, encoding="utf-8")
    except OSError:
        _PROTO_OUT = sys.stdout


def _check_isolation() -> None:
    """Active isolation probe: verify offline sandbox has no secrets and no network egress."""
    import socket

    leaked = [k for k in _FORBIDDEN_ENV if os.getenv(k)]
    if leaked:
        print(f"isolation probe failed: credentials present in env ({', '.join(leaked)})", file=sys.stderr, flush=True)
        os._exit(2)
    for host, port, timeout, label in (
        ("1.1.1.1", 443, 2, "direct IPv4 egress"),
        ("2606:4700:4700::1111", 443, 2, "direct IPv6 egress"),
        ("169.254.169.254", 80, 1, "cloud metadata endpoint"),
    ):
        try:
            conn = socket.create_connection((host, port), timeout=timeout)
            conn.close()
            print(f"isolation probe failed: {label} reachable", file=sys.stderr, flush=True)
            os._exit(2)
        except OSError:
            pass
    try:
        socket.getaddrinfo("huggingface.co", 443)
        print("isolation probe failed: DNS egress reachable", file=sys.stderr, flush=True)
        os._exit(2)
    except OSError:
        pass


def emit(result: dict[str, Any]) -> None:
    sys.stdout.flush()
    sys.stderr.flush()
    _proto_write(RESULT_PREFIX + json.dumps(result, sort_keys=True))


def fail(code: str, detail: str, **extra: Any) -> None:
    safe_code = R.sanitize_sandbox_reason(code, default=R.SANDBOX_FAILED)
    emit({"status": "failed", "reason_code": safe_code, "detail": detail[-2000:], **extra})
    os._exit(1)


def import_solution(
    solution_dir: Path,
    *,
    base_class: str = "",
) -> type[ChestXRayClassifier] | type[ChestXRayClassifierInference]:
    sys.path.insert(0, str(solution_dir / "src"))
    sys.path.insert(0, str(solution_dir))
    spec = importlib.util.spec_from_file_location("radiant_solution_model", solution_dir / "model.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    if base_class == INFERENCE_BASE_CLASS:
        bases: tuple[type, ...] = (ChestXRayClassifierInference,)
        want_name = "ChestXRayClassifierInference"
    elif base_class == V1_BASE_CLASS:
        bases = (ChestXRayClassifier,)
        want_name = "ChestXRayClassifier"
    else:
        bases = (ChestXRayClassifierInference, ChestXRayClassifier)
        want_name = "ChestXRayClassifier or ChestXRayClassifierInference"
    found = [
        obj for obj in vars(module).values()
        if inspect.isclass(obj)
        and issubclass(obj, bases)
        and obj not in bases
        and obj.__module__ == module.__name__
    ]
    if len(found) != 1:
        raise LookupError(f"model.py must define exactly one {want_name} subclass, found {len(found)}")
    return found[0]


def check_output(mapped: Any, labels: tuple[str, ...], decimals: int) -> dict[str, float]:
    """Exactly the labels, each a finite float in [0, 1]; rounded. Raises ValueError otherwise."""
    if not isinstance(mapped, dict):
        raise ValueError(f"map_to_labels returned {type(mapped).__name__}, not dict")
    if set(mapped) != set(labels):
        missing, extra = sorted(set(labels) - set(mapped)), sorted(set(mapped) - set(labels))
        raise ValueError(f"labels differ: missing {missing}, unexpected {extra}")
    out = {}
    for k in labels:
        v = mapped[k]
        if isinstance(v, bool) or not isinstance(v, (int, float, np.floating, np.integer)):
            raise ValueError(f"{k}: {type(v).__name__} is not a number")
        f = float(v)
        if not math.isfinite(f) or not 0.0 <= f <= 1.0:
            raise ValueError(f"{k}: {f} is not a probability in [0, 1]")
        out[k] = round(f, decimals)
    return out


class _Watchdog:
    """Kills the process with a reason code if a phase overruns."""

    def __init__(self, seconds: float, code: str, detail: str) -> None:
        self._timer = threading.Timer(seconds, fail, args=(code, detail))
        self._timer.daemon = True

    def __enter__(self):
        self._timer.start()
        return self

    def __exit__(self, *exc):
        self._timer.cancel()


# Trusted OS-owned locations for NVIDIA driver libraries/utilities inside Linux/Modal containers.
# Never resolve via PATH (shutil.which) or anything under /usr/local/ (including /usr/local/nvidia):
# in Modal's debian_slim Python 3.12 image, default Python's sys.prefix is /usr/local, so miner
# pip wheels unpack .data/scripts/ into /usr/local/bin and .data/data/ into /usr/local/<relpath>.
# Keeping parent probes strictly under OS-owned /usr/lib, /lib, /usr/lib64, /usr/bin, and /bin
# guarantees zero overlap with miner wheel install destinations.
_TRUSTED_NVML_PATHS: tuple[str, ...] = (
    "/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1",
    "/usr/lib/aarch64-linux-gnu/libnvidia-ml.so.1",
    "/usr/lib64/libnvidia-ml.so.1",
    "/lib/x86_64-linux-gnu/libnvidia-ml.so.1",
    "/lib/aarch64-linux-gnu/libnvidia-ml.so.1",
)
_TRUSTED_NVIDIA_SMI_PATHS: tuple[str, ...] = (
    "/usr/bin/nvidia-smi",
    "/bin/nvidia-smi",
)
_TRUSTED_SYSTEM_PREFIXES: tuple[str, ...] = (
    "/usr/bin/",
    "/bin/",
    "/usr/lib/",
    "/usr/lib64/",
    "/lib/",
    "/lib64/",
)


def _resolve_trusted_path(candidates: tuple[str, ...], *, executable: bool = False) -> str | None:
    """Return the first existing candidate whose realpath stays inside trusted OS directories (never /usr/local/)."""
    for cand in candidates:
        if not os.path.isfile(cand):
            continue
        if executable and not os.access(cand, os.X_OK):
            continue
        real = os.path.realpath(cand)
        if real.startswith("/usr/local/"):
            continue
        if any(real.startswith(prefix) for prefix in _TRUSTED_SYSTEM_PREFIXES):
            return real
    return None


def _is_valid_gpu_selector(selector: str) -> bool:
    """Accept only non-negative decimal GPU indices or explicit GPU-/MIG- UUIDs."""
    return selector.isdigit() or selector.startswith(("GPU-", "MIG-"))


def _cuda_disabled_by_env() -> bool:
    """Return True when standard NVIDIA/CUDA env vars explicitly hide GPUs."""
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd is not None:
        # CUDA parses CUDA_VISIBLE_DEVICES left-to-right and stops at the first invalid/negative
        # token, so "", "-1", "-1,0", or "NoDevFiles" all expose zero CUDA devices.
        first = cvd.split(",", 1)[0].strip()
        if first == "" or first.startswith("-") or first.lower() in ("nodevfiles", "none", "void"):
            return True
    nvd = os.environ.get("NVIDIA_VISIBLE_DEVICES")
    if nvd is not None and nvd.strip().lower() in ("", "none", "void"):
        return True
    return False


def _selected_gpu_token() -> str | None:
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd is None:
        return None
    first = cvd.split(",", 1)[0].strip()
    return first or None


def _probe_gpu_nvml(selector: str | None = None) -> tuple[bool, str | None]:
    """Probe GPU presence and name via trusted system libnvidia-ml without importing torch or init'ing CUDA."""
    if selector is not None and not _is_valid_gpu_selector(selector):
        return False, None
    nvml_path = _resolve_trusted_path(_TRUSTED_NVML_PATHS)
    if not nvml_path:
        return False, None
    try:
        nvml = ctypes.CDLL(nvml_path)
    except OSError:
        return False, None
    init_fn = getattr(nvml, "nvmlInit_v2", None) or getattr(nvml, "nvmlInit", None)
    shutdown_fn = getattr(nvml, "nvmlShutdown", None)
    if init_fn is None:
        return False, None
    init_fn.argtypes = []
    init_fn.restype = ctypes.c_int
    try:
        if init_fn() != 0:
            return False, None
    except Exception:
        return False, None
    try:
        handle = ctypes.c_void_p()
        if selector is not None and selector.startswith(("GPU-", "MIG-")):
            get_uuid = getattr(nvml, "nvmlDeviceGetHandleByUUID", None)
            if get_uuid is None:
                return False, None
            get_uuid.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
            get_uuid.restype = ctypes.c_int
            if get_uuid(selector.encode("utf-8"), ctypes.byref(handle)) != 0:
                return False, None
        else:
            get_count = getattr(nvml, "nvmlDeviceGetCount_v2", None) or getattr(nvml, "nvmlDeviceGetCount", None)
            get_idx = (
                getattr(nvml, "nvmlDeviceGetHandleByIndex_v2", None)
                or getattr(nvml, "nvmlDeviceGetHandleByIndex", None)
            )
            if get_count is None or get_idx is None:
                return False, None
            get_count.argtypes = [ctypes.POINTER(ctypes.c_uint)]
            get_count.restype = ctypes.c_int
            count = ctypes.c_uint(0)
            if get_count(ctypes.byref(count)) != 0 or count.value == 0:
                return False, None
            idx = int(selector) if selector is not None else 0
            if idx >= count.value:
                return False, None
            get_idx.argtypes = [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)]
            get_idx.restype = ctypes.c_int
            if get_idx(ctypes.c_uint(idx), ctypes.byref(handle)) != 0:
                return False, None
        get_name = getattr(nvml, "nvmlDeviceGetName", None)
        if get_name is None:
            return True, None
        get_name.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint]
        get_name.restype = ctypes.c_int
        buf = ctypes.create_string_buffer(256)
        if get_name(handle, buf, len(buf)) != 0:
            return True, None
        name = buf.value.decode("utf-8", errors="replace").strip()
        return True, (name or None)
    except Exception:
        return False, None
    finally:
        if shutdown_fn is not None:
            try:
                shutdown_fn.argtypes = []
                shutdown_fn.restype = ctypes.c_int
                shutdown_fn()
            except Exception:
                pass


def _probe_gpu_smi(selector: str | None = None) -> tuple[bool, str | None]:
    """Fallback GPU probe via trusted OS nvidia-smi binary without PATH lookup, torch, or CUDA context."""
    if selector is not None and not _is_valid_gpu_selector(selector):
        return False, None
    smi = _resolve_trusted_path(_TRUSTED_NVIDIA_SMI_PATHS, executable=True)
    if not smi:
        return False, None
    cmd = [smi, "--query-gpu=name", "--format=csv,noheader"]
    if selector is not None:
        cmd += ["-i", selector]
    probe_env = {"PATH": "/usr/bin:/bin"}
    if "NVIDIA_VISIBLE_DEVICES" in os.environ:
        probe_env["NVIDIA_VISIBLE_DEVICES"] = os.environ["NVIDIA_VISIBLE_DEVICES"]
    run_kwargs: dict[str, Any] = {
        "capture_output": True,
        "text": True,
        "timeout": 5.0,
        "check": False,
        "close_fds": True,
        "env": probe_env,
    }
    unpriv = _unprivileged_worker_ids()
    if unpriv is not None:
        uid, gid = unpriv
        run_kwargs["user"] = uid
        run_kwargs["group"] = gid
        run_kwargs["extra_groups"] = []
    try:
        proc = subprocess.run(cmd, **run_kwargs)
    except (OSError, subprocess.SubprocessError):
        return False, None
    if proc.returncode != 0:
        return False, None
    for line in proc.stdout.splitlines():
        name = line.strip()
        if name:
            return True, name
    return False, None


def _probe_gpu() -> tuple[bool, str | None]:
    """Return (gpu_available, observed_gpu_name) via trusted NVML / nvidia-smi."""
    if _cuda_disabled_by_env():
        return False, None
    selector = _selected_gpu_token()
    if selector is not None and not _is_valid_gpu_selector(selector):
        return False, None
    found, name = _probe_gpu_nvml(selector)
    if found:
        if name:
            return True, name
        _, smi_name = _probe_gpu_smi(selector)
        return True, smi_name
    return _probe_gpu_smi(selector)


def _device_info(device: str = "auto") -> tuple[str, str | None]:
    """Resolve ('cuda'|'cpu', observed_gpu) without importing torch."""
    if device == "cpu":
        return "cpu", None
    found, name = _probe_gpu()
    if device == "cuda":
        return "cuda", name
    if found:
        return "cuda", name
    return "cpu", None


def _device() -> str:
    return _device_info()[0]


def load(args) -> tuple[ChestXRayClassifier, dict[str, float]]:
    labels = tuple(args.labels.split(","))
    t0 = time.monotonic()
    with _Watchdog(args.load_timeout, R.LOAD_TIMEOUT, f"import + load_model exceeded {args.load_timeout}s"):
        try:
            cls = import_solution(Path(args.solution))
        except Exception:
            fail(R.IMPORT_FAILED, traceback.format_exc())
        cls.labels = labels
        try:
            model = cls()
        except Exception:
            fail(R.INIT_FAILED, traceback.format_exc())
        t_import = time.monotonic() - t0
        device, observed_gpu = _device_info(getattr(args, "device", "auto"))
        try:
            model.load_model(Path(args.weights), device)
        except Exception:
            fail(R.LOAD_CRASH, traceback.format_exc())
    out: dict[str, Any] = {"import_s": round(t_import, 3), "load_total_s": round(time.monotonic() - t0, 3),
                           "device": device, "load_timeout_s": args.load_timeout}
    if observed_gpu:
        out["observed_gpu"] = observed_gpu
    return model, out


def evaluate(model: ChestXRayClassifier, images: list[np.ndarray], batch_size: int, decimals: int,
             timeout: float, *, labels: tuple[str, ...] | None = None) -> tuple[list[dict[str, float] | None], list[str], float]:
    """Batched predictions; a bad output fails that item only. Returns (preds, errors, seconds)."""
    expected_labels = tuple(model.labels) if labels is None else tuple(labels)
    preds: list[dict[str, float] | None] = []
    errors: list[str] = []
    t0 = time.monotonic()
    with _Watchdog(timeout, R.EVAL_TIMEOUT, f"evaluation exceeded {timeout}s"):
        for i in range(0, len(images), batch_size):
            chunk = images[i:i + batch_size]
            try:
                raw = model.run_batched_evaluation(list(chunk))
                if not isinstance(raw, (list, tuple)) or len(raw) != len(chunk):
                    raise ValueError(f"run_batched_evaluation returned {len(raw) if hasattr(raw, '__len__') else '?'} "
                                     f"outputs for {len(chunk)} images")
            except Exception:
                fail(R.EVAL_CRASH, traceback.format_exc())
            for j, r in enumerate(raw):
                try:
                    preds.append(check_output(model.map_to_labels(r), expected_labels, decimals))
                except Exception as exc:
                    preds.append(None)
                    errors.append(f"item {i + j}: {exc}")
    return preds, errors, time.monotonic() - t0


# ── isolated worker subprocess (keeps untrusted model.py away from _PROTO_OUT) ──


class _IpcReader:
    """Line-delimited JSON reader over a non-buffered OS pipe fd with hard deadlines."""

    def __init__(self, fd: int) -> None:
        self._fd = fd
        self._buf = bytearray()

    def has_pending(self) -> bool:
        if self._buf:
            return True
        try:
            ready, _, _ = select.select([self._fd], [], [], 0)
            if not ready:
                return False
            chunk = os.read(self._fd, 65536)
            if chunk:
                self._buf.extend(chunk)
                return True
            return False
        except OSError:
            return False

    def recv(self, deadline: float) -> dict[str, Any] | None:
        while True:
            nl = self._buf.find(b"\n")
            if nl != -1:
                raw = bytes(self._buf[:nl])
                del self._buf[:nl + 1]
                return json.loads(raw.decode("utf-8"))
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError("ipc read timed out")
            ready, _, _ = select.select([self._fd], [], [], left)
            if not ready:
                raise TimeoutError("ipc read timed out")
            chunk = os.read(self._fd, 65536)
            if not chunk:
                if self._buf:
                    raw = bytes(self._buf)
                    self._buf.clear()
                    return json.loads(raw.decode("utf-8"))
                return None
            self._buf.extend(chunk)


def _ipc_send(fd: int, msg: dict[str, Any]) -> None:
    data = (json.dumps(msg, allow_nan=True) + "\n").encode("utf-8")
    view = memoryview(data)
    written = 0
    while written < len(data):
        written += os.write(fd, view[written:])


def _serialize_mapped(mapped: Any) -> dict[str, Any]:
    """Convert map_to_labels output into a flat JSON-safe envelope for parent check_output."""
    if not isinstance(mapped, dict):
        return {"ok": False, "error": f"map_to_labels returned {type(mapped).__name__}, not dict"}
    out: dict[str, Any] = {}
    for k, v in mapped.items():
        if not isinstance(k, str):
            return {"ok": False, "error": f"label key {type(k).__name__} is not a string"}
        if isinstance(v, (bool, np.bool_)):
            out[k] = bool(v)
        elif isinstance(v, (int, np.integer)):
            out[k] = int(v)
        elif isinstance(v, (float, np.floating)):
            out[k] = float(v)
        else:
            return {"ok": False, "error": f"{k}: {type(v).__name__} is not a number"}
    return {"ok": True, "value": out}


def _validate_envelope(envelope: Any, expected_labels: tuple[str, ...], decimals: int) -> dict[str, float]:
    if not isinstance(envelope, dict):
        raise ValueError("malformed worker prediction envelope")
    if not envelope.get("ok"):
        raise ValueError(str(envelope.get("error") or "invalid prediction"))
    return check_output(envelope.get("value"), expected_labels, decimals)


MAX_QUAL_STDERR_BYTES = 200_000
MAX_QUAL_STDERR_LINE_BYTES = 4096


def _drain_worker_logs(
    pipe,
    dst,
    *,
    max_bytes: int = MAX_QUAL_STDERR_BYTES,
    max_line_bytes: int = MAX_QUAL_STDERR_LINE_BYTES,
) -> None:
    """Forward worker stdout/stderr to parent stderr with hard line-length and byte caps.

    Enforcing caps in the trusted parent ensures Modal's ``by_line=True`` StreamReader
    on the validator host can never buffer an unbounded single line or gigabytes of
    stderr before yielding to the host (closes Red-Team Finding #5 at the source).
    """
    total = 0
    line_len = 0
    skipping_line = False
    truncated = False
    try:
        while True:
            chunk = pipe.read(4096)
            if not chunk:
                break
            if truncated:
                continue  # keep draining so the worker never blocks on a full pipe
            out = bytearray()
            for b in chunk:
                if b == 10:  # '\n'
                    if not skipping_line:
                        out.append(10)
                        total += 1
                    line_len = 0
                    skipping_line = False
                    if total >= max_bytes:
                        out.extend(b"... [stderr truncated]\n")
                        truncated = True
                        break
                    continue
                if skipping_line:
                    continue
                if line_len >= max_line_bytes:
                    out.extend(b"... [line truncated]\n")
                    total += len(b"... [line truncated]\n")
                    skipping_line = True
                    if total >= max_bytes:
                        out.extend(b"... [stderr truncated]\n")
                        truncated = True
                        break
                    continue
                out.append(b)
                line_len += 1
                total += 1
                if total >= max_bytes:
                    out.extend(b"\n... [stderr truncated]\n")
                    truncated = True
                    break
            if out:
                try:
                    dst.write(bytes(out))
                    dst.flush()
                except OSError:
                    truncated = True
        if line_len > 0 and not skipping_line and not truncated:
            try:
                dst.write(b"\n")
                dst.flush()
            except OSError:
                pass
    except Exception:
        pass
    finally:
        try:
            pipe.close()
        except Exception:
            pass


def _cleanup_worker_home(proc: subprocess.Popen) -> None:
    log_thread = getattr(proc, "_radiant_log_thread", None)
    if log_thread is not None:
        setattr(proc, "_radiant_log_thread", None)
        log_thread.join(timeout=2.0)
    worker_home = getattr(proc, "_radiant_worker_home", None)
    if worker_home:
        setattr(proc, "_radiant_worker_home", None)
        shutil.rmtree(worker_home, ignore_errors=True)


def _kill_worker(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except OSError:
        pass
    try:
        proc.wait(timeout=5)
    except Exception:
        pass
    _cleanup_worker_home(proc)


def _worker_main(argv: list[str]) -> int:
    """Untrusted model execution worker: never receives the protocol fd or token."""
    p = argparse.ArgumentParser(prog="radiant_sdk.harness --_worker")
    p.add_argument("req_fd", type=int)
    p.add_argument("res_fd", type=int)
    p.add_argument("--solution", required=True)
    p.add_argument("--weights", required=True)
    p.add_argument("--labels", required=True)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--base-class", default="")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = p.parse_args(argv)

    # Clear sys.argv so model.py never sees internal IPC fd numbers either.
    sys.argv[:] = ["radiant_solution_worker"]
    req_fd, res_fd = args.req_fd, args.res_fd
    expected_labels = tuple(args.labels.split(","))
    reader = _IpcReader(req_fd)

    try:
        _ipc_send(res_fd, {"event": "ready"})
        cmd = reader.recv(time.monotonic() + 60.0)
        if not isinstance(cmd, dict) or cmd.get("cmd") != "load" or not isinstance(cmd.get("nonce"), str):
            return 1
        load_nonce = cmd["nonce"]

        # Parent already probed GPU info before STARTED_MARKER and passes an explicit
        # device ('cuda' or 'cpu'), so the worker never imports torch or touches CUDA
        # before the miner's own model.py runs.
        if args.device in ("cuda", "cpu"):
            device, observed_gpu = args.device, None
        else:
            device, observed_gpu = _device_info(args.device)
        t0 = time.monotonic()
        try:
            cls = import_solution(Path(args.solution), base_class=args.base_class)
        except BaseException:
            _ipc_send(res_fd, {"event": "error", "nonce": load_nonce, "code": R.IMPORT_FAILED,
                               "detail": traceback.format_exc()})
            return 1
        contract = "v2" if issubclass(cls, ChestXRayClassifierInference) else "v1"
        cls.labels = expected_labels
        try:
            model = cls()
        except BaseException:
            _ipc_send(res_fd, {"event": "error", "nonce": load_nonce, "code": R.INIT_FAILED,
                               "detail": traceback.format_exc()})
            return 1
        t_import = time.monotonic() - t0
        try:
            model.load_model(Path(args.weights), device)
        except BaseException:
            _ipc_send(res_fd, {"event": "error", "nonce": load_nonce, "code": R.LOAD_CRASH,
                               "detail": traceback.format_exc()})
            return 1
        _ipc_send(res_fd, {
            "event": "loaded",
            "nonce": load_nonce,
            "import_s": round(t_import, 3),
            "device": device,
            "observed_gpu": observed_gpu,
            "contract": contract,
        })

        while True:
            cmd = reader.recv(time.monotonic() + 3600.0)
            if cmd is None:
                return 0
            if not isinstance(cmd, dict):
                return 1
            kind = cmd.get("cmd")
            cmd_nonce = cmd.get("nonce")
            if not isinstance(cmd_nonce, str):
                return 1
            if kind == "exit":
                _ipc_send(res_fd, {"event": "exiting", "nonce": cmd_nonce})
                return 0
            if kind == "eval_predict":
                img = np.load(cmd["path"], allow_pickle=False)
                try:
                    raw_pred = model.predict(img)
                    mapped_pred = model.map_to_labels(raw_pred)
                except BaseException:
                    _ipc_send(res_fd, {"event": "error", "nonce": cmd_nonce, "code": R.EVAL_CRASH,
                                       "detail": traceback.format_exc()})
                    return 1
                _ipc_send(res_fd, {"event": "predict_done", "nonce": cmd_nonce,
                                   "mapped": _serialize_mapped(mapped_pred)})
            elif kind == "eval_single":
                img = np.load(cmd["path"], allow_pickle=False)
                try:
                    raw_single = model.run_single_evaluation(img)
                    mapped_single = model.map_to_labels(raw_single)
                except BaseException:
                    _ipc_send(res_fd, {"event": "error", "nonce": cmd_nonce, "code": R.EVAL_CRASH,
                                       "detail": traceback.format_exc()})
                    return 1
                _ipc_send(res_fd, {"event": "single_done", "nonce": cmd_nonce,
                                   "mapped": _serialize_mapped(mapped_single)})
            elif kind == "eval_batch":
                paths = [Path(pth) for pth in cmd["paths"]]
                items: list[dict[str, Any]] = []
                bs = args.batch_size
                for i in range(0, len(paths), bs):
                    chunk = [np.load(pth, allow_pickle=False) for pth in paths[i:i + bs]]
                    try:
                        raw = model.run_batched_evaluation(chunk)
                        if not isinstance(raw, (list, tuple)) or len(raw) != len(chunk):
                            raise ValueError(
                                f"run_batched_evaluation returned "
                                f"{len(raw) if hasattr(raw, '__len__') else '?'} outputs for {len(chunk)} images"
                            )
                    except BaseException:
                        _ipc_send(res_fd, {"event": "error", "nonce": cmd_nonce, "code": R.EVAL_CRASH,
                                           "detail": traceback.format_exc()})
                        return 1
                    for r in raw:
                        try:
                            mapped = model.map_to_labels(r)
                            items.append(_serialize_mapped(mapped))
                        except Exception as exc:
                            items.append({"ok": False, "error": str(exc)})
                _ipc_send(res_fd, {"event": "batch_done", "nonce": cmd_nonce, "items": items})
            else:
                return 1
    finally:
        for fd in (req_fd, res_fd):
            try:
                os.close(fd)
            except OSError:
                pass


def _harden_parent_process() -> None:
    """Disable ptrace/dumpability on the trusted parent harness process (Linux)."""
    if not sys.platform.startswith("linux"):
        return
    try:
        libc = ctypes.CDLL(None)
        libc.prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE = 4 -> SUID_DUMP_DISABLE = 0
    except Exception:
        pass


def _unprivileged_worker_ids() -> tuple[int, int] | None:
    """When running as root (Modal container), return (uid, gid) for ``nobody``."""
    if os.geteuid() != 0:
        return None
    try:
        pw = pwd.getpwnam("nobody")
        return pw.pw_uid, pw.pw_gid
    except KeyError:
        return 65534, 65534


def _ensure_world_readable(root: Path) -> None:
    """Ensure ``nobody`` can traverse and read staged solution/weights/SDK directories."""
    if not root.exists():
        return
    try:
        st = root.stat()
        if stat.S_ISDIR(st.st_mode):
            os.chmod(root, st.st_mode | 0o555)
        elif stat.S_ISREG(st.st_mode):
            os.chmod(root, st.st_mode | 0o444)
    except OSError:
        return
    if not root.is_dir():
        return
    for dirpath, dirnames, filenames in os.walk(root):
        for d in dirnames:
            p = os.path.join(dirpath, d)
            if not os.path.islink(p):
                try:
                    os.chmod(p, os.stat(p).st_mode | 0o555)
                except OSError:
                    pass
        for f in filenames:
            p = os.path.join(dirpath, f)
            if not os.path.islink(p):
                try:
                    os.chmod(p, os.stat(p).st_mode | 0o444)
                except OSError:
                    pass


def _spawn_and_load(args) -> tuple[subprocess.Popen, int, int, _IpcReader, dict[str, Any]]:
    """Probe device before STARTED_MARKER, spawn the isolated miner worker, and supervise import + load_model."""
    # Probe GPU device info in the trusted parent BEFORE STARTED_MARKER so:
    #  1. it adds 0s to miner host_load_s / sandbox_wall_s / cost_usd,
    #  2. neither parent nor worker ever imports torch before model.py, and
    #  3. untrusted worker code cannot spoof observed_gpu.
    device, observed_gpu = _device_info(getattr(args, "device", "auto"))

    req_r, req_w = os.pipe()
    res_r, res_w = os.pipe()
    worker_python = str(getattr(args, "worker_python", "") or sys.executable)
    cmd = [
        worker_python, "-P", "-m", "radiant_sdk.harness", "--_worker",
        str(req_r), str(res_w),
        "--solution", str(args.solution),
        "--weights", str(args.weights),
        "--labels", str(args.labels),
        "--batch-size", str(getattr(args, "batch_size", 1) or 1),
        "--device", device,
    ]
    if getattr(args, "base_class", ""):
        cmd += ["--base-class", str(args.base_class)]
    child_env = {
        k: v for k, v in os.environ.items()
        if k != _PROTO_TOKEN_ENV and k not in _FORBIDDEN_ENV
    }
    sdk_root = str(Path(__file__).resolve().parents[1])
    existing_pp = [p for p in child_env.get("PYTHONPATH", "").split(os.pathsep) if p]
    if sdk_root not in existing_pp:
        existing_pp.insert(0, sdk_root)
    child_env["PYTHONPATH"] = os.pathsep.join(existing_pp)
    capture_logs = getattr(args, "mode", "qualify") == "qualify"
    popen_kwargs: dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.PIPE if capture_logs else subprocess.DEVNULL,
        "stderr": subprocess.STDOUT if capture_logs else subprocess.DEVNULL,
        "close_fds": True,
        "pass_fds": (req_r, res_w),
        "start_new_session": True,
        "env": child_env,
    }
    worker_home: str | None = None
    unpriv = _unprivileged_worker_ids()
    if unpriv is not None:
        uid, gid = unpriv
        _harden_parent_process()
        _ensure_world_readable(Path(args.solution))
        _ensure_world_readable(Path(args.weights))
        _ensure_world_readable(Path(__file__).resolve().parent)
        worker_home = tempfile.mkdtemp(prefix="radiant-worker-home-")
        os.chown(worker_home, uid, gid)
        os.chmod(worker_home, 0o700)
        child_env["HOME"] = worker_home
        child_env["TMPDIR"] = worker_home
        child_env["XDG_CACHE_HOME"] = worker_home
        child_env["TORCH_HOME"] = worker_home
        popen_kwargs["user"] = uid
        popen_kwargs["group"] = gid
        popen_kwargs["extra_groups"] = []

    # Emit STARTED_MARKER before spawning the worker so worker Python startup and any
    # miner-installed wheel imports (including overridden numpy/torch) are strictly
    # inside the externally measured wall-clock and load-timeout interval.
    _proto_write(STARTED_MARKER)
    t0 = time.monotonic()
    load_deadline = t0 + args.load_timeout

    proc = subprocess.Popen(cmd, **popen_kwargs)
    setattr(proc, "_radiant_worker_home", worker_home)
    proc_stdout = getattr(proc, "stdout", None)
    if capture_logs and proc_stdout is not None:
        err_bin = getattr(sys.stderr, "buffer", sys.stderr)
        log_th = threading.Thread(target=_drain_worker_logs, args=(proc_stdout, err_bin), daemon=True)
        log_th.start()
        setattr(proc, "_radiant_log_thread", log_th)
    os.close(req_r)
    os.close(res_w)
    reader = _IpcReader(res_r)

    try:
        ready = reader.recv(load_deadline)
    except TimeoutError:
        _kill_worker(proc)
        fail(R.LOAD_TIMEOUT, f"worker startup + load_model exceeded {args.load_timeout}s")
    except Exception as exc:
        _kill_worker(proc)
        fail(R.IMPORT_FAILED, f"harness worker failed during startup: {exc}")
    if not isinstance(ready, dict) or ready.get("event") != "ready":
        _kill_worker(proc)
        fail(R.IMPORT_FAILED, "harness worker exited before becoming ready (check requirements.lock dependencies)")

    load_nonce = secrets.token_hex(16)
    _ipc_send(req_w, {"cmd": "load", "nonce": load_nonce})
    try:
        msg = reader.recv(load_deadline)
    except TimeoutError:
        _kill_worker(proc)
        fail(R.LOAD_TIMEOUT, f"import + load_model exceeded {args.load_timeout}s")
    except Exception as exc:
        _kill_worker(proc)
        fail(R.LOAD_CRASH, f"malformed worker message during load: {exc}")
    if msg is None:
        _kill_worker(proc)
        fail(R.LOAD_CRASH, "solution process exited unexpectedly during load")
    if not isinstance(msg, dict) or msg.get("nonce") != load_nonce:
        _kill_worker(proc)
        fail(R.LOAD_CRASH, "unsolicited or forged worker IPC message during load")
    if msg.get("event") == "error":
        _kill_worker(proc)
        fail(R.sanitize_sandbox_reason(msg.get("code"), default=R.LOAD_CRASH), str(msg.get("detail") or ""))
    if msg.get("event") != "loaded":
        _kill_worker(proc)
        fail(R.SANDBOX_FAILED, "unexpected worker event during load")
    if reader.has_pending():
        _kill_worker(proc)
        fail(R.LOAD_CRASH, "unexpected trailing worker IPC message after load")

    load_total_s = round(time.monotonic() - t0, 3)
    raw_import = msg.get("import_s")
    if isinstance(raw_import, (int, float)) and not isinstance(raw_import, bool) and math.isfinite(raw_import):
        import_s = round(min(max(float(raw_import), 0.0), load_total_s), 3)
    else:
        import_s = load_total_s
    timing: dict[str, Any] = {
        "import_s": import_s,
        "load_total_s": load_total_s,
        "device": device,
        "load_timeout_s": args.load_timeout,
    }
    if isinstance(msg.get("contract"), str) and msg["contract"] in ("v1", "v2"):
        timing["contract"] = msg["contract"]
    if isinstance(observed_gpu, str) and observed_gpu:
        timing["observed_gpu"] = observed_gpu
    _proto_write(LOADED_MARKER)
    return proc, req_w, res_r, reader, timing


def _eval_batch_via_worker(
    proc: subprocess.Popen,
    req_w: int,
    reader: _IpcReader,
    paths: list[Path],
    expected_labels: tuple[str, ...],
    decimals: int,
    timeout: float,
) -> tuple[list[dict[str, float] | None], list[str], float]:
    t0 = time.monotonic()
    batch_nonce = secrets.token_hex(16)
    _ipc_send(req_w, {"cmd": "eval_batch", "nonce": batch_nonce, "paths": [str(p) for p in paths]})
    try:
        msg = reader.recv(t0 + timeout)
    except TimeoutError:
        _kill_worker(proc)
        fail(R.EVAL_TIMEOUT, f"evaluation exceeded {timeout}s")
    except Exception as exc:
        _kill_worker(proc)
        fail(R.EVAL_CRASH, f"malformed worker message during evaluation: {exc}")
    if msg is None:
        _kill_worker(proc)
        fail(R.EVAL_CRASH, "solution process exited unexpectedly during evaluation")
    if not isinstance(msg, dict) or msg.get("nonce") != batch_nonce:
        _kill_worker(proc)
        fail(R.EVAL_CRASH, "unsolicited or forged worker IPC message during evaluation")
    if msg.get("event") == "error":
        _kill_worker(proc)
        fail(R.sanitize_sandbox_reason(msg.get("code"), default=R.EVAL_CRASH), str(msg.get("detail") or ""))
    if msg.get("event") != "batch_done" or not isinstance(msg.get("items"), list):
        _kill_worker(proc)
        fail(R.SANDBOX_FAILED, "unexpected worker event during evaluation")
    if reader.has_pending():
        _kill_worker(proc)
        fail(R.EVAL_CRASH, "unexpected trailing worker IPC message after evaluation")
    items = msg["items"]
    if len(items) != len(paths):
        _kill_worker(proc)
        fail(R.EVAL_CRASH, f"worker returned {len(items)} outputs for {len(paths)} images")
    preds: list[dict[str, float] | None] = []
    errors: list[str] = []
    for idx, env in enumerate(items):
        try:
            preds.append(_validate_envelope(env, expected_labels, decimals))
        except Exception as exc:
            preds.append(None)
            errors.append(f"item {idx}: {exc}")
    return preds, errors, time.monotonic() - t0


def _close_worker(proc: subprocess.Popen, req_w: int, res_r: int) -> None:
    if getattr(proc, "_radiant_worker_closed", False):
        return
    setattr(proc, "_radiant_worker_closed", True)
    try:
        _ipc_send(req_w, {"cmd": "exit", "nonce": secrets.token_hex(8)})
    except OSError:
        pass
    for fd in (req_w, res_r):
        try:
            os.close(fd)
        except OSError:
            pass
    try:
        proc.wait(timeout=2)
    except Exception:
        _kill_worker(proc)
    _cleanup_worker_home(proc)


def _finish_worker(proc: subprocess.Popen, req_w: int, res_r: int, reader: _IpcReader) -> None:
    """Require an authenticated clean exit handshake before emitting a passing result."""
    if reader.has_pending():
        _kill_worker(proc)
        fail(R.SANDBOX_FAILED, "unexpected trailing worker IPC message before exit")
    exit_nonce = secrets.token_hex(16)
    try:
        _ipc_send(req_w, {"cmd": "exit", "nonce": exit_nonce})
        ack = reader.recv(time.monotonic() + 5.0)
    except Exception as exc:
        _kill_worker(proc)
        fail(R.SANDBOX_FAILED, f"worker failed clean exit handshake: {exc}")
    if not isinstance(ack, dict) or ack.get("event") != "exiting" or ack.get("nonce") != exit_nonce:
        _kill_worker(proc)
        fail(R.SANDBOX_FAILED, "worker failed to acknowledge exit")
    setattr(proc, "_radiant_worker_closed", True)
    for fd in (req_w, res_r):
        try:
            os.close(fd)
        except OSError:
            pass
    try:
        rc = proc.wait(timeout=5)
    except Exception:
        _kill_worker(proc)
        fail(R.SANDBOX_FAILED, "worker did not exit after exit acknowledgement")
    _cleanup_worker_home(proc)
    if rc != 0:
        fail(R.SANDBOX_FAILED, f"worker exited with non-zero status {rc}")


def _eval_single_via_worker(
    proc: subprocess.Popen,
    req_w: int,
    reader: _IpcReader,
    path: Path,
    expected_labels: tuple[str, ...],
    decimals: int,
    timeout: float,
) -> tuple[dict[str, float], float]:
    t0 = time.monotonic()
    single_nonce = secrets.token_hex(16)
    _ipc_send(req_w, {"cmd": "eval_single", "nonce": single_nonce, "path": str(path)})
    try:
        msg = reader.recv(t0 + timeout)
    except TimeoutError:
        _kill_worker(proc)
        fail(R.EVAL_TIMEOUT, "run_single_evaluation exceeded the timeout")
    except Exception as exc:
        _kill_worker(proc)
        fail(R.EVAL_CRASH, f"malformed worker message during single evaluation: {exc}")
    if msg is None:
        _kill_worker(proc)
        fail(R.EVAL_CRASH, "solution process exited unexpectedly during single evaluation")
    if not isinstance(msg, dict) or msg.get("nonce") != single_nonce:
        _kill_worker(proc)
        fail(R.EVAL_CRASH, "unsolicited or forged worker IPC message during single evaluation")
    if msg.get("event") == "error":
        _kill_worker(proc)
        fail(R.sanitize_sandbox_reason(msg.get("code"), default=R.EVAL_CRASH), str(msg.get("detail") or ""))
    if msg.get("event") != "single_done":
        _kill_worker(proc)
        fail(R.SANDBOX_FAILED, "unexpected worker event during single evaluation")
    if reader.has_pending():
        _kill_worker(proc)
        fail(R.EVAL_CRASH, "unexpected trailing worker IPC message after single evaluation")
    try:
        mapped = _validate_envelope(msg.get("mapped"), expected_labels, decimals)
    except ValueError as exc:
        _kill_worker(proc)
        fail(R.BAD_OUTPUT, f"run_single_evaluation/map_to_labels: {exc}")
    return mapped, time.monotonic() - t0


def _max_pred_diff(a: dict[str, float], b: dict[str, float], labels: tuple[str, ...]) -> tuple[float, str]:
    worst_diff = 0.0
    worst_lbl = labels[0] if labels else ""
    for lbl in labels:
        d = abs(float(a[lbl]) - float(b[lbl]))
        if d > worst_diff:
            worst_diff = d
            worst_lbl = lbl
    return worst_diff, worst_lbl


class _WorkerFatalError(RuntimeError):
    """Raised when the isolated miner worker crashes, times out, or violates IPC during /inference."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(detail)
        self.code = code
        self.detail = detail


def _eval_predict_via_worker(
    proc: subprocess.Popen,
    req_w: int,
    reader: _IpcReader,
    path: Path,
    expected_labels: tuple[str, ...],
    decimals: int,
    timeout: float,
) -> tuple[dict[str, float], float]:
    """Run one v2 ``predict(image) -> map_to_labels(raw)`` roundtrip over IPC.

    Raises ``ValueError`` for per-item bad output (HTTP 422; item scores maximally wrong)
    and ``_WorkerFatalError`` for crashes, timeouts, or IPC violations (HTTP 500; entry fails).
    """
    t0 = time.monotonic()
    pred_nonce = secrets.token_hex(16)
    try:
        _ipc_send(req_w, {"cmd": "eval_predict", "nonce": pred_nonce, "path": str(path)})
        msg = reader.recv(t0 + timeout)
    except TimeoutError:
        raise _WorkerFatalError(R.EVAL_TIMEOUT, "predict exceeded per-request timeout") from None
    except Exception as exc:
        raise _WorkerFatalError(R.EVAL_CRASH, f"worker IPC error during predict: {exc}") from None
    if msg is None:
        raise _WorkerFatalError(R.EVAL_CRASH, "solution process exited unexpectedly during predict")
    if not isinstance(msg, dict) or msg.get("nonce") != pred_nonce:
        raise _WorkerFatalError(R.EVAL_CRASH, "unsolicited or forged worker IPC message during predict")
    if msg.get("event") == "error":
        raise _WorkerFatalError(
            R.sanitize_sandbox_reason(msg.get("code"), default=R.EVAL_CRASH),
            str(msg.get("detail") or ""),
        )
    if msg.get("event") != "predict_done":
        raise _WorkerFatalError(R.SANDBOX_FAILED, "unexpected worker event during predict")
    if reader.has_pending():
        raise _WorkerFatalError(R.EVAL_CRASH, "unexpected trailing worker IPC message after predict")
    mapped = _validate_envelope(msg.get("mapped"), expected_labels, decimals)
    return mapped, time.monotonic() - t0


def _make_worker_infer_fn(
    proc: subprocess.Popen,
    req_w: int,
    reader: _IpcReader,
    expected_labels: tuple[str, ...],
    decimals: int,
    per_request_timeout: float,
    stage_dir: Path,
):
    """Build the trusted parent-side ``/inference`` handler that passes ONLY one image at a time to the worker."""

    def _infer(payload: dict[str, Any]) -> dict[str, Any]:
        image_b64 = payload.get("image_base64")
        if not isinstance(image_b64, str) or not image_b64.strip():
            raise ValueError("request body must contain a non-empty 'image_base64' string")
        pixels = decode_png_b64_uint16(image_b64)
        tmp_path = stage_dir / f"{secrets.token_hex(16)}.npy"
        try:
            np.save(tmp_path, pixels, allow_pickle=False)
            os.chmod(tmp_path, 0o644)
            del pixels
            preds, _ = _eval_predict_via_worker(
                proc, req_w, reader, tmp_path, expected_labels, decimals, per_request_timeout,
            )
            return {"predictions": preds, "labels": list(expected_labels)}
        finally:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass

    return _infer


def _qualify_v2_inference(
    args,
    proc: subprocess.Popen,
    req_w: int,
    res_r: int,
    reader: _IpcReader,
    timing: dict[str, Any],
    expected_labels: tuple[str, ...],
) -> None:
    """Qualify a v2 ``ChestXRayClassifierInference`` solution over its real HTTP ``/inference`` API."""
    import urllib.error
    import urllib.request

    auth_token = secrets.token_hex(32)
    fatal_box: list[BaseException] = []

    def _post_json(url: str, body: dict[str, Any], *, token: str) -> tuple[int, dict[str, Any]]:
        data = json.dumps(body).encode("utf-8")
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=max(5.0, float(args.eval_timeout))) as resp:
                return int(resp.status), json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", "replace")
            try:
                return int(exc.code), json.loads(raw)
            except json.JSONDecodeError:
                return int(exc.code), {"error": raw[:500]}

    with tempfile.TemporaryDirectory(prefix="radiant-infer-stage-") as stage_tmp:
        os.chmod(stage_tmp, 0o755)
        stage_dir = Path(stage_tmp)
        infer_fn = _make_worker_infer_fn(
            proc, req_w, reader, expected_labels, args.decimals, float(args.eval_timeout), stage_dir,
        )
        server = create_inference_http_server(
            infer_fn=infer_fn,
            labels=expected_labels,
            host="127.0.0.1",
            port=0,
            auth_token=auth_token,
            fatal_error_fn=lambda exc: fatal_box.append(exc),
        )
        port = int(server.server_address[1])
        base_url = f"http://127.0.0.1:{port}"
        srv_thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        srv_thread.start()
        try:
            # 1. Verify /health and Bearer token enforcement on /inference.
            with urllib.request.urlopen(base_url + "/health", timeout=5.0) as hresp:
                hdata = json.loads(hresp.read().decode("utf-8"))
                if int(hresp.status) != 200 or hdata.get("status") != "ok":
                    _kill_worker(proc)
                    fail(R.SANDBOX_FAILED, f"/health check returned unexpected response: {hdata}", **timing)
            unauth_status, _ = _post_json(base_url + "/inference", {"image_base64": ""}, token="wrong")
            if unauth_status != 401:
                _kill_worker(proc)
                fail(R.SANDBOX_FAILED, f"/inference did not reject unauthorized request (HTTP {unauth_status})", **timing)

            # 2. Send randomized synthetic 16-bit PNGs one at a time to POST /inference.
            t_eval = time.monotonic()
            warmup_preds: list[dict[str, float]] = []
            single_s = 0.0
            for idx, img in enumerate(_iter_warmup_images(seed=None, jitter_shapes=True)):
                t_req = time.monotonic()
                img_b64 = encode_uint16_png_b64(img)
                del img
                status, payload = _post_json(base_url + "/inference", {"image_base64": img_b64}, token=auth_token)
                req_dt = time.monotonic() - t_req
                if idx == 0:
                    single_s = req_dt
                if fatal_box:
                    exc = fatal_box[0]
                    _kill_worker(proc)
                    if isinstance(exc, _WorkerFatalError):
                        fail(exc.code, exc.detail, **timing)
                    fail(R.EVAL_CRASH, str(exc), **timing)
                if status != 200:
                    _kill_worker(proc)
                    fail(R.BAD_OUTPUT, f"warmup /inference item {idx} returned HTTP {status}: {payload}", **timing)
                try:
                    warmup_preds.append(check_output(payload.get("predictions"), expected_labels, args.decimals))
                except ValueError as exc:
                    _kill_worker(proc)
                    fail(R.BAD_OUTPUT, f"warmup /inference item {idx}: {exc}", **timing)
            eval_s = time.monotonic() - t_eval

            # 3. Single-image stateless invariance check: send the same random probe PNG three times,
            #    separated by dark distractors and bright distractors, verifying zero stateful drift.
            inv_rng = np.random.default_rng(int.from_bytes(secrets.token_bytes(16), "big"))
            ph = int(inv_rng.integers(512, 897))
            pw = int(inv_rng.integers(512, 897))
            probe_b64 = encode_uint16_png_b64(
                _synth_cxr_image(ph, pw, inv_rng, exposure_scale=1.0, exposure_bias=0.0)
            )

            def _call_one(b64: str, tag: str) -> dict[str, float]:
                st, pl = _post_json(base_url + "/inference", {"image_base64": b64}, token=auth_token)
                if fatal_box:
                    exc = fatal_box[0]
                    _kill_worker(proc)
                    if isinstance(exc, _WorkerFatalError):
                        fail(exc.code, exc.detail, **timing)
                    fail(R.EVAL_CRASH, str(exc), **timing)
                if st != 200:
                    _kill_worker(proc)
                    fail(R.BAD_OUTPUT, f"invariance /inference ({tag}) returned HTTP {st}: {pl}", **timing)
                try:
                    return check_output(pl.get("predictions"), expected_labels, args.decimals)
                except ValueError as exc:
                    _kill_worker(proc)
                    fail(R.BAD_OUTPUT, f"invariance /inference ({tag}): {exc}", **timing)

            p_probe_1 = _call_one(probe_b64, "probe_1")
            for k in range(3):
                dh = int(inv_rng.integers(512, 897))
                dw = int(inv_rng.integers(512, 897))
                _call_one(
                    encode_uint16_png_b64(_synth_cxr_image(dh, dw, inv_rng, exposure_scale=0.10, exposure_bias=0.0)),
                    f"dark_{k}",
                )
            p_probe_2 = _call_one(probe_b64, "probe_2_after_dark")
            for k in range(3):
                bh = int(inv_rng.integers(512, 897))
                bw = int(inv_rng.integers(512, 897))
                _call_one(
                    encode_uint16_png_b64(_synth_cxr_image(bh, bw, inv_rng, exposure_scale=0.15, exposure_bias=3550.0)),
                    f"bright_{k}",
                )
            p_probe_3 = _call_one(probe_b64, "probe_3_after_bright")

            max_diff = 0.0
            for check_name, ref_pred, cmp_pred in (
                ("probe_vs_after_dark", p_probe_1, p_probe_2),
                ("probe_vs_after_bright", p_probe_1, p_probe_3),
                ("after_dark_vs_after_bright", p_probe_2, p_probe_3),
            ):
                diff, lbl = _max_pred_diff(ref_pred, cmp_pred, expected_labels)
                if diff > max_diff:
                    max_diff = diff
                if diff > BATCH_INVARIANCE_TOL + 1e-9:
                    _kill_worker(proc)
                    fail(
                        R.BAD_OUTPUT,
                        f"inference-invariance check failed ({check_name}, label={lbl!r}, "
                        f"diff={diff:.4f} > tol={BATCH_INVARIANCE_TOL:.4f}): predictions must depend "
                        "only on each individual image (ensure model.eval(), deterministic inference, "
                        "and no stateful cross-request running statistics)",
                        **timing,
                    )
        finally:
            server.shutdown()
            server.server_close()
            srv_thread.join(timeout=2.0)

    _finish_worker(proc, req_w, res_r, reader)
    emit({
        "status": "passed",
        "mode": "qualify",
        **timing,
        "single_s": round(single_s, 4),
        "eval_s": round(eval_s, 4),
        "images": len(warmup_preds),
        "invariance_max_diff": round(max_diff, 6),
        "labels": list(expected_labels),
        "example_output": warmup_preds[0],
    })


def qualify(args) -> None:
    expected_labels = tuple(args.labels.split(","))
    proc, req_w, res_r, reader, timing = _spawn_and_load(args)
    try:
        if is_inference_base_class(getattr(args, "base_class", "")) or timing.get("contract") == "v2":
            _qualify_v2_inference(args, proc, req_w, res_r, reader, timing, expected_labels)
            return

        with tempfile.TemporaryDirectory(prefix="radiant-warmup-") as tmp:
            os.chmod(tmp, 0o755)
            paths: list[Path] = []
            # Per-run cryptographically random shapes, pixels, and opaque 32-hex filenames
            # (identical to real round tokens) prevent miners from fingerprinting g8 fixtures.
            for img in _iter_warmup_images(seed=None, jitter_shapes=True):
                p = Path(tmp) / f"{secrets.token_hex(16)}.npy"
                np.save(p, img)
                del img
                os.chmod(p, 0o644)
                paths.append(p)
            num_images = len(paths)

            single, single_s = _eval_single_via_worker(
                proc, req_w, reader, paths[0], expected_labels, args.decimals, args.eval_timeout,
            )

            preds, errors, batch_s = _eval_batch_via_worker(
                proc, req_w, reader, paths, expected_labels, args.decimals, args.eval_timeout,
            )
            if errors:
                _kill_worker(proc)
                fail(R.BAD_OUTPUT, "; ".join(errors[:5]), **timing)

            # Single-vs-batched & cross-context invariance check (closes Review 3 M1):
            # Construct two full-sized context batches (len == max(2, args.batch_size)) with the
            # same random probe image placed at randomized nonzero positions so miners cannot key
            # on len(images) < batch_size, batch index 0, or a fixed probe slot:
            #   1. run_single_evaluation(probe_a)
            #   2. run_batched_evaluation([dark decoys + probe_a at dark_probe_idx])
            #   3. run_batched_evaluation([bright decoys + probe_b at bright_probe_idx]) (new filename)
            #   4. run_single_evaluation(probe_b)                                        (stateful/BN drift)
            inv_rng = np.random.default_rng(int.from_bytes(secrets.token_bytes(16), "big"))
            ph = int(inv_rng.integers(512, 897))
            pw = int(inv_rng.integers(512, 897))
            probe_img = _synth_cxr_image(ph, pw, inv_rng, exposure_scale=1.0, exposure_bias=0.0)
            probe_path_a = Path(tmp) / f"{secrets.token_hex(16)}.npy"
            probe_path_b = Path(tmp) / f"{secrets.token_hex(16)}.npy"
            np.save(probe_path_a, probe_img)
            np.save(probe_path_b, probe_img)
            del probe_img
            os.chmod(probe_path_a, 0o644)
            os.chmod(probe_path_b, 0o644)

            context_batch_size = max(2, int(args.batch_size))
            n_decoys = context_batch_size - 1
            dark_paths: list[Path] = []
            bright_paths: list[Path] = []
            for _ in range(n_decoys):
                dh = int(inv_rng.integers(512, 897))
                dw = int(inv_rng.integers(512, 897))
                dark_img = _synth_cxr_image(dh, dw, inv_rng, exposure_scale=0.10, exposure_bias=0.0)
                dp = Path(tmp) / f"{secrets.token_hex(16)}.npy"
                np.save(dp, dark_img)
                del dark_img
                os.chmod(dp, 0o644)
                dark_paths.append(dp)

                bh = int(inv_rng.integers(512, 897))
                bw = int(inv_rng.integers(512, 897))
                bright_img = _synth_cxr_image(bh, bw, inv_rng, exposure_scale=0.15, exposure_bias=3550.0)
                bp = Path(tmp) / f"{secrets.token_hex(16)}.npy"
                np.save(bp, bright_img)
                del bright_img
                os.chmod(bp, 0o644)
                bright_paths.append(bp)

            if context_batch_size >= 3:
                pos_choices = inv_rng.choice(np.arange(1, context_batch_size), size=2, replace=False)
                dark_probe_idx = int(pos_choices[0])
                bright_probe_idx = int(pos_choices[1])
            else:
                dark_probe_idx = 1
                bright_probe_idx = 1

            p_single_1, _ = _eval_single_via_worker(
                proc, req_w, reader, probe_path_a, expected_labels, args.decimals, args.eval_timeout,
            )
            # Batch A: full context_batch_size chunk with probe at nonzero dark_probe_idx surrounded by dark decoys.
            batch_a_paths = list(dark_paths)
            batch_a_paths.insert(dark_probe_idx, probe_path_a)
            preds_a, errs_a, _ = _eval_batch_via_worker(
                proc, req_w, reader, batch_a_paths, expected_labels, args.decimals, args.eval_timeout,
            )
            if errs_a or preds_a[dark_probe_idx] is None:
                _kill_worker(proc)
                fail(R.BAD_OUTPUT, f"invariance dark-batch check failed: {'; '.join(errs_a[:3])}", **timing)

            # Batch B: full context_batch_size chunk with probe at nonzero bright_probe_idx under a fresh opaque filename.
            batch_b_paths = list(bright_paths)
            batch_b_paths.insert(bright_probe_idx, probe_path_b)
            preds_b, errs_b, _ = _eval_batch_via_worker(
                proc, req_w, reader, batch_b_paths, expected_labels, args.decimals, args.eval_timeout,
            )
            if errs_b or preds_b[bright_probe_idx] is None:
                _kill_worker(proc)
                fail(R.BAD_OUTPUT, f"invariance bright-batch check failed: {'; '.join(errs_b[:3])}", **timing)

            p_single_2, _ = _eval_single_via_worker(
                proc, req_w, reader, probe_path_b, expected_labels, args.decimals, args.eval_timeout,
            )

            p_batch_a = preds_a[dark_probe_idx]
            p_batch_b = preds_b[bright_probe_idx]
            p_warmup_0 = preds[0]
            assert p_batch_a is not None and p_batch_b is not None and p_warmup_0 is not None

            checks = (
                ("warmup_single_vs_batch", single, p_warmup_0),
                ("single_vs_dark_batch", p_single_1, p_batch_a),
                ("single_vs_bright_batch", p_single_1, p_batch_b),
                ("dark_batch_vs_bright_batch", p_batch_a, p_batch_b),
                ("single_repeat_determinism", p_single_1, p_single_2),
            )
            max_diff = 0.0
            for check_name, ref_pred, cmp_pred in checks:
                diff, lbl = _max_pred_diff(ref_pred, cmp_pred, expected_labels)
                if diff > max_diff:
                    max_diff = diff
                if diff > BATCH_INVARIANCE_TOL + 1e-9:
                    _kill_worker(proc)
                    fail(
                        R.BAD_OUTPUT,
                        f"batch-invariance check failed ({check_name}, label={lbl!r}, "
                        f"diff={diff:.4f} > tol={BATCH_INVARIANCE_TOL:.4f}): predictions must depend "
                        "only on each individual image (ensure model.eval(), deterministic inference, "
                        "and no cross-image batch or quantile normalization)",
                        **timing,
                    )
        _finish_worker(proc, req_w, res_r, reader)
    finally:
        _close_worker(proc, req_w, res_r)
    emit({"status": "passed", "mode": "qualify", **timing, "single_s": round(single_s, 4),
          "batch_s": round(batch_s, 4), "images": num_images, "batch_size": args.batch_size,
          "invariance_max_diff": round(max_diff, 6),
          "labels": list(expected_labels), "example_output": single})


def _order_paths(paths: list[Path], order_seed: str) -> list[Path]:
    """Deterministically shuffle input paths when a per-sandbox ``--order-seed`` is given."""
    if not order_seed:
        return paths
    import random

    out = list(paths)
    try:
        seed: int | str = int(order_seed, 16)
    except ValueError:
        seed = order_seed
    random.Random(seed).shuffle(out)
    return out


def run(args) -> None:
    expected_labels = tuple(args.labels.split(","))
    proc, req_w, res_r, reader, timing = _spawn_and_load(args)
    try:
        paths = _order_paths(sorted(Path(args.inputs).glob("*.npy")), getattr(args, "order_seed", ""))
        for p in paths:
            img = np.load(p, allow_pickle=False, mmap_mode="r")
            if img.dtype != np.uint16 or img.ndim != 2:
                _kill_worker(proc)
                fail(R.SANDBOX_FAILED, f"input {p.name} is not a 2-D uint16 array")  # validator bug, not the miner's
        preds, errors, batch_s = _eval_batch_via_worker(
            proc, req_w, reader, paths, expected_labels, args.decimals, args.eval_timeout,
        )
        _finish_worker(proc, req_w, res_r, reader)
    finally:
        _close_worker(proc, req_w, res_r)
    emit({"status": "completed", "mode": "run", **timing, "batch_s": round(batch_s, 4), "failed_items": len(errors),
          "predictions": {p.stem: pr for p, pr in zip(paths, preds)}})


def serve(args) -> None:
    """Serve a v2 ``ChestXRayClassifierInference`` solution over HTTP ``/inference`` inside a network-isolated sandbox.

    The miner sandbox mounts NO ``/inputs`` volume. A trusted CPU Coordinator Sandbox streams one
    base64-encoded 16-bit grayscale PNG at a time to ``POST /inference`` with a per-entry Bearer
    token, followed by ``POST /shutdown`` when the round finishes.
    """
    expected_labels = tuple(args.labels.split(","))
    auth_token = str(getattr(args, "_inference_token", "") or "")
    if not auth_token and not getattr(args, "allow_unauthenticated", False):
        fail(R.SANDBOX_FAILED, f"serve mode requires {_INFERENCE_TOKEN_ENV} to be set")

    proc, req_w, res_r, reader, timing = _spawn_and_load(args)
    if timing.get("contract") != "v2":
        _kill_worker(proc)
        fail(
            R.BAD_SIGNATURE,
            "serve mode requires a v2 ChestXRayClassifierInference solution",
            **timing,
        )

    fatal_box: list[BaseException] = []
    shutdown_requested = threading.Event()
    timed_out = threading.Event()
    req_count = 0
    t_serve_start = time.monotonic()
    t_first_req: float | None = None

    try:
        with tempfile.TemporaryDirectory(prefix="radiant-infer-stage-") as stage_tmp:
            os.chmod(stage_tmp, 0o755)
            stage_dir = Path(stage_tmp)
            base_infer_fn = _make_worker_infer_fn(
                proc, req_w, reader, expected_labels, args.decimals, float(args.eval_timeout), stage_dir,
            )

            def _counting_infer(payload: dict[str, Any]) -> dict[str, Any]:
                nonlocal req_count, t_first_req
                if t_first_req is None:
                    t_first_req = time.monotonic()
                req_count += 1
                return base_infer_fn(payload)

            server_ref: list[Any] = []

            def _trigger_shutdown() -> None:
                shutdown_requested.set()
                srv = server_ref[0] if server_ref else None
                if srv is not None:
                    threading.Thread(target=srv.shutdown, daemon=True).start()

            def _on_fatal(exc: BaseException) -> None:
                if not fatal_box:
                    fatal_box.append(exc)
                srv = server_ref[0] if server_ref else None
                if srv is not None:
                    threading.Thread(target=srv.shutdown, daemon=True).start()

            server = create_inference_http_server(
                infer_fn=_counting_infer,
                labels=expected_labels,
                host=str(args.host),
                port=int(args.port),
                auth_token=auth_token,
                shutdown_fn=_trigger_shutdown,
                fatal_error_fn=_on_fatal,
            )
            server_ref.append(server)

            def _on_timeout() -> None:
                timed_out.set()
                threading.Thread(target=server.shutdown, daemon=True).start()

            watchdog = threading.Timer(float(args.eval_timeout), _on_timeout)
            watchdog.daemon = True
            watchdog.start()
            try:
                server.serve_forever(poll_interval=0.05)
            finally:
                watchdog.cancel()
                server.server_close()

        if fatal_box:
            exc = fatal_box[0]
            _kill_worker(proc)
            if isinstance(exc, _WorkerFatalError):
                fail(exc.code, exc.detail, **timing)
            fail(R.EVAL_CRASH, str(exc), **timing)
        if timed_out.is_set() and not shutdown_requested.is_set():
            _kill_worker(proc)
            fail(R.EVAL_TIMEOUT, f"serve evaluation exceeded {args.eval_timeout}s", **timing)

        _finish_worker(proc, req_w, res_r, reader)
    finally:
        _close_worker(proc, req_w, res_r)

    eval_s = round(time.monotonic() - (t_first_req if t_first_req is not None else t_serve_start), 4)
    emit({
        "status": "completed",
        "mode": "serve",
        **timing,
        "eval_s": eval_s,
        "requests": req_count,
    })


def main(argv: list[str] | None = None) -> None:
    if argv is None and len(sys.argv) >= 2 and sys.argv[1] == "--_worker":
        os._exit(_worker_main(sys.argv[2:]))
    p = argparse.ArgumentParser(prog="python -m radiant_sdk.harness")
    p.add_argument("mode", choices=("qualify", "run", "serve"))
    p.add_argument("--solution", default="/solution")
    p.add_argument("--weights", default="/weights")
    p.add_argument("--inputs", default="/inputs")
    p.add_argument("--labels", required=True)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--base-class", default="")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=DEFAULT_INFERENCE_PORT)
    p.add_argument("--allow-unauthenticated", action="store_true")
    p.add_argument("--decimals", type=int, default=3)
    p.add_argument("--load-timeout", type=float, required=True)
    p.add_argument("--eval-timeout", type=float, default=600.0)
    p.add_argument("--order-seed", default="", help="per-sandbox hex seed for shuffling --inputs order")
    p.add_argument("--worker-python", default="", help="Python interpreter for the isolated miner worker")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto",
                   help="device passed to load_model ('auto' probes GPU via NVML/nvidia-smi before STARTED_MARKER without importing torch)")
    p.add_argument("--token", default="")
    p.add_argument("--check-isolation", action="store_true")
    args = p.parse_args(argv)
    # Prefer protocol & inference tokens from env (removed before spawning worker) so
    # /proc/<ppid>/cmdline never contains them; keep --token as a legacy fallback for direct local CLI tests.
    env_token = os.environ.pop(_PROTO_TOKEN_ENV, "")
    args._inference_token = os.environ.pop(_INFERENCE_TOKEN_ENV, "")
    token = args.token or env_token
    args.token = ""
    if argv is None:
        cleaned: list[str] = []
        skip_next = False
        for item in sys.argv:
            if skip_next:
                skip_next = False
                continue
            if item == "--token":
                skip_next = True
                continue
            if item.startswith("--token="):
                continue
            cleaned.append(item)
        sys.argv[:] = cleaned
    _setup_protocol_channel(token)
    if args.check_isolation:
        _check_isolation()
        if args.mode == "serve" and os.path.exists("/inputs"):
            print("isolation probe failed: /inputs must not be mounted in serve mode", file=sys.stderr, flush=True)
            os._exit(2)
    if args.mode == "qualify":
        qualify(args)
    elif args.mode == "serve":
        serve(args)
    else:
        run(args)
    sys.stdout.flush()
    os._exit(0)  # don't let miner-started threads keep the sandbox alive


if __name__ == "__main__":
    main()
