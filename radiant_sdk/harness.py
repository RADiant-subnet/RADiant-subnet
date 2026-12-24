"""The validator-owned entrypoint that runs a solution inside the sandbox.

    python -m radiant_sdk.harness qualify --solution /solution --weights /weights \
        --labels tuberculosis,silicosis --load-timeout 60 --decimals 3

Modes:
    qualify  gate g8 and ``radiant-sdk validate``: no evaluation data. Starts
             the built-in local HTTP ``/inference`` server, sends randomized
             synthetic 16-bit PNGs one at a time, enforces stateless single-image
             invariance across dark/bright distractors, and prints a report.
    serve    a round (R6): runs the Bearer-authenticated HTTP ``/inference``
             server inside a network-blocked miner sandbox with NO ``/inputs``
             volume. The validator's CPU Coordinator Sandbox streams 3 shuffled
             passes of base64 PNGs 1-by-1 and sends ``POST /shutdown`` when done.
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
from .models.v1 import DEFAULT_INFERENCE_PORT, ChestXRayClassifier, create_inference_http_server, verify_reserved_methods
from .png_codec import decode_png_b64_uint16, encode_uint16_png_b64

RESULT_PREFIX = "RADIANT_RESULT "
# Printed first, so the caller can tell "the container started" from "still waiting for a GPU".
STARTED_MARKER = "RADIANT_HARNESS_STARTED"
# Printed once import + load_model complete, so the host times loading externally.
LOADED_MARKER = "RADIANT_HARNESS_LOADED"
# Hermetic trusted parent venv and dedicated miner worker venv inside Modal images.
# Miner wheels install exclusively into MINER_VENV (sys.prefix=/opt/miner-venv), never
# touching /usr/local (shared Python 3.12 stdlib/binary) or HARNESS_VENV (/opt/radiant-venv).
HARNESS_VENV = "/opt/radiant-venv"
HARNESS_PYTHON = f"{HARNESS_VENV}/bin/python"
MINER_VENV = "/opt/miner-venv"
WORKER_PYTHON = f"{MINER_VENV}/bin/python"

_PROTO_OUT = None
_PROTO_PREFIX = ""
_PROTO_TOKEN_ENV = "RADIANT_PROTO_TOKEN"
_INFERENCE_TOKEN_ENV = "RADIANT_INFERENCE_TOKEN"
_STARTUP_WAIT_ENV = "RADIANT_STARTUP_WAIT_S"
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


def _isolate_worker_netns() -> None:
    """Move the untrusted worker subprocess into a fresh, interface-less Linux network namespace.

    In Modal ``serve`` mode, the parent harness uses ``outbound_cidr_allowlist=[]`` +
    ``encrypted_ports=[8000]`` to receive single-image HTTP requests from the Coordinator.
    Modal's ALLOWLIST mode leaves the container's DNS resolver reachable on ``172.21.0.1:53``.
    Calling ``unshare(CLONE_NEWUSER | CLONE_NEWNET)`` inside the unprivileged worker places
    all miner code into an empty network namespace with ZERO interfaces — blocking IPv4,
    IPv6, cloud metadata, DNS tunneling, and even loopback access to the parent HTTP server
    while preserving full CUDA GPU access.
    """
    if not sys.platform.startswith("linux"):
        return
    CLONE_NEWUSER = 0x10000000
    CLONE_NEWNET = 0x40000000
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    if libc.unshare(CLONE_NEWUSER | CLONE_NEWNET) != 0:
        err = ctypes.get_errno()
        print(
            f"isolation probe failed: unshare(CLONE_NEWUSER|CLONE_NEWNET) failed (errno={err})",
            file=sys.stderr,
            flush=True,
        )
        os._exit(2)


def _probe_worker_netns_available(
    *,
    worker_python: str = "",
    unpriv: tuple[int, int] | None = None,
) -> tuple[bool, str]:
    """Verify ``unshare(CLONE_NEWUSER|CLONE_NEWNET)`` succeeds BEFORE ``STARTED_MARKER``.

    Failing closed before ``STARTED_MARKER`` ensures host/container runtime restrictions
    are attributed to infrastructure (``SANDBOX_FAILED``) instead of blaming the miner
    with ``IMPORT_FAILED`` at score 0.0.
    """
    if not sys.platform.startswith("linux"):
        return True, ""
    py = worker_python or sys.executable
    kwargs: dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.PIPE,
        "close_fds": True,
        "preexec_fn": _isolate_worker_netns,
        "timeout": 10.0,
    }
    if unpriv is not None:
        kwargs["user"] = unpriv[0]
        kwargs["group"] = unpriv[1]
        kwargs["extra_groups"] = []
    try:
        # Use -S to disable site.py / miner .pth hooks so miner-installed startup hooks
        # cannot run before STARTED_MARKER and turn miner startup errors into infra failures.
        proc = subprocess.run([py, "-P", "-S", "-c", "pass"], **kwargs)
    except Exception as exc:
        return False, f"worker netns probe failed to run: {type(exc).__name__}: {exc}"
    if proc.returncode != 0:
        detail = (proc.stderr or b"").decode("utf-8", "replace").strip()
        return False, detail or f"worker netns probe exited {proc.returncode}"
    return True, ""


def _check_isolation(*, check_dns: bool = True) -> None:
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
    if check_dns:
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


def import_solution(solution_dir: Path) -> type[ChestXRayClassifier]:
    sys.path.insert(0, str(solution_dir / "src"))
    sys.path.insert(0, str(solution_dir))
    spec = importlib.util.spec_from_file_location("radiant_solution_model", solution_dir / "model.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    found = [
        obj for obj in vars(module).values()
        if inspect.isclass(obj)
        and issubclass(obj, ChestXRayClassifier)
        and obj is not ChestXRayClassifier
        and obj.__module__ == module.__name__
    ]
    if len(found) != 1:
        raise LookupError(f"model.py must define exactly one ChestXRayClassifier subclass, found {len(found)}")
    verify_reserved_methods(found[0])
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
        try:
            f = float(v)
        except OverflowError:
            raise ValueError(f"{k}: numeric value overflows float") from None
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


# ── isolated worker subprocess (keeps untrusted model.py away from _PROTO_OUT) ──


MAX_IPC_MESSAGE_BYTES = 1_048_576  # 1 MiB ceiling prevents worker stdout OOM DoS on parent


class _IpcReader:
    """Line-delimited JSON reader over a non-buffered OS pipe fd with hard deadlines and size cap."""

    def __init__(self, fd: int, *, max_bytes: int = MAX_IPC_MESSAGE_BYTES) -> None:
        self._fd = fd
        self._max_bytes = max(1024, int(max_bytes))
        self._buf = bytearray()

    def _check_size(self) -> None:
        if len(self._buf) > self._max_bytes:
            self._buf.clear()
            raise ValueError(f"worker IPC message exceeded {self._max_bytes} bytes")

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
                self._check_size()
                return True
            return False
        except OSError:
            return False

    def recv(self, deadline: float | None) -> dict[str, Any] | None:
        while True:
            nl = self._buf.find(b"\n")
            if nl != -1:
                if nl > self._max_bytes:
                    self._buf.clear()
                    raise ValueError(f"worker IPC message exceeded {self._max_bytes} bytes")
                raw = bytes(self._buf[:nl])
                del self._buf[:nl + 1]
                return json.loads(raw.decode("utf-8"))
            self._check_size()
            if deadline is None:
                ready, _, _ = select.select([self._fd], [], [])
            else:
                left = deadline - time.monotonic()
                if left <= 0:
                    raise TimeoutError("ipc read timed out")
                ready, _, _ = select.select([self._fd], [], [], left)
            if not ready:
                raise TimeoutError("ipc read timed out")
            chunk = os.read(self._fd, 65536)
            if not chunk:
                if self._buf:
                    self._check_size()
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
    if getattr(proc, "_radiant_defer_home_cleanup", False):
        return
    worker_home = getattr(proc, "_radiant_worker_home", None)
    if worker_home:
        setattr(proc, "_radiant_worker_home", None)
        if not getattr(proc, "_radiant_skip_home_cleanup", False):
            shutil.rmtree(worker_home, ignore_errors=True)


def _find_mapped_libcuda_linux() -> str | None:
    """Return the path of an already-mapped ``libcuda.so*`` driver library, or ``None``."""
    if not sys.platform.startswith("linux"):
        return None
    try:
        with open("/proc/self/maps", "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if "libcuda.so" not in line:
                    continue
                parts = line.strip().split(None, 5)
                if len(parts) < 6:
                    continue
                path = parts[5].strip()
                base = os.path.basename(path)
                if base == "libcuda.so" or base.startswith("libcuda.so."):
                    return path
    except OSError:
        return None
    return None


def _sync_cuda_driver_if_active() -> bool:
    """Synchronize the active CUDA driver context directly via ``libcuda`` without creating one.

    Runs at the C ABI level so monkey-patching ``torch.cuda.synchronize`` or using non-PyTorch
    GPU runtimes (ONNX Runtime GPU, CuPy, TensorRT) cannot leave asynchronous kernels running
    across a ``SIGSTOP`` freeze window. Returns ``True`` iff an active context was synchronized.
    """
    lib_path = _find_mapped_libcuda_linux()
    if not lib_path:
        return False
    try:
        libcuda = ctypes.CDLL(lib_path)
        get_ctx = getattr(libcuda, "cuCtxGetCurrent", None)
        sync_ctx = getattr(libcuda, "cuCtxSynchronize", None)
        if get_ctx is None or sync_ctx is None:
            return False
        ctx = ctypes.c_void_p()
        get_ctx.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        get_ctx.restype = ctypes.c_int
        if get_ctx(ctypes.byref(ctx)) != 0 or not ctx.value:
            return False
        sync_ctx.argtypes = []
        sync_ctx.restype = ctypes.c_int
        return sync_ctx() == 0
    except Exception:
        return False


def _sync_cuda_if_loaded() -> None:
    """Flush any queued CUDA work without importing torch for torchless miners."""
    _sync_cuda_driver_if_active()
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return
    cuda_mod = getattr(torch_mod, "cuda", None)
    if cuda_mod is None:
        return
    try:
        is_init = getattr(cuda_mod, "is_initialized", None)
        if callable(is_init) and not is_init():
            return
        sync = getattr(cuda_mod, "synchronize", None)
        if callable(sync):
            sync()
    except Exception:
        pass


def _worker_extra_pids(root_pid: int, worker_uid: int | None) -> list[int]:
    """Return Linux descendant PIDs (and same-UID PIDs when isolated) outside ``root_pid`` itself."""
    if not sys.platform.startswith("linux") or not os.path.isdir("/proc"):
        return []
    self_pid = os.getpid()
    children_by_ppid: dict[int, list[int]] = {}
    uid_matches: set[int] = set()
    try:
        entries = os.listdir("/proc")
    except OSError:
        return []
    for name in entries:
        if not name.isdigit():
            continue
        pid = int(name)
        if pid == self_pid:
            continue
        try:
            with open(f"/proc/{pid}/stat", "r", encoding="utf-8", errors="replace") as f:
                raw = f.read()
            rp = raw.rfind(")")
            if rp == -1:
                continue
            fields = raw[rp + 2 :].split()
            if len(fields) >= 2:
                ppid = int(fields[1])
                children_by_ppid.setdefault(ppid, []).append(pid)
        except (OSError, ValueError):
            pass
        if worker_uid is not None and pid != root_pid:
            try:
                with open(f"/proc/{pid}/status", "r", encoding="utf-8", errors="replace") as f:
                    for line in f:
                        if line.startswith("Uid:"):
                            parts = line.split()
                            if len(parts) >= 2 and int(parts[1]) == worker_uid:
                                uid_matches.add(pid)
                            break
            except (OSError, ValueError):
                pass
    descendants: set[int] = set()
    stack = [root_pid]
    while stack:
        cur = stack.pop()
        for child in children_by_ppid.get(cur, ()):
            if child not in descendants and child != self_pid:
                descendants.add(child)
                stack.append(child)
    extra = (descendants | uid_matches) - {root_pid, self_pid}
    return sorted(extra)


def _wait_worker_stopped_linux(pid: int, *, timeout_s: float = 0.2) -> None:
    """Briefly wait on Linux until all threads of ``pid`` enter stopped state (``T``/``t``)."""
    if not sys.platform.startswith("linux"):
        return
    task_dir = f"/proc/{pid}/task"
    if not os.path.isdir(task_dir):
        return
    deadline = time.monotonic() + max(0.0, timeout_s)
    while time.monotonic() < deadline:
        try:
            tids = [t for t in os.listdir(task_dir) if t.isdigit()]
        except OSError:
            return
        if not tids:
            return
        all_stopped = True
        for tid in tids:
            try:
                with open(f"{task_dir}/{tid}/stat", "r", encoding="utf-8", errors="replace") as f:
                    raw = f.read()
                rp = raw.rfind(")")
                if rp == -1:
                    continue
                state = raw[rp + 2 : rp + 3]
                if state not in ("T", "t", "Z", "X"):
                    all_stopped = False
                    break
            except OSError:
                continue
        if all_stopped:
            return
        time.sleep(0.001)


def _freeze_worker(proc: subprocess.Popen) -> None:
    """Kernel-freeze the worker process group (SIGSTOP) between timed load/inference intervals.

    Prevents background threads or helper processes spawned in ``load_model()`` or
    ``predict()`` from executing unbilled compute/I/O during untimed idle gaps (e.g.,
    between ``LOADED_MARKER`` and Coordinator request #1, or between HTTP requests)
    without restricting miner imports.
    """
    if not hasattr(signal, "SIGSTOP") or not hasattr(os, "killpg"):
        return
    poll_fn = getattr(proc, "poll", None)
    if not callable(poll_fn) or poll_fn() is not None:
        return
    worker_uid = getattr(proc, "_radiant_worker_uid", None)
    try:
        os.killpg(proc.pid, signal.SIGSTOP)
    except OSError:
        pass
    seen_stopped: set[int] = {proc.pid}
    for _sweep in range(3):
        extra_pids = _worker_extra_pids(proc.pid, worker_uid)
        for pid in extra_pids:
            try:
                os.kill(pid, signal.SIGSTOP)
            except OSError:
                pass
        _wait_worker_stopped_linux(proc.pid)
        for pid in extra_pids:
            _wait_worker_stopped_linux(pid, timeout_s=0.05)
        if not sys.platform.startswith("linux"):
            break
        after = set(_worker_extra_pids(proc.pid, worker_uid))
        if after <= seen_stopped:
            break
        seen_stopped.update(after)
    setattr(proc, "_radiant_worker_frozen", True)


def _thaw_worker(proc: subprocess.Popen) -> None:
    """Resume a kernel-frozen worker process group (SIGCONT) immediately before timed IPC."""
    if not getattr(proc, "_radiant_worker_frozen", False):
        return
    setattr(proc, "_radiant_worker_frozen", False)
    if not hasattr(signal, "SIGCONT") or not hasattr(os, "killpg"):
        return
    poll_fn = getattr(proc, "poll", None)
    if not callable(poll_fn) or poll_fn() is not None:
        return
    worker_uid = getattr(proc, "_radiant_worker_uid", None)
    try:
        os.killpg(proc.pid, signal.SIGCONT)
    except OSError:
        pass
    for pid in _worker_extra_pids(proc.pid, worker_uid):
        try:
            os.kill(pid, signal.SIGCONT)
        except OSError:
            pass


_ACTIVE_WORKER: subprocess.Popen | None = None


def _install_worker_sigterm_handler() -> None:
    """Ensure SIGTERM to the parent harness terminates and reaps the separate-session worker."""
    def _on_sigterm(_signum, _frame) -> None:
        proc = _ACTIVE_WORKER
        if proc is not None:
            _kill_worker(proc)
        os._exit(143)

    signal.signal(signal.SIGTERM, _on_sigterm)


def _kill_worker(proc: subprocess.Popen) -> None:
    global _ACTIVE_WORKER
    worker_uid = getattr(proc, "_radiant_worker_uid", None)
    # Snapshot descendants BEFORE killing the worker so helpers started in a new
    # session are captured before reparenting to PID 1, then sweep again after.
    extra_before = _worker_extra_pids(proc.pid, worker_uid)
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except OSError:
        pass
    for pid in dict.fromkeys(extra_before + _worker_extra_pids(proc.pid, worker_uid)):
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
    try:
        proc.wait(timeout=5)
    except Exception:
        pass
    setattr(proc, "_radiant_worker_frozen", False)
    _cleanup_worker_home(proc)
    if _ACTIVE_WORKER is proc:
        _ACTIVE_WORKER = None


def _worker_main(argv: list[str]) -> int:
    """Untrusted model execution worker: never receives the protocol fd or token."""
    p = argparse.ArgumentParser(prog="radiant_sdk.harness --_worker")
    p.add_argument("req_fd", type=int)
    p.add_argument("res_fd", type=int)
    p.add_argument("--solution", required=True)
    p.add_argument("--weights", required=True)
    p.add_argument("--labels", required=True)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--check-worker-isolation", action="store_true")
    p.add_argument("--persistent", action="store_true")
    args = p.parse_args(argv)

    # Clear sys.argv so model.py never sees internal IPC fd numbers either.
    sys.argv[:] = ["radiant_solution_worker"]
    if args.check_worker_isolation:
        _check_isolation(check_dns=True)
    req_fd, res_fd = args.req_fd, args.res_fd
    expected_labels = tuple(args.labels.split(","))
    reader = _IpcReader(req_fd)

    try:
        _ipc_send(res_fd, {"event": "ready"})
        cmd = reader.recv(time.monotonic() + 60.0)
        if not isinstance(cmd, dict) or cmd.get("cmd") != "load" or not isinstance(cmd.get("nonce"), str):
            return 1
        load_nonce = cmd["nonce"]

        if args.device in ("cuda", "cpu"):
            device, observed_gpu = args.device, None
        else:
            device, observed_gpu = _device_info(args.device)
        t0 = time.monotonic()
        try:
            cls = import_solution(Path(args.solution))
        except BaseException:
            _ipc_send(res_fd, {"event": "error", "nonce": load_nonce, "code": R.IMPORT_FAILED,
                               "detail": traceback.format_exc()})
            return 1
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
            _sync_cuda_if_loaded()
        except BaseException:
            _ipc_send(res_fd, {"event": "error", "nonce": load_nonce, "code": R.LOAD_CRASH,
                               "detail": traceback.format_exc()})
            return 1
        _ipc_send(res_fd, {
            "event": "loaded",
            "nonce": load_nonce,
            "class_name": cls.__name__,
            "import_s": round(t_import, 3),
            "device": device,
            "observed_gpu": observed_gpu,
        })

        while True:
            cmd = reader.recv(None if args.persistent else time.monotonic() + 3600.0)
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
                    _sync_cuda_if_loaded()
                except BaseException:
                    _ipc_send(res_fd, {"event": "error", "nonce": cmd_nonce, "code": R.EVAL_CRASH,
                                       "detail": traceback.format_exc()})
                    return 1
                _ipc_send(res_fd, {"event": "predict_done", "nonce": cmd_nonce,
                                   "mapped": _serialize_mapped(mapped_pred)})
            else:
                return 1
    finally:
        for fd in (req_fd, res_fd):
            try:
                os.close(fd)
            except OSError:
                pass


def _serve_worker_main(argv: list[str]) -> int:
    """Netns-isolated miner worker spawned by ``radiant_sdk/bridge.py`` over an AF_UNIX socketpair.

    Receives raw length-prefixed ``POST /inference`` JSON bodies directly over the inherited
    ``AF_UNIX`` socket FD (zero ``/dev/shm`` files, zero network interfaces, zero protocol tokens)
    and returns length-prefixed JSON response envelopes (``status`` 200 / 422 / 500).
    """
    import socket
    import struct
    from .models.v1 import MAX_INFERENCE_BODY_BYTES, validate_predictions

    p = argparse.ArgumentParser(prog="radiant_sdk.harness --_serve-worker")
    p.add_argument("sock_fd", type=int)
    p.add_argument("--solution", required=True)
    p.add_argument("--weights", required=True)
    p.add_argument("--labels", required=True)
    p.add_argument("--decimals", type=int, default=3)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = p.parse_args(argv)

    sys.argv[:] = ["radiant_solution_worker"]
    expected_labels = tuple(lbl.strip() for lbl in args.labels.split(",") if lbl.strip())
    decimals = int(args.decimals)

    sock = socket.fromfd(args.sock_fd, socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        os.close(args.sock_fd)
    except OSError:
        pass

    def _send(obj: dict[str, Any]) -> None:
        raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
        sock.sendall(struct.pack("!I", len(raw)) + raw)

    def _recv_exact(n: int) -> bytes | None:
        parts: list[bytes] = []
        got = 0
        while got < n:
            chunk = sock.recv(n - got)
            if not chunk:
                return None
            parts.append(chunk)
            got += len(chunk)
        return b"".join(parts)

    def _recv_frame() -> bytes | None:
        hdr = _recv_exact(4)
        if hdr is None:
            return None
        (length,) = struct.unpack("!I", hdr)
        if length > MAX_INFERENCE_BODY_BYTES:
            raise ValueError(f"request frame {length} exceeds {MAX_INFERENCE_BODY_BYTES}")
        if length == 0:
            return b""
        return _recv_exact(length)

    try:
        device = args.device if args.device in ("cuda", "cpu") else _device_info(args.device)[0]
        try:
            cls = import_solution(Path(args.solution))
        except BaseException:
            _send({"event": "error", "code": R.IMPORT_FAILED, "detail": traceback.format_exc()[-1000:]})
            return 1
        cls.labels = expected_labels
        try:
            model = cls()
        except BaseException:
            _send({"event": "error", "code": R.INIT_FAILED, "detail": traceback.format_exc()[-1000:]})
            return 1
        try:
            model.load_model(Path(args.weights), device)
            _sync_cuda_if_loaded()
        except BaseException:
            _send({"event": "error", "code": R.LOAD_CRASH, "detail": traceback.format_exc()[-1000:]})
            return 1
        _send({"event": "loaded", "class_name": cls.__name__, "device": device})

        while True:
            raw_body = _recv_frame()
            if raw_body is None:
                return 0
            try:
                payload = json.loads(raw_body.decode("utf-8"))
                if not isinstance(payload, dict):
                    raise ValueError("request body must be a JSON object")
                image_b64 = payload.get("image_base64")
                if not isinstance(image_b64, str) or not image_b64.strip():
                    raise ValueError("request body must contain a non-empty 'image_base64' string")
                pixels = decode_png_b64_uint16(image_b64)
            except ValueError as exc:
                _send({"status": 422, "error": str(exc)[:500]})
                continue

            try:
                raw_pred = model.predict(pixels)
                mapped = model.map_to_labels(raw_pred)
                _sync_cuda_if_loaded()
            except BaseException:
                _send({"status": 500, "code": R.EVAL_CRASH, "error": traceback.format_exc()[-1000:]})
                return 1

            try:
                preds = validate_predictions(mapped, expected_labels, decimals=decimals)
            except ValueError as exc:
                _send({"status": 422, "error": str(exc)[:500]})
                continue

            _send({"status": 200, "body": {"predictions": preds, "labels": list(expected_labels)}})
    except OSError:
        return 0
    finally:
        try:
            sock.close()
        except OSError:
            pass


def _harden_parent_process() -> None:
    """Disable ptrace/dumpability and adopt orphaned worker descendants on Linux."""
    if not sys.platform.startswith("linux"):
        return
    try:
        libc = ctypes.CDLL(None)
        libc.prctl(4, 0, 0, 0, 0)   # PR_SET_DUMPABLE = 4 -> SUID_DUMP_DISABLE = 0
        libc.prctl(36, 1, 0, 0, 0)  # PR_SET_CHILD_SUBREAPER = 36 -> reparent orphaned grandchildren here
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


def _spawn_and_load(args, *, emit_loaded_marker: bool = True) -> tuple[subprocess.Popen, int, int, _IpcReader, dict[str, Any]]:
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
        "--device", device,
    ]
    isolate_worker_net = (
        sys.platform.startswith("linux")
        and getattr(args, "check_isolation", False)
        and getattr(args, "mode", "qualify") in ("serve", "qualify")
    )
    if isolate_worker_net:
        cmd.append("--check-worker-isolation")
    child_env = {
        k: v for k, v in os.environ.items()
        if k not in (_PROTO_TOKEN_ENV, _INFERENCE_TOKEN_ENV, _STARTUP_WAIT_ENV) and k not in _FORBIDDEN_ENV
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
    if isolate_worker_net:
        # Must run in preexec_fn (single-threaded post-fork, pre-exec) because Linux
        # unshare(CLONE_NEWUSER) returns EINVAL once OpenBLAS/NumPy spawn threads.
        popen_kwargs["preexec_fn"] = _isolate_worker_netns
    worker_home: str | None = None
    no_drop = bool(getattr(args, "no_drop_privileges", False)) and not bool(getattr(args, "check_isolation", False))
    unpriv = None if no_drop else _unprivileged_worker_ids()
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

    if isolate_worker_net:
        # Always probe with trusted parent Python (sys.executable), NEVER untrusted worker_python,
        # so miner-installed artifacts cannot execute before STARTED_MARKER or force infra failures.
        ok, probe_err = _probe_worker_netns_available(unpriv=unpriv)
        if not ok:
            print(f"isolation probe failed: {probe_err}", file=sys.stderr, flush=True)
            os._exit(2)

    # Emit STARTED_MARKER before spawning the worker so worker Python startup and any
    # miner-installed wheel imports (including overridden numpy/torch) are strictly
    # inside the externally measured wall-clock and load-timeout interval.
    _proto_write(STARTED_MARKER)
    t0 = time.monotonic()
    load_deadline = t0 + args.load_timeout

    global _ACTIVE_WORKER
    _install_worker_sigterm_handler()
    proc = subprocess.Popen(cmd, **popen_kwargs)
    _ACTIVE_WORKER = proc
    setattr(proc, "_radiant_worker_home", worker_home)
    # In ephemeral isolated Modal sandboxes (--check-isolation), container teardown destroys
    # the overlayfs on exit; skipping shutil.rmtree prevents an inode-flood DoS from stalling
    # harness exit past Modal's post-EOF wait timeout.
    setattr(proc, "_radiant_skip_home_cleanup", bool(getattr(args, "check_isolation", False)))
    setattr(proc, "_radiant_worker_frozen", False)
    # Only sweep same-UID processes in single-tenant isolated containers (root + --check-isolation)
    # so parallel local/CI runs never interfere with sibling processes.
    setattr(
        proc,
        "_radiant_worker_uid",
        unpriv[0] if (unpriv is not None and getattr(args, "check_isolation", False)) else None,
    )
    setattr(proc, "_radiant_stage_owner", unpriv)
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

    # Kernel-freeze the worker process group BEFORE LOADED_MARKER so background threads or
    # helper processes cannot execute unbilled loading/warmup while the Coordinator boots or
    # pre-encodes inputs between LOADED_MARKER and the first /inference request.
    _freeze_worker(proc)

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
    if isinstance(observed_gpu, str) and observed_gpu:
        timing["observed_gpu"] = observed_gpu
    if emit_loaded_marker:
        _proto_write(LOADED_MARKER)
    return proc, req_w, res_r, reader, timing


def _close_worker(proc: subprocess.Popen, req_w: int, res_r: int) -> None:
    global _ACTIVE_WORKER
    if getattr(proc, "_radiant_worker_closed", False):
        return
    setattr(proc, "_radiant_worker_closed", True)
    _thaw_worker(proc)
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
    if _ACTIVE_WORKER is proc:
        _ACTIVE_WORKER = None


def _finish_worker(proc: subprocess.Popen, req_w: int, res_r: int, reader: _IpcReader) -> None:
    """Require an authenticated clean exit handshake before emitting a passing result."""
    global _ACTIVE_WORKER
    if reader.has_pending():
        _kill_worker(proc)
        fail(R.SANDBOX_FAILED, "unexpected trailing worker IPC message before exit")
    _thaw_worker(proc)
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
    # Sweep any background helpers left in the worker's process group (also cleans worker_home unless deferred).
    _kill_worker(proc)
    if _ACTIVE_WORKER is proc:
        _ACTIVE_WORKER = None
    if rc != 0:
        fail(R.SANDBOX_FAILED, f"worker exited with non-zero status {rc}")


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
    *,
    on_infer_s: Any = None,
    freeze: bool = True,
) -> tuple[dict[str, float], float]:
    """Run one ``predict(image) -> map_to_labels(raw)`` roundtrip over IPC.

    Raises ``ValueError`` for per-item bad output (HTTP 422; item scores maximally wrong)
    and ``_WorkerFatalError`` for crashes, timeouts, or IPC violations (HTTP 500; entry fails).
    """
    t0 = time.monotonic()
    pred_nonce = secrets.token_hex(16)
    if freeze:
        _thaw_worker(proc)
    fatal_killed = False
    try:
        try:
            _ipc_send(req_w, {"cmd": "eval_predict", "nonce": pred_nonce, "path": str(path)})
            msg = reader.recv(t0 + timeout)
        except TimeoutError:
            _kill_worker(proc)
            fatal_killed = True
            raise _WorkerFatalError(R.EVAL_TIMEOUT, "predict exceeded per-request timeout") from None
        except Exception as exc:
            _kill_worker(proc)
            fatal_killed = True
            raise _WorkerFatalError(R.EVAL_CRASH, f"worker IPC error during predict: {exc}") from None
        if msg is None:
            _kill_worker(proc)
            fatal_killed = True
            raise _WorkerFatalError(R.EVAL_CRASH, "solution process exited unexpectedly during predict")
        if not isinstance(msg, dict) or msg.get("nonce") != pred_nonce:
            _kill_worker(proc)
            fatal_killed = True
            raise _WorkerFatalError(R.EVAL_CRASH, "unsolicited or forged worker IPC message during predict")
        if msg.get("event") == "error":
            _kill_worker(proc)
            fatal_killed = True
            raise _WorkerFatalError(
                R.sanitize_sandbox_reason(msg.get("code"), default=R.EVAL_CRASH),
                str(msg.get("detail") or ""),
            )
        if msg.get("event") != "predict_done":
            _kill_worker(proc)
            fatal_killed = True
            raise _WorkerFatalError(R.SANDBOX_FAILED, "unexpected worker event during predict")
        if reader.has_pending():
            _kill_worker(proc)
            fatal_killed = True
            raise _WorkerFatalError(R.EVAL_CRASH, "unexpected trailing worker IPC message after predict")
    finally:
        if freeze and not fatal_killed:
            _freeze_worker(proc)
    # Record worker compute duration BEFORE validating the returned mapping so invalid
    # per-item predictions (HTTP 422) still count their compute work toward infer_s.
    infer_dt = time.monotonic() - t0
    if on_infer_s is not None:
        on_infer_s(infer_dt)
    mapped = _validate_envelope(msg.get("mapped"), expected_labels, decimals)
    return mapped, infer_dt


def _stage_tmp_root() -> str | None:
    """Prefer RAM-backed ``/dev/shm`` on Linux/Modal for zero-disk-I/O single-image IPC staging."""
    if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK):
        return "/dev/shm"
    return None


def _make_stage_tempdir() -> tempfile.TemporaryDirectory[str]:
    """Create the single-image staging directory, falling back to default tempdir if ``/dev/shm`` fails."""
    root = _stage_tmp_root()
    if root is not None:
        try:
            return tempfile.TemporaryDirectory(prefix="radiant-infer-stage-", dir=root)
        except OSError:
            pass
    return tempfile.TemporaryDirectory(prefix="radiant-infer-stage-")


def _paths_accessible_by_uid(paths: tuple[Path, ...], uid: int, gid: int) -> tuple[bool, str]:
    """Return ``(True, '')`` iff every ancestor directory of each path is traversable by ``(uid, gid)``.

    Prevents production ``radiant-sdk serve`` from mutating or failing opaque imports when a root
    operator serves a model under a private ``0700`` directory (e.g. ``/root/model``).
    """
    import stat

    seen: set[Path] = set()
    for p in paths:
        for anc in p.resolve().parents:
            if anc in seen:
                continue
            seen.add(anc)
            try:
                st = os.stat(anc)
            except OSError as exc:
                return False, f"{anc} ({exc})"
            mode = st.st_mode
            if st.st_uid == uid:
                traversable = bool(mode & stat.S_IXUSR)
            elif st.st_gid == gid:
                traversable = bool(mode & stat.S_IXGRP)
            else:
                traversable = bool(mode & stat.S_IXOTH)
            if not traversable:
                return False, str(anc)
    return True, ""


def _configure_stage_dir(stage_tmp: str | Path, proc: subprocess.Popen) -> None:
    """Restrict the single-image staging directory so the unprivileged worker has traverse-only access.

    When privilege drop is active (root parent + nobody worker), keep ownership on ``root:<gid>``
    with mode ``0o710`` so the worker can open the exact random file path passed over IPC, but
    cannot list the directory, unlink/rename staged files, or replace ``stage_tmp`` with a symlink.
    """
    stage_owner = getattr(proc, "_radiant_stage_owner", None)
    if stage_owner is not None:
        _, gid = stage_owner
        os.chown(stage_tmp, 0, gid)
        os.chmod(stage_tmp, 0o710)
    else:
        os.chmod(stage_tmp, 0o700)


def spawn_serving_worker(
    *,
    solution_dir: Path,
    weights_dir: Path,
    labels: tuple[str, ...],
    device: str = "auto",
    load_timeout: float = 300.0,
) -> tuple[subprocess.Popen, int, int, _IpcReader, str, str]:
    """Spawn an isolated child worker subprocess for production ``radiant-sdk serve``.

    Keeps untrusted ``model.py`` code out of the parent HTTP process holding the
    serving server and ``RADIANT_INFERENCE_TOKEN`` (mirroring Modal round isolation).
    Returns ``(proc, req_w, res_r, reader, resolved_device, model_class_name)``.
    """
    # Always harden parent dumpability (PR_SET_DUMPABLE=0 on Linux) even on non-root hosts
    # so a same-UID worker subprocess cannot read /proc/{ppid}/environ or /proc/{ppid}/mem.
    _harden_parent_process()

    resolved_device, _ = _device_info(device)
    req_r, req_w = os.pipe()
    res_r, res_w = os.pipe()
    cmd = [
        sys.executable, "-P", "-m", "radiant_sdk.harness", "--_worker",
        str(req_r), str(res_w),
        "--solution", str(solution_dir),
        "--weights", str(weights_dir),
        "--labels", ",".join(labels),
        "--device", resolved_device,
        "--persistent",
    ]
    child_env = {
        k: v for k, v in os.environ.items()
        if k not in (_PROTO_TOKEN_ENV, _INFERENCE_TOKEN_ENV, _STARTUP_WAIT_ENV) and k not in _FORBIDDEN_ENV
    }
    sdk_root = str(Path(__file__).resolve().parents[1])
    existing_pp = [p for p in child_env.get("PYTHONPATH", "").split(os.pathsep) if p]
    if sdk_root not in existing_pp:
        existing_pp.insert(0, sdk_root)
    child_env["PYTHONPATH"] = os.pathsep.join(existing_pp)
    popen_kwargs: dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "stdout": None,
        "stderr": None,
        "close_fds": True,
        "pass_fds": (req_r, res_w),
        "start_new_session": True,
        "env": child_env,
    }
    worker_home: str | None = None
    stage_owner: tuple[int, int] | None = None
    unpriv = _unprivileged_worker_ids()
    if unpriv is not None:
        uid, gid = unpriv
        ok_paths, blocked_ancestor = _paths_accessible_by_uid(
            (solution_dir, weights_dir, Path(__file__).resolve().parent, Path(sys.executable).resolve()),
            uid,
            gid,
        )
        if ok_paths:
            _ensure_world_readable(solution_dir)
            _ensure_world_readable(weights_dir)
            _ensure_world_readable(Path(__file__).resolve().parent)
            worker_home = tempfile.mkdtemp(prefix="radiant-serve-worker-")
            os.chown(worker_home, uid, gid)
            os.chmod(worker_home, 0o700)
            child_env["HOME"] = worker_home
            child_env["TMPDIR"] = worker_home
            child_env["XDG_CACHE_HOME"] = worker_home
            child_env["TORCH_HOME"] = worker_home
            popen_kwargs["user"] = uid
            popen_kwargs["group"] = gid
            popen_kwargs["extra_groups"] = []
            stage_owner = (uid, gid)
        else:
            print(
                f"[radiant-sdk:serve] warning: {blocked_ancestor} is not traversable by uid={uid}; "
                "running isolated worker under current uid without making private parent directories "
                "world-readable (place solution/weights under a traversable path such as /srv/radiant "
                "to enable unprivileged nobody worker drop)",
                file=sys.stderr,
                flush=True,
            )

    try:
        proc = subprocess.Popen(cmd, **popen_kwargs)
    except BaseException:
        for fd in (req_r, req_w, res_r, res_w):
            try:
                os.close(fd)
            except OSError:
                pass
        if worker_home:
            shutil.rmtree(worker_home, ignore_errors=True)
        raise
    setattr(proc, "_radiant_worker_home", worker_home)
    setattr(proc, "_radiant_worker_frozen", False)
    setattr(proc, "_radiant_worker_uid", None)
    setattr(proc, "_radiant_stage_owner", stage_owner)
    os.close(req_r)
    os.close(res_w)
    reader = _IpcReader(res_r)
    deadline = time.monotonic() + max(5.0, float(load_timeout))
    try:
        ready = reader.recv(deadline)
        if not isinstance(ready, dict) or ready.get("event") != "ready":
            raise ValueError("serving worker exited before becoming ready")
        load_nonce = secrets.token_hex(16)
        _ipc_send(req_w, {"cmd": "load", "nonce": load_nonce})
        msg = reader.recv(deadline)
        if not isinstance(msg, dict) or msg.get("nonce") != load_nonce:
            raise ValueError("unexpected or malformed serving worker IPC message during load")
        if msg.get("event") == "error":
            raise ValueError(f"{msg.get('code') or 'LOAD_CRASH'}: {msg.get('detail') or ''}")
        if msg.get("event") != "loaded":
            raise ValueError(f"unexpected serving worker event during load: {msg.get('event')!r}")
        if reader.has_pending():
            raise ValueError("unexpected trailing serving worker IPC message after load")
        cls_name = str(msg.get("class_name") or "ChestXRayClassifier")
        return proc, req_w, res_r, reader, resolved_device, cls_name
    except BaseException:
        _kill_worker(proc)
        for fd in (req_w, res_r):
            try:
                os.close(fd)
            except OSError:
                pass
        raise


def _make_worker_infer_fn(
    proc: subprocess.Popen,
    req_w: int,
    reader: _IpcReader,
    expected_labels: tuple[str, ...],
    decimals: int,
    per_request_timeout: float,
    stage_dir: Path,
    *,
    on_infer_s: Any = None,
    freeze: bool = True,
):
    """Build the trusted parent-side ``/inference`` handler passing ONLY one image at a time to the worker."""

    def _infer(payload: dict[str, Any]) -> dict[str, Any]:
        image_b64 = payload.get("image_base64")
        if not isinstance(image_b64, str) or not image_b64.strip():
            raise ValueError("request body must contain a non-empty 'image_base64' string")
        pixels = decode_png_b64_uint16(image_b64)
        tmp_path = stage_dir / f"{secrets.token_hex(16)}.npy"
        stage_owner = getattr(proc, "_radiant_stage_owner", None)
        try:
            try:
                open_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
                fd = os.open(tmp_path, open_flags, 0o600)
                with os.fdopen(fd, "wb") as f:
                    np.save(f, pixels, allow_pickle=False)
                    f.flush()
                    if stage_owner is not None:
                        # Keep ownership on root:<gid> with mode 0o440 so nobody can read via group
                        # membership but cannot chmod, overwrite, or extend the staged .npy in /dev/shm.
                        os.fchown(f.fileno(), 0, stage_owner[1])
                        os.fchmod(f.fileno(), 0o440)
                    else:
                        os.fchmod(f.fileno(), 0o600)
            except OSError as exc:
                _kill_worker(proc)
                raise _WorkerFatalError(
                    R.EVAL_CRASH, f"failed to stage inference image: {exc}"
                ) from None
            del pixels
            preds, _ = _eval_predict_via_worker(
                proc, req_w, reader, tmp_path, expected_labels, decimals, per_request_timeout,
                on_infer_s=on_infer_s,
                freeze=freeze,
            )
            return {"predictions": preds, "labels": list(expected_labels)}
        finally:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass

    return _infer


def qualify(args) -> None:
    """Qualify a ``ChestXRayClassifier`` solution over its real HTTP ``/inference`` API."""
    import urllib.error
    import urllib.request

    expected_labels = tuple(args.labels.split(","))
    proc, req_w, res_r, reader, timing = _spawn_and_load(args)
    auth_token = secrets.token_hex(32)
    fatal_box: list[BaseException] = []

    def _post_json(url: str, body: dict[str, Any], *, token: str) -> tuple[int, dict[str, Any]]:
        data = json.dumps(body).encode("utf-8")
        headers = {"Content-Type": "application/json", "Accept": "application/json", "Connection": "close"}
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

    try:
        with _make_stage_tempdir() as stage_tmp:
            _configure_stage_dir(stage_tmp, proc)
            stage_dir = Path(stage_tmp)
            warmup_infer_s = 0.0
            first_infer_s = 0.0

            def _record_infer(dt: float) -> None:
                nonlocal warmup_infer_s, first_infer_s
                if first_infer_s == 0.0:
                    first_infer_s = dt
                warmup_infer_s += dt

            infer_fn = _make_worker_infer_fn(
                proc, req_w, reader, expected_labels, args.decimals, float(args.eval_timeout), stage_dir,
                on_infer_s=_record_infer,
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
                with urllib.request.urlopen(base_url + "/health", timeout=5.0) as hresp:
                    hdata = json.loads(hresp.read().decode("utf-8"))
                    if int(hresp.status) != 200 or hdata.get("status") != "ok":
                        _kill_worker(proc)
                        fail(R.SANDBOX_FAILED, f"/health check returned unexpected response: {hdata}", **timing)
                unauth_status, _ = _post_json(base_url + "/inference", {"image_base64": ""}, token="wrong")
                if unauth_status != 401:
                    _kill_worker(proc)
                    fail(R.SANDBOX_FAILED, f"/inference did not reject unauthorized request (HTTP {unauth_status})", **timing)

                warmup_preds: list[dict[str, float]] = []
                for idx, img in enumerate(_iter_warmup_images(seed=None, jitter_shapes=True)):
                    img_b64 = encode_uint16_png_b64(img)
                    del img
                    status, payload = _post_json(base_url + "/inference", {"image_base64": img_b64}, token=auth_token)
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
                eval_s = warmup_infer_s

                # Stateless invariance check: send the same random probe PNG three times,
                # separated by dark distractors and bright distractors, verifying zero drift.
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
                            R.SCORE_DRIFT,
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
    finally:
        _close_worker(proc, req_w, res_r)

    emit({
        "status": "passed",
        "mode": "qualify",
        **timing,
        "single_s": round(first_infer_s, 4),
        "eval_s": round(eval_s, 4),
        "images": len(warmup_preds),
        "invariance_max_diff": round(max_diff, 6),
        "labels": list(expected_labels),
        "example_output": warmup_preds[0],
    })


def serve(args) -> None:
    """Serve ``ChestXRayClassifier`` over HTTP ``/inference`` inside a network-isolated miner sandbox.

    The miner sandbox mounts NO ``/inputs`` volume. A trusted CPU Coordinator Sandbox streams
    base64-encoded 16-bit grayscale PNGs one at a time across 3 shuffled passes to ``POST /inference``
    with a per-entry Bearer token, followed by ``POST /shutdown``. Pure miner compute time
    (``infer_s``) is measured on the trusted parent side around worker IPC so Coordinator/HTTP/PNG
    transport overhead never bottlenecks miner speed benchmarks.
    """
    expected_labels = tuple(args.labels.split(","))
    auth_token = str(getattr(args, "_inference_token", "") or "")
    if not auth_token and not getattr(args, "allow_unauthenticated", False):
        fail(R.SANDBOX_FAILED, f"serve mode requires {_INFERENCE_TOKEN_ENV} to be set")

    # Pre-create the single-image staging directory BEFORE spawning untrusted load_model()
    # so miner code cannot exhaust /dev/shm during load_model() to crash parent setup.
    with _make_stage_tempdir() as stage_tmp:
        stage_dir = Path(stage_tmp)
        proc, req_w, res_r, reader, timing = _spawn_and_load(args, emit_loaded_marker=False)
        fatal_box: list[BaseException] = []
        shutdown_requested = threading.Event()
        timed_out = threading.Event()
        req_count = 0
        total_infer_s = 0.0
        max_infer_s = 0.0
        active_req_id = ""
        slow_requests: dict[str, float] = {}
        t_serve_start = time.monotonic()
        t_first_req: float | None = None
        watchdog_lock = threading.Lock()
        watchdog_ref: list[threading.Timer | None] = [None]
        server_ref: list[Any] = []

        try:
            try:
                _configure_stage_dir(stage_tmp, proc)

                def _set_request_id(req_id: str) -> None:
                    nonlocal active_req_id
                    active_req_id = req_id

                def _accum_infer(dt: float) -> None:
                    nonlocal total_infer_s, max_infer_s
                    total_infer_s += dt
                    if dt > max_infer_s:
                        max_infer_s = dt
                    if active_req_id and dt >= 10.0:
                        if active_req_id not in slow_requests and len(slow_requests) >= 32:
                            slow_requests.pop(next(iter(slow_requests)))
                        prev_dt = slow_requests.get(active_req_id, 0.0)
                        slow_requests[active_req_id] = max(prev_dt, round(dt, 4))

                base_infer_fn = _make_worker_infer_fn(
                    proc, req_w, reader, expected_labels, args.decimals, float(args.eval_timeout), stage_dir,
                    on_infer_s=_accum_infer,
                )

                in_flight_lock = threading.Lock()
                in_flight = 0
                timed_out_while_idle = False

                def _arm_watchdog(delay_s: float) -> None:
                    with watchdog_lock:
                        prev = watchdog_ref[0]
                        if prev is not None:
                            prev.cancel()
                        t = threading.Timer(max(1.0, float(delay_s)), _on_timeout)
                        t.daemon = True
                        watchdog_ref[0] = t
                        t.start()

                def _counting_infer(payload: dict[str, Any]) -> dict[str, Any]:
                    nonlocal req_count, t_first_req, in_flight
                    if t_first_req is None:
                        t_first_req = time.monotonic()
                        # Start the full inference budget on the first /inference request so
                        # CPU Coordinator cold-start time never eats into the miner's eval_timeout.
                        _arm_watchdog(float(args.eval_timeout))
                    req_count += 1
                    with in_flight_lock:
                        in_flight += 1
                    try:
                        return base_infer_fn(payload)
                    finally:
                        with in_flight_lock:
                            in_flight -= 1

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
                    request_id_fn=_set_request_id,
                    socket_timeout_s=min(120.0, max(30.0, float(args.eval_timeout))),
                )
                server_ref.append(server)

                def _on_timeout() -> None:
                    nonlocal timed_out_while_idle
                    with in_flight_lock:
                        timed_out_while_idle = in_flight == 0
                    timed_out.set()
                    abort_fn = getattr(server, "abort_active_connection", None)
                    if callable(abort_fn):
                        abort_fn()
                    threading.Thread(target=server.shutdown, daemon=True).start()

                # Pre-first-request startup guard (allows sibling GPU queue wait + Coordinator cold-start
                # without charging eval_timeout or killing an honest first-booted sandbox prematurely).
                raw_startup_wait = os.environ.get(_STARTUP_WAIT_ENV, "").strip()
                try:
                    startup_wait_s = float(raw_startup_wait) if raw_startup_wait else 180.0
                    if not math.isfinite(startup_wait_s):
                        startup_wait_s = 180.0
                except ValueError:
                    startup_wait_s = 180.0
                startup_wait_s = max(180.0, min(7200.0, startup_wait_s))
                _arm_watchdog(max(startup_wait_s, float(args.eval_timeout)))
            except Exception as exc:
                with watchdog_lock:
                    if watchdog_ref[0] is not None:
                        watchdog_ref[0].cancel()
                if server_ref:
                    try:
                        server_ref[0].server_close()
                    except Exception:
                        pass
                _kill_worker(proc)
                fail(R.EVAL_CRASH, f"serve setup failed after load: {exc}", **timing)

            # Emit LOADED_MARKER only AFTER stage_dir is configured and the HTTP server socket
            # is bound and listening, eliminating any post-load crash window before tunnel bind.
            _proto_write(LOADED_MARKER)
            try:
                server.serve_forever(poll_interval=0.05)
            finally:
                with watchdog_lock:
                    if watchdog_ref[0] is not None:
                        watchdog_ref[0].cancel()
                server.server_close()

            if fatal_box:
                exc = fatal_box[0]
                _kill_worker(proc)
                if isinstance(exc, _WorkerFatalError):
                    fail(exc.code, exc.detail, **timing)
                fail(R.EVAL_CRASH, str(exc), **timing)
            if timed_out.is_set() and not shutdown_requested.is_set():
                _kill_worker(proc)
                fail(
                    R.EVAL_TIMEOUT,
                    f"serve evaluation exceeded {args.eval_timeout}s",
                    watchdog_idle=timed_out_while_idle,
                    **timing,
                )

            setattr(proc, "_radiant_defer_home_cleanup", True)
            _finish_worker(proc, req_w, res_r, reader)

            eval_s = round(time.monotonic() - (t_first_req if t_first_req is not None else t_serve_start), 4)
            serve_result: dict[str, Any] = {
                "status": "completed",
                "mode": "serve",
                **timing,
                "eval_s": eval_s,
                "infer_s": round(total_infer_s, 4),
                "max_infer_s": round(max_infer_s, 4),
                "requests": req_count,
            }
            if slow_requests:
                serve_result["slow_requests"] = slow_requests
            emit(serve_result)
        finally:
            setattr(proc, "_radiant_defer_home_cleanup", False)
            _close_worker(proc, req_w, res_r)
            _cleanup_worker_home(proc)


def main(argv: list[str] | None = None) -> None:
    if argv is None and len(sys.argv) >= 2 and sys.argv[1] == "--_worker":
        os._exit(_worker_main(sys.argv[2:]))
    if argv is None and len(sys.argv) >= 2 and sys.argv[1] == "--_serve-worker":
        os._exit(_serve_worker_main(sys.argv[2:]))
    p = argparse.ArgumentParser(prog="python -m radiant_sdk.harness")
    p.add_argument("mode", choices=("qualify", "serve"))
    p.add_argument("--solution", default="/solution")
    p.add_argument("--weights", default="/weights")
    p.add_argument("--labels", required=True)
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=DEFAULT_INFERENCE_PORT)
    p.add_argument("--allow-unauthenticated", action="store_true")
    p.add_argument("--decimals", type=int, default=3)
    p.add_argument("--load-timeout", type=float, required=True)
    p.add_argument("--eval-timeout", type=float, default=600.0)
    p.add_argument("--worker-python", default="", help="Python interpreter for the isolated miner worker")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto",
                   help="device passed to load_model ('auto' probes GPU via NVML/nvidia-smi before STARTED_MARKER without importing torch)")
    p.add_argument("--token", default="")
    p.add_argument("--check-isolation", action="store_true")
    p.add_argument(
        "--no-drop-privileges",
        action="store_true",
        help="keep caller UID/GID and skip in-place chmods (local qualification only; forbidden with --check-isolation)",
    )
    args = p.parse_args(argv)
    if args.check_isolation and args.no_drop_privileges:
        print("refusing --no-drop-privileges with --check-isolation", file=sys.stderr, flush=True)
        os._exit(2)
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
        # In serve mode, Modal uses outbound_cidr_allowlist=[] + encrypted_ports=[8000] so the
        # trusted parent can receive Coordinator HTTP traffic; DNS/network egress for untrusted
        # miner code is strictly blocked inside the worker via CLONE_NEWUSER|CLONE_NEWNET.
        _check_isolation(check_dns=(args.mode != "serve"))
        if args.mode == "serve" and os.path.exists("/inputs"):
            print("isolation probe failed: /inputs must not be mounted in serve mode", file=sys.stderr, flush=True)
            os._exit(2)
    (qualify if args.mode == "qualify" else serve)(args)
    sys.stdout.flush()
    os._exit(0)  # don't let miner-started threads keep the sandbox alive


if __name__ == "__main__":
    main()
