"""Preliminary Modal CPU sandbox for untrusted miner zip inspection (g1..g4 + .env stripping).

All decompression, archive-safety checks, UTF-8 decoding, AST contract parsing,
obfuscation scanning, and canonical ``.env`` stripping run inside an ephemeral,
``block_network=True``, zero-secret Modal CPU sandbox so crafted zip/LZMA/AST
bombs or native parser bugs can never exhaust memory or execute inside the
validator host process.

Every payload returned over sandbox stdout (the stripped ``.code.zip``,
``requirements.lock``, and the JSON verdict containing ``env`` / ``HF_TOKEN``)
is authenticated-encrypted (Encrypt-then-MAC with SHA-256 CTR + HMAC-SHA256)
using a per-run 256-bit ephemeral key sent only over ``stdin``, so Modal
sandbox stdout/stderr logs never contain plaintext miner code or tokens.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
import hashlib
import hmac
import json
import math
import os
import queue
import re
import secrets
import threading
import time
from typing import Any

from radiant_sdk import reasons as R
from radiant_sdk.checks import (
    ENV_KEYS,
    HF_REPO_RE,
    SHA40_RE,
    check_descriptor,
    check_lock,
)
from radiant_sdk.redact import redact_text
from sandbox import submission_app_name

_VALID_TAG_RE = re.compile(r"^[a-zA-Z0-9._-]{1,63}$")

GATE_STARTED_MARKER = "RADIANT_GATE_STARTED"
GATE_RECEIVED_MARKER = "RADIANT_GATE_RECEIVED"
GATE_ZIP_PREFIX = "RADIANT_GATE_ZIP "
GATE_LOCK_PREFIX = "RADIANT_GATE_LOCK "
GATE_RESULT_PREFIX = "RADIANT_GATE_RESULT "

GATE_SANDBOX_CPU = (1.0, 1.0)
GATE_SANDBOX_MEMORY_MIB = 2048
GATE_SANDBOX_TIMEOUT_S = 120
GATE_SANDBOX_START_TIMEOUT_S = 90.0
GATE_POST_EOF_WAIT_S = 30.0
GATE_TERMINATE_TIMEOUT_S = 10.0
GATE_STDIN_ERR_DRAIN_S = 2.0
GATE_STDIN_CHUNK_BYTES = 256 * 1024
GATE_MAX_RESULT_BYTES = 512_000
GATE_MAX_STDERR_BYTES = 32_000
_SEAL_OVERHEAD_BYTES = 16 + 32  # 16-byte nonce + 32-byte HMAC-SHA256 tag

STATIC_GATE_REASON_CODES = frozenset({
    R.ZIP_TOO_LARGE,
    R.ZIP_INVALID,
    R.UNZIPPED_TOO_LARGE,
    R.TOO_MANY_FILES,
    R.PATH_ESCAPE,
    R.SYMLINK,
    R.NESTED_ARCHIVE,
    R.OPAQUE_BINARY,
    R.MISSING_FILE,
    R.UNEXPECTED_FILE,
    R.SHA256_MISMATCH,
    R.CODE_SHA256_MISMATCH,
    R.DESCRIPTOR_INVALID,
    R.BASE_CLASS_MISMATCH,
    R.SDK_VERSION_MISMATCH,
    R.GPU_NOT_ALLOWED,
    R.CPUS_OVER_LIMIT,
    R.MEMORY_INVALID,
    R.BATCH_SIZE_INVALID,
    R.ENV_INVALID,
    R.ENV_UNKNOWN_KEY,
    R.ENV_BAD_REPO,
    R.ENV_BAD_REVISION,
    R.LOCK_INVALID,
    R.LOCK_UNPINNED,
    R.LOCK_MISSING_HASH,
    R.LOCK_FORBIDDEN_OPTION,
    R.SYNTAX_ERROR,
    R.CONTRACT_NO_SUBCLASS,
    R.CONTRACT_MULTIPLE_SUBCLASSES,
    R.CONTRACT_MISSING_OVERRIDE,
    R.CONTRACT_FORBIDDEN_OVERRIDE,
    R.BANNED_IMPORT,
    R.OBFUSCATED,
})


@dataclass(frozen=True)
class GateInspectResult:
    """Outcome of running g1..g4 static archive checks + canonical .env stripping."""

    ok: bool
    stage: str  # "g1", "g2_g4", or "static_ok"
    error_code: str | None = None
    error_detail: str | None = None
    files: dict[str, int] = field(default_factory=dict)
    descriptor: dict[str, Any] = field(default_factory=dict)
    env: dict[str, str] = field(default_factory=dict)
    lock_text: str = ""
    stripped_bytes: bytes | None = None


class _StdinWriteError:
    """Wakeup sentinel placed on the receive queue when streaming zip bytes to stdin fails."""

    def __init__(self, exc: BaseException) -> None:
        self.exc = exc


def _keystream(enc_key: bytes, nonce: bytes, n: int) -> bytes:
    if n <= 0:
        return b""
    out = bytearray()
    ctr = 0
    prefix = enc_key + nonce
    while len(out) < n:
        out.extend(hashlib.sha256(prefix + ctr.to_bytes(8, "big")).digest())
        ctr += 1
    return bytes(out[:n])


def _seal_blob(key: bytes, domain: bytes, plaintext: bytes) -> bytes:
    """Encrypt-then-MAC using SHA-256 CTR and HMAC-SHA256 (stdlib-only)."""
    enc_key = hashlib.sha256(key + b":enc:" + domain).digest()
    mac_key = hashlib.sha256(key + b":mac:" + domain).digest()
    nonce = os.urandom(16)
    if plaintext:
        ks = _keystream(enc_key, nonce, len(plaintext))
        ct = (int.from_bytes(plaintext, "little") ^ int.from_bytes(ks, "little")).to_bytes(len(plaintext), "little")
    else:
        ct = b""
    tag = hmac.new(mac_key, domain + b"\0" + nonce + ct, hashlib.sha256).digest()
    return nonce + tag + ct


def _open_blob(key: bytes, domain: bytes, blob: bytes) -> bytes:
    """Authenticate and decrypt a blob produced by ``_seal_blob``."""
    if len(blob) < _SEAL_OVERHEAD_BYTES:
        raise ValueError("sealed payload too short")
    nonce = blob[:16]
    tag = blob[16:48]
    ct = blob[48:]
    enc_key = hashlib.sha256(key + b":enc:" + domain).digest()
    mac_key = hashlib.sha256(key + b":mac:" + domain).digest()
    expected = hmac.new(mac_key, domain + b"\0" + nonce + ct, hashlib.sha256).digest()
    if not hmac.compare_digest(tag, expected):
        raise ValueError("sealed payload MAC verification failed")
    if not ct:
        return b""
    ks = _keystream(enc_key, nonce, len(ct))
    return (int.from_bytes(ct, "little") ^ int.from_bytes(ks, "little")).to_bytes(len(ct), "little")


_GATE_SANDBOX_PY = """\
import base64
import hashlib
import hmac
import json
import os
import sys

# Import radiant_sdk BEFORE emitting RADIANT_GATE_STARTED so any broken image or
# initialization failure is classified as a retryable infra error, never a miner rejection.
from radiant_sdk import reasons as R
from radiant_sdk.checks import check_descriptor, code_sha256, read_zip, run_static_checks_on_files
from radiant_sdk.packaging import deterministic_zip

token = os.environ.pop("RADIANT_GATE_TOKEN", "")
prefix = f"{token} " if token else ""
print(prefix + "RADIANT_GATE_STARTED", flush=True)

def _ks(enc_key, nonce, n):
    if n <= 0:
        return b""
    out = bytearray()
    ctr = 0
    pfx = enc_key + nonce
    while len(out) < n:
        out.extend(hashlib.sha256(pfx + ctr.to_bytes(8, "big")).digest())
        ctr += 1
    return bytes(out[:n])

def _seal(key, domain, pt):
    enc_key = hashlib.sha256(key + b":enc:" + domain).digest()
    mac_key = hashlib.sha256(key + b":mac:" + domain).digest()
    nonce = os.urandom(16)
    if pt:
        ks = _ks(enc_key, nonce, len(pt))
        ct = (int.from_bytes(pt, "little") ^ int.from_bytes(ks, "little")).to_bytes(len(pt), "little")
    else:
        ct = b""
    tag = hmac.new(mac_key, domain + b"\\0" + nonce + ct, hashlib.sha256).digest()
    return nonce + tag + ct

def emit_stream(tag, domain, key, data):
    sealed = _seal(key, domain, data)
    step = 48 * 1024
    for off in range(0, len(sealed), step):
        chunk = base64.b64encode(sealed[off:off + step]).decode("ascii")
        print(prefix + tag + chunk, flush=True)
    return hashlib.sha256(data).hexdigest()

def emit_result(key, payload):
    raw_json = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    sealed = _seal(key, b"result", raw_json)
    print(prefix + "RADIANT_GATE_RESULT " + base64.b64encode(sealed).decode("ascii"), flush=True)

stage = "g1"
has_stripped = False
stripped_sha256 = ""
resp_key = None

try:
    hdr_line = sys.stdin.buffer.readline(1_000_000)
    if not hdr_line or not hdr_line.endswith(b"\\n"):
        sys.exit(2)
    req = json.loads(hdr_line.decode("utf-8"))
    resp_key = base64.b64decode(req["response_key_b64"].encode("ascii"), validate=True)
    manifest = req["manifest"]
    expected_sha256 = str(req["expected_sha256"])
    expected_code_sha256 = str(req["expected_code_sha256"])
    resumed = bool(req.get("resumed", False))
    limits = manifest["limits"]
    max_zip_mb = int(limits["max_solution_zip_mb"])
    max_unzipped_mb = int(limits["max_solution_unzipped_mb"])
    cap = max_zip_mb * 1_000_000

    parts = []
    total = 0
    while True:
        chunk = sys.stdin.buffer.read(min(256 * 1024, cap - total + 1))
        if not chunk:
            break
        parts.append(chunk)
        total += len(chunk)
        if total > cap:
            print(prefix + "RADIANT_GATE_RECEIVED", flush=True)
            raise R.SolutionRejected(R.ZIP_TOO_LARGE, f"{total} bytes, over {cap}")
    raw = b"".join(parts)
    del parts
    print(prefix + "RADIANT_GATE_RECEIVED", flush=True)

    if not resumed:
        actual_sha = "sha256:" + hashlib.sha256(raw).hexdigest()
        if actual_sha != expected_sha256:
            raise R.SolutionRejected(R.SHA256_MISMATCH, "the stored zip does not hash to the commitment")

    files = read_zip(raw, max_zip_mb=max_zip_mb, max_unzipped_mb=max_unzipped_mb)
    del raw

    if resumed and any(name == ".env" or name.endswith("/.env") for name in files):
        raise R.SolutionRejected(R.ZIP_INVALID, "stripped archive unexpectedly contains .env")

    if code_sha256(files) != expected_code_sha256:
        msg = (
            "stripped code_sha256 does not match the commitment"
            if resumed
            else "code_sha256 does not match the commitment"
        )
        raise R.SolutionRejected(R.CODE_SHA256_MISMATCH, msg)

    if not resumed:
        stripped = deterministic_zip({k: v for k, v in files.items() if k != ".env"})
        if len(stripped) > cap:
            raise R.SolutionRejected(R.ZIP_TOO_LARGE, f"stripped archive is {len(stripped)} bytes, over {cap}")
        verify_files = read_zip(stripped, max_zip_mb=max(1024, max_zip_mb), max_unzipped_mb=max(4096, max_unzipped_mb))
        if code_sha256(verify_files) != expected_code_sha256:
            raise RuntimeError("stripped zip does not match code_sha256")
        del verify_files
        stripped_sha256 = emit_stream("RADIANT_GATE_ZIP ", b"zip", resp_key, stripped)
        has_stripped = True
        del stripped

    stage = "g2_g4"
    if resumed:
        if "radiant_solution.json" not in files:
            raise R.SolutionRejected(R.MISSING_FILE, "radiant_solution.json")
        descriptor = check_descriptor(files["radiant_solution.json"].decode("utf-8"), manifest)
        emit_result(resp_key, {
            "ok": True,
            "stage": "static_ok",
            "files": {p: len(c) for p, c in sorted(files.items())},
            "descriptor": descriptor,
            "env": {},
            "has_lock": False,
            "lock_sha256": "",
            "has_stripped": False,
            "stripped_sha256": "",
        })
    else:
        report = run_static_checks_on_files(files, manifest, sha256=expected_sha256)
        lock_bytes = files["requirements.lock"]
        lock_text = lock_bytes.decode("utf-8")
        has_lock = any(line.strip() and not line.lstrip().startswith("#") for line in lock_text.splitlines())
        lock_sha256 = emit_stream("RADIANT_GATE_LOCK ", b"lock", resp_key, lock_bytes) if has_lock else ""
        emit_result(resp_key, {
            "ok": True,
            "stage": "static_ok",
            "files": report.files,
            "descriptor": report.descriptor,
            "env": report.env,
            "has_lock": has_lock,
            "lock_sha256": lock_sha256,
            "has_stripped": True,
            "stripped_sha256": stripped_sha256,
        })
except R.SolutionRejected as exc:
    if resp_key is None:
        sys.exit(2)
    emit_result(resp_key, {
        "ok": False,
        "stage": stage,
        "code": exc.code,
        "detail": exc.detail,
        "has_stripped": has_stripped,
        "stripped_sha256": stripped_sha256,
    })
except MemoryError:
    if resp_key is None:
        sys.exit(2)
    emit_result(resp_key, {
        "ok": False,
        "stage": stage,
        "code": R.UNZIPPED_TOO_LARGE,
        "detail": "archive exceeded static inspection memory limit",
        "has_stripped": has_stripped,
        "stripped_sha256": stripped_sha256,
    })
except RecursionError:
    if resp_key is None:
        sys.exit(2)
    emit_result(resp_key, {
        "ok": False,
        "stage": stage,
        "code": R.SYNTAX_ERROR,
        "detail": "source exceeded parser recursion limit",
        "has_stripped": has_stripped,
        "stripped_sha256": stripped_sha256,
    })
"""


def gate_sandbox_image(modal):
    """Minimal cached CPU image containing only hash-pinned NumPy and radiant_sdk."""
    from radiant_sdk.validate import HARNESS_REQUIREMENTS, SDK_DIR

    return (
        modal.Image.debian_slim(python_version="3.12")
        .add_local_file(str(HARNESS_REQUIREMENTS), "/tmp/harness-requirements.txt", copy=True)
        .run_commands(
            "python -m pip install --no-deps --require-hashes --only-binary=:all: --no-cache-dir "
            "-r /tmp/harness-requirements.txt && rm -f /tmp/harness-requirements.txt"
        )
        .env({"PYTHONPATH": "/opt/radiant", "PYTHONDONTWRITEBYTECODE": "1"})
        .add_local_dir(
            str(SDK_DIR),
            "/opt/radiant/radiant_sdk",
            copy=True,
            ignore=["**/__pycache__", "reference_miner", "docs", "**/*.pyc", "**/*.md"],
        )
    )


def _sanitize_gate_code(code: object) -> str:
    return code if isinstance(code, str) and code in STATIC_GATE_REASON_CODES else R.ZIP_INVALID


def _validate_host_result(
    parsed: dict[str, Any],
    *,
    manifest: dict[str, Any],
    resumed: bool,
    stripped_bytes: bytes | None,
    lock_bytes: bytes | None,
    cap_bytes: int,
    max_unzipped_bytes: int,
) -> GateInspectResult:
    if not isinstance(parsed, dict) or not isinstance(parsed.get("ok"), bool):
        raise R.InfraUnavailable(R.SANDBOX_START_FAILED, "gate sandbox emitted malformed result object")

    has_stripped = bool(parsed.get("has_stripped"))
    expected_stripped_sha = str(parsed.get("stripped_sha256") or "")
    if has_stripped:
        if stripped_bytes is None:
            raise R.InfraUnavailable(R.SANDBOX_START_FAILED, "gate sandbox omitted stripped archive stream")
        if len(stripped_bytes) > cap_bytes:
            raise R.SolutionRejected(R.ZIP_TOO_LARGE, f"stripped archive exceeds {cap_bytes} bytes")
        actual_stripped_sha = hashlib.sha256(stripped_bytes).hexdigest()
        if not expected_stripped_sha or actual_stripped_sha != expected_stripped_sha:
            raise R.InfraUnavailable(R.SANDBOX_START_FAILED, "stripped archive checksum mismatch across sandbox stream")
    else:
        stripped_bytes = None

    stage = str(parsed.get("stage") or "g1")
    if stage not in ("g1", "g2_g4", "static_ok"):
        stage = "g1"

    if not parsed["ok"]:
        code = _sanitize_gate_code(parsed.get("code"))
        detail = redact_text(str(parsed.get("detail") or "static gate check failed"))[:2000]
        return GateInspectResult(
            ok=False,
            stage="g2_g4" if stage == "g2_g4" else "g1",
            error_code=code,
            error_detail=detail,
            stripped_bytes=stripped_bytes if stage == "g2_g4" else None,
        )

    if not resumed and (not has_stripped or stripped_bytes is None):
        raise R.InfraUnavailable(
            R.SANDBOX_START_FAILED,
            "gate sandbox returned fresh static_ok without a stripped archive",
        )

    # Host-side defense-in-depth validation of the metadata returned by the sandbox
    # (zero zip decompression or untrusted code parsing on the validator host).
    raw_descriptor = parsed.get("descriptor")
    if not isinstance(raw_descriptor, dict):
        raise R.InfraUnavailable(R.SANDBOX_START_FAILED, "gate sandbox returned invalid descriptor")
    descriptor = check_descriptor(json.dumps(raw_descriptor), manifest)

    raw_files = parsed.get("files")
    if not isinstance(raw_files, dict) or any(
        not isinstance(k, str) or isinstance(v, bool) or not isinstance(v, int) or v < 0
        for k, v in raw_files.items()
    ):
        raise R.InfraUnavailable(R.SANDBOX_START_FAILED, "gate sandbox returned invalid file table")
    files = {str(k): int(v) for k, v in sorted(raw_files.items())}

    lock_text = ""
    if not resumed:
        has_lock = bool(parsed.get("has_lock"))
        expected_lock_sha = str(parsed.get("lock_sha256") or "")
        if has_lock:
            if lock_bytes is None:
                raise R.InfraUnavailable(R.SANDBOX_START_FAILED, "gate sandbox omitted requirements.lock stream")
            if len(lock_bytes) > max_unzipped_bytes:
                raise R.SolutionRejected(R.UNZIPPED_TOO_LARGE, "requirements.lock exceeds archive unzipped cap")
            if not expected_lock_sha or hashlib.sha256(lock_bytes).hexdigest() != expected_lock_sha:
                raise R.InfraUnavailable(
                    R.SANDBOX_START_FAILED,
                    "requirements.lock checksum mismatch across sandbox stream",
                )
            try:
                lock_text = lock_bytes.decode("utf-8")
            except UnicodeDecodeError:
                raise R.SolutionRejected(R.OPAQUE_BINARY, "requirements.lock is not UTF-8 text") from None
            check_lock(lock_text)
        elif isinstance(parsed.get("lock_text"), str) and parsed["lock_text"]:
            lock_text = parsed["lock_text"]
            if len(lock_text.encode("utf-8")) > max_unzipped_bytes:
                raise R.SolutionRejected(R.UNZIPPED_TOO_LARGE, "requirements.lock exceeds archive unzipped cap")
            check_lock(lock_text)

    env: dict[str, str] = {}
    if not resumed:
        raw_env = parsed.get("env")
        if not isinstance(raw_env, dict):
            raise R.InfraUnavailable(R.SANDBOX_START_FAILED, "gate sandbox returned invalid env")
        for k, v in raw_env.items():
            if not isinstance(k, str) or k not in ENV_KEYS or not isinstance(v, str):
                raise R.SolutionRejected(R.ENV_INVALID, f"unexpected env key {k!r}")
            env[k] = v
        if not HF_REPO_RE.match(env.get("HF_REPO_ID", "")):
            raise R.SolutionRejected(R.ENV_BAD_REPO, "HF_REPO_ID must be owner/name")
        if not SHA40_RE.match(env.get("HF_REVISION", "")):
            raise R.SolutionRejected(R.ENV_BAD_REVISION, "HF_REVISION must be a full 40-character commit sha")
        env.setdefault("HF_TOKEN", "")

    return GateInspectResult(
        ok=True,
        stage="static_ok",
        files=files,
        descriptor=descriptor,
        env=env,
        lock_text=lock_text,
        stripped_bytes=stripped_bytes,
    )


def _bounded_wait(sb, timeout_s: float | None = None) -> tuple[bool, BaseException | None]:
    limit = GATE_POST_EOF_WAIT_S if timeout_s is None else timeout_s
    err_box: list[BaseException] = []

    def _run() -> None:
        try:
            sb.wait(raise_on_termination=False)
        except BaseException as exc:
            err_box.append(exc)

    th = threading.Thread(target=_run, daemon=True)
    th.start()
    th.join(max(0.0, limit))
    if th.is_alive():
        return False, None
    return True, (err_box[0] if err_box else None)


def _bounded_terminate(sb, timeout_s: float | None = None) -> None:
    """Terminate a sandbox in a daemon thread so a hung terminate RPC never blocks cleanup."""
    limit = GATE_TERMINATE_TIMEOUT_S if timeout_s is None else timeout_s

    def _run() -> None:
        try:
            sb.terminate()
        except Exception:
            pass

    th = threading.Thread(target=_run, daemon=True)
    th.start()
    th.join(max(0.0, limit))


def _create_sandbox_bounded(
    modal_mod: Any,
    *,
    app_name: str,
    environment: str | None,
    timeout_s: int,
    start_timeout_s: float,
    start_deadline: float,
    token: str,
    tags: dict[str, str],
):
    """Run App.lookup + Sandbox.create within the shared startup deadline, terminating late sandboxes."""
    box: dict[str, Any] = {}
    box_lock = threading.Lock()

    def _create() -> None:
        sb_created = None
        err = None
        try:
            app = modal_mod.App.lookup(app_name, create_if_missing=True, environment_name=environment or None)
            img = gate_sandbox_image(modal_mod)
            sb_created = modal_mod.Sandbox.create(
                "python", "-P", "-c", _GATE_SANDBOX_PY,
                app=app,
                image=img,
                cpu=GATE_SANDBOX_CPU,
                memory=(GATE_SANDBOX_MEMORY_MIB, GATE_SANDBOX_MEMORY_MIB),
                block_network=True,
                timeout=int(timeout_s + start_timeout_s),
                secrets=[],
                include_oidc_identity_token=False,
                env={"RADIANT_GATE_TOKEN": token},
                tags=tags,
            )
        except BaseException as exc:
            err = exc
        terminate_now = False
        with box_lock:
            if err is not None:
                box["error"] = err
            elif box.get("abandoned"):
                terminate_now = True
            else:
                box["sb"] = sb_created
        if terminate_now and sb_created is not None:
            _bounded_terminate(sb_created)

    th = threading.Thread(target=_create, daemon=True)
    th.start()
    th.join(max(0.0, start_deadline - time.monotonic()))
    with box_lock:
        if "sb" not in box and "error" not in box:
            box["abandoned"] = True
            abandoned = True
        else:
            abandoned = False
        err = box.get("error")
        sb = box.get("sb")
    if abandoned:
        raise R.InfraUnavailable(
            R.SANDBOX_START_FAILED,
            f"static gate sandbox creation exceeded {start_timeout_s:.0f}s",
        )
    if err is not None:
        raise R.InfraUnavailable(
            R.SANDBOX_START_FAILED,
            f"could not start static gate sandbox: {type(err).__name__}: {redact_text(str(err))[:500]}",
        ) from None
    return sb


def _read_stderr_tail(sb, max_bytes: int = GATE_MAX_STDERR_BYTES, timeout_s: float = 5.0) -> str:
    from radiant_sdk.validate import _read_stderr_bounded

    box: dict[str, str] = {}

    def _run() -> None:
        try:
            lines = _read_stderr_bounded(sb.stderr, max_bytes=max_bytes, max_lines=30, max_line_chars=1024)
            box["tail"] = redact_text("\n".join(lines))
        except Exception:
            box["tail"] = ""

    th = threading.Thread(target=_run, daemon=True)
    th.start()
    th.join(max(0.0, timeout_s))
    return box.get("tail", "")


def inspect_zip_in_modal(
    zip_bytes: bytes,
    *,
    manifest: dict[str, Any],
    expected_sha256: str,
    expected_code_sha256: str,
    resumed: bool = False,
    submission_id: int | None = None,
    app_name: str | None = None,
    environment: str | None = None,
    timeout_s: int = GATE_SANDBOX_TIMEOUT_S,
    start_timeout_s: float = GATE_SANDBOX_START_TIMEOUT_S,
    modal_mod: Any = None,
) -> GateInspectResult:
    """Inspect a miner solution archive inside an isolated, offline Modal CPU sandbox."""
    if modal_mod is None:
        import modal as modal_mod

    limits = manifest["limits"]
    cap_bytes = int(limits["max_solution_zip_mb"]) * 1_000_000
    max_unzipped_bytes = int(limits["max_solution_unzipped_mb"]) * 1_000_000
    if len(zip_bytes) > cap_bytes:
        raise R.SolutionRejected(R.ZIP_TOO_LARGE, f"{len(zip_bytes)} bytes, over {cap_bytes}")

    token = secrets.token_hex(16)
    response_key = secrets.token_bytes(32)
    prefix = f"{token} "
    started_marker = prefix + GATE_STARTED_MARKER
    received_marker = prefix + GATE_RECEIVED_MARKER
    zip_prefix = prefix + GATE_ZIP_PREFIX
    lock_prefix = prefix + GATE_LOCK_PREFIX
    result_prefix = prefix + GATE_RESULT_PREFIX
    max_b64_bytes = math.ceil((cap_bytes + _SEAL_OVERHEAD_BYTES) * 4 / 3) + 65_536
    max_lock_b64_bytes = math.ceil((max_unzipped_bytes + _SEAL_OVERHEAD_BYTES) * 4 / 3) + 65_536
    max_result_b64_bytes = math.ceil((GATE_MAX_RESULT_BYTES + _SEAL_OVERHEAD_BYTES) * 4 / 3) + 64

    campaign_id = manifest.get("campaign_id")
    resolved_app_name = app_name
    if not resolved_app_name:
        if campaign_id and submission_id is not None:
            resolved_app_name = submission_app_name(str(campaign_id), submission_id, "unzip")
        else:
            resolved_app_name = "radiant-validator"

    tags: dict[str, str] = {"purpose": "radiant-static-gate"}
    if isinstance(submission_id, int) and not isinstance(submission_id, bool):
        if campaign_id and _VALID_TAG_RE.fullmatch(str(campaign_id)):
            tags["campaign_id"] = str(campaign_id)
        tags["submission_id"] = str(submission_id)

    start_deadline = time.monotonic() + start_timeout_s
    sb = _create_sandbox_bounded(
        modal_mod,
        app_name=resolved_app_name,
        environment=environment,
        timeout_s=timeout_s,
        start_timeout_s=start_timeout_s,
        start_deadline=start_deadline,
        token=token,
        tags=tags,
    )

    q: queue.Queue[str | BaseException | _StdinWriteError | None] = queue.Queue(maxsize=128)
    reader_stop = threading.Event()

    def _drain_stdout() -> None:
        try:
            for chunk in sb.stdout:
                if reader_stop.is_set():
                    break
                text = chunk if isinstance(chunk, str) else chunk.decode("utf-8", "replace")
                while not reader_stop.is_set():
                    try:
                        q.put(text, timeout=0.5)
                        break
                    except queue.Full:
                        continue
        except BaseException as exc:
            try:
                q.put(exc, timeout=1.0)
            except queue.Full:
                pass
        finally:
            try:
                q.put(None, timeout=1.0)
            except queue.Full:
                pass

    reader = threading.Thread(target=_drain_stdout, daemon=True)
    reader.start()

    writer: threading.Thread | None = None
    stdin_lock = threading.Lock()
    stdin_state: dict[str, Any] = {"done": False, "done_at": None, "error": None}
    stdin_err: BaseException | None = None
    stdin_err_deadline: float | None = None
    started = False
    input_received = False
    started_at = 0.0
    zip_b64_parts: list[str] = []
    zip_b64_bytes = 0
    lock_b64_parts: list[str] = []
    lock_b64_bytes = 0
    result_line: str | None = None
    pending_line = ""
    discard_line = False
    max_line_chars = max(max_result_b64_bytes + len(result_prefix) + 64, 128 * 1024)
    timed_out = False

    def _check_oversized_protocol_line(sample: str) -> None:
        if sample.startswith(result_prefix):
            raise R.SolutionRejected(R.ZIP_INVALID, "gate sandbox emitted oversized result")
        if sample.startswith(zip_prefix):
            raise R.SolutionRejected(R.ZIP_TOO_LARGE, "stripped archive stream chunk exceeded cap")
        if sample.startswith(lock_prefix):
            raise R.SolutionRejected(R.UNZIPPED_TOO_LARGE, "requirements.lock stream chunk exceeded cap")

    def _start_stdin_writer() -> threading.Thread:
        header = (
            json.dumps(
                {
                    "manifest": manifest,
                    "expected_sha256": expected_sha256,
                    "expected_code_sha256": expected_code_sha256,
                    "resumed": resumed,
                    "response_key_b64": base64.b64encode(response_key).decode("ascii"),
                },
                separators=(",", ":"),
                sort_keys=True,
            ).encode("utf-8")
            + b"\n"
        )

        def _feed() -> None:
            try:
                sb.stdin.write(header)
                sb.stdin.drain()
                for off in range(0, len(zip_bytes), GATE_STDIN_CHUNK_BYTES):
                    sb.stdin.write(zip_bytes[off:off + GATE_STDIN_CHUNK_BYTES])
                    sb.stdin.drain()
                sb.stdin.write_eof()
                sb.stdin.drain()
                with stdin_lock:
                    stdin_state["done"] = True
                    stdin_state["done_at"] = time.monotonic()
            except BaseException as exc:
                with stdin_lock:
                    stdin_state["error"] = exc
                try:
                    q.put(_StdinWriteError(exc), timeout=0.5)
                except queue.Full:
                    pass

        th = threading.Thread(target=_feed, daemon=True)
        th.start()
        return th

    def _handle_line(line: str) -> None:
        nonlocal started, input_received, started_at, writer, zip_b64_bytes, lock_b64_bytes, result_line
        clean = line.rstrip("\r\n")
        if not started:
            if clean.strip() == started_marker:
                started = True
                started_at = time.monotonic()
                writer = _start_stdin_writer()
            return
        if clean.strip() == received_marker:
            input_received = True
            return
        if clean.startswith(zip_prefix):
            payload = clean[len(zip_prefix):]
            if zip_b64_bytes + len(payload) > max_b64_bytes:
                raise R.SolutionRejected(R.ZIP_TOO_LARGE, "stripped archive stream exceeded cap")
            zip_b64_parts.append(payload)
            zip_b64_bytes += len(payload)
            return
        if clean.startswith(lock_prefix):
            payload = clean[len(lock_prefix):]
            if lock_b64_bytes + len(payload) > max_lock_b64_bytes:
                raise R.SolutionRejected(R.UNZIPPED_TOO_LARGE, "requirements.lock stream exceeded cap")
            lock_b64_parts.append(payload)
            lock_b64_bytes += len(payload)
            return
        if clean.startswith(result_prefix):
            payload = clean[len(result_prefix):]
            if len(payload) > max_result_b64_bytes:
                raise R.SolutionRejected(R.ZIP_INVALID, "gate sandbox emitted oversized result")
            result_line = payload

    def _decode_and_validate_result() -> GateInspectResult:
        assert result_line is not None
        try:
            sealed_result = base64.b64decode(result_line, validate=True)
            plain_result = _open_blob(response_key, b"result", sealed_result)
            parsed = json.loads(plain_result.decode("utf-8"))
        except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise R.InfraUnavailable(
                R.SANDBOX_START_FAILED,
                f"malformed or unauthenticated gate sandbox result: {exc}",
            ) from None
        stripped_bytes: bytes | None = None
        if zip_b64_parts:
            try:
                sealed_zip = base64.b64decode("".join(zip_b64_parts), validate=True)
                stripped_bytes = _open_blob(response_key, b"zip", sealed_zip)
            except ValueError as exc:
                raise R.InfraUnavailable(
                    R.SANDBOX_START_FAILED,
                    f"malformed or unauthenticated stripped archive stream: {exc}",
                ) from None
        lock_bytes: bytes | None = None
        if lock_b64_parts:
            try:
                sealed_lock = base64.b64decode("".join(lock_b64_parts), validate=True)
                lock_bytes = _open_blob(response_key, b"lock", sealed_lock)
            except ValueError as exc:
                raise R.InfraUnavailable(
                    R.SANDBOX_START_FAILED,
                    f"malformed or unauthenticated requirements.lock stream: {exc}",
                ) from None
        return _validate_host_result(
            parsed,
            manifest=manifest,
            resumed=resumed,
            stripped_bytes=stripped_bytes,
            lock_bytes=lock_bytes,
            cap_bytes=cap_bytes,
            max_unzipped_bytes=max_unzipped_bytes,
        )

    try:
        while True:
            now = time.monotonic()
            deadline = (started_at + timeout_s) if started else start_deadline
            # Only apply the short stdin-error grace window while delivery is unconfirmed and no verdict arrived.
            if stdin_err_deadline is not None and result_line is None and not input_received:
                deadline = min(deadline, stdin_err_deadline)
            left = deadline - now
            if left <= 0:
                if not started:
                    raise R.InfraUnavailable(
                        R.SANDBOX_START_FAILED,
                        f"static gate sandbox did not start within {start_timeout_s:.0f}s",
                    )
                if stdin_err is not None and result_line is None and not input_received:
                    raise R.InfraUnavailable(
                        R.SANDBOX_START_FAILED,
                        f"failed streaming archive to gate sandbox: {type(stdin_err).__name__}: "
                        f"{redact_text(str(stdin_err))[:300]}",
                    )
                timed_out = True
                break
            try:
                chunk = q.get(timeout=left)
            except queue.Empty:
                if not started:
                    raise R.InfraUnavailable(
                        R.SANDBOX_START_FAILED,
                        f"static gate sandbox did not start within {start_timeout_s:.0f}s",
                    )
                if stdin_err is not None and result_line is None and not input_received:
                    raise R.InfraUnavailable(
                        R.SANDBOX_START_FAILED,
                        f"failed streaming archive to gate sandbox: {type(stdin_err).__name__}: "
                        f"{redact_text(str(stdin_err))[:300]}",
                    )
                timed_out = True
                break
            if isinstance(chunk, _StdinWriteError):
                if stdin_err is None:
                    stdin_err = chunk.exc
                    stdin_err_deadline = time.monotonic() + GATE_STDIN_ERR_DRAIN_S
                continue
            if isinstance(chunk, BaseException):
                raise R.InfraUnavailable(
                    R.SANDBOX_START_FAILED,
                    f"static gate sandbox stream error: {type(chunk).__name__}: {redact_text(str(chunk))[:300]}",
                )
            if chunk is None:
                if pending_line and not discard_line:
                    _handle_line(pending_line)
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
                if nl == -1:
                    rem = max_line_chars - len(pending_line)
                    if rem > 0:
                        pending_line += chunk[pos:pos + rem]
                    if len(chunk) - pos > rem:
                        _check_oversized_protocol_line(pending_line)
                        pending_line = ""
                        discard_line = True
                    break
                segment = chunk[pos:nl]
                if len(pending_line) + len(segment) > max_line_chars:
                    _check_oversized_protocol_line(pending_line + segment[:len(result_prefix) + 16])
                    pending_line = ""
                else:
                    _handle_line(pending_line + segment)
                    pending_line = ""
                pos = nl + 1
                if result_line is not None:
                    break
            if result_line is not None:
                break

        # Validate and return a complete, authenticated verdict immediately without waiting on writer/stdout EOF.
        if result_line is not None:
            return _decode_and_validate_result()

        if writer is not None:
            writer.join(timeout=5.0)
        with stdin_lock:
            recorded_stdin_err = stdin_state["error"]
            stdin_done = bool(stdin_state["done"])
            stdin_done_at = stdin_state["done_at"]
        if stdin_err is None and recorded_stdin_err is not None:
            stdin_err = recorded_stdin_err
        input_delivered = input_received or stdin_done

        if stdin_err is not None and not input_received:
            raise R.InfraUnavailable(
                R.SANDBOX_START_FAILED,
                f"failed streaming archive to gate sandbox: {type(stdin_err).__name__}: "
                f"{redact_text(str(stdin_err))[:300]}",
            )

        if timed_out:
            delivered_before_deadline = input_received or (
                stdin_done and stdin_done_at is not None and stdin_done_at <= (started_at + timeout_s)
            )
            if not delivered_before_deadline:
                raise R.InfraUnavailable(
                    R.SANDBOX_START_FAILED,
                    f"archive transfer to static gate sandbox stalled past {timeout_s}s before delivery",
                )
            raise R.SolutionRejected(
                R.ZIP_INVALID,
                f"archive static inspection exceeded {timeout_s}s in sandbox",
            )

        if not started:
            raise R.InfraUnavailable(
                R.SANDBOX_START_FAILED,
                "static gate sandbox exited before start marker",
            )

        completed, wait_err = _bounded_wait(sb)
        if not completed:
            raise R.InfraUnavailable(
                R.SANDBOX_START_FAILED,
                f"static gate sandbox did not exit within {GATE_POST_EOF_WAIT_S:.0f}s after stdout EOF",
            )
        if wait_err is not None:
            if type(wait_err).__name__ == "SandboxTimeoutError" and input_delivered:
                raise R.SolutionRejected(
                    R.ZIP_INVALID,
                    f"archive static inspection exceeded {timeout_s}s in sandbox",
                )
            raise R.InfraUnavailable(
                R.SANDBOX_START_FAILED,
                f"static gate sandbox wait failed: {type(wait_err).__name__}: {redact_text(str(wait_err))[:300]}",
            )
        rc = sb.returncode

        if not input_delivered:
            raise R.InfraUnavailable(
                R.SANDBOX_START_FAILED,
                f"static gate sandbox exited (exit {rc}) before archive delivery completed",
            )

        if rc in (137, -9):
            raise R.SolutionRejected(
                R.UNZIPPED_TOO_LARGE,
                "archive exceeded static inspection sandbox memory limit",
            )
        if rc != 0:
            tail = _read_stderr_tail(sb)
            detail = f"archive static inspection failed in sandbox (exit {rc})"
            if tail:
                detail += f": {tail[-500:]}"
            raise R.SolutionRejected(R.ZIP_INVALID, detail)

        raise R.InfraUnavailable(R.SANDBOX_START_FAILED, "static gate sandbox exited without a result")
    finally:
        reader_stop.set()
        _bounded_terminate(sb)
        reader.join(timeout=2.0)
