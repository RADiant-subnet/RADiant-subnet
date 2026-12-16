"""Gate g7: build a solution's Modal image in a killable child process.

The parent (``build_image``) runs ``python -m build.modal_image SPEC.json``
and kills its whole process group when ``modal_build_timeout_s`` passes, so a
hostile build can't run on past its deadline (an in-process
build can't be stopped). The child builds the image the SDK builds for
``validate`` (same layers, same base), with the code minus .env and the
weights from g5, and prints ``RADIANT_IMAGE_ID <id>``. Its whole output is
the build log shown to the miner.
"""

from __future__ import annotations

from collections import deque
import contextlib
import json
import os
import re
import secrets
import signal
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
from dataclasses import dataclass
from pathlib import Path

from radiant_sdk import reasons as R
from radiant_sdk.redact import redact_text

IMAGE_PREFIX = "RADIANT_IMAGE_ID "
MAX_LOG_BYTES = 200_000
INFRA_EXIT_CODE = 75  # EX_TEMPFAIL: Modal auth/network/service outage, never the miner's fault
_MODAL_INFRA_EXC = frozenset({
    "AuthError", "ConnectionError", "TimeoutError", "InternalError", "ServiceError",
    "ResourceExhaustedError", "RemoteError", "ServerError", "UnavailableError",
})
_CHILD_ENV_ALLOW = frozenset({
    "PATH", "HOME", "USER", "TMPDIR", "TEMP", "TMP", "LANG", "LC_ALL", "PYTHONPATH",
    "MODAL_PROFILE", "MODAL_ENVIRONMENT", "MODAL_CONFIG_PATH",
    "SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY",
})
_TOML_BARE_KEY = re.compile(r"^[A-Za-z0-9_-]+$")


def _child_env(environ: dict[str, str] | None = None, *, modal_config_path: str | None = None) -> dict[str, str]:
    """Minimal environment for the build child: system vars + MODAL_CONFIG_PATH, no raw tokens or worker secrets."""
    src = os.environ if environ is None else environ
    env = {k: v for k, v in src.items() if k in _CHILD_ENV_ALLOW}
    if modal_config_path is not None:
        env["MODAL_CONFIG_PATH"] = modal_config_path
    return env


def _write_modal_config(environ: dict[str, str] | None = None) -> str | None:
    """Write Modal token credentials from environ to a mode-0600 TOML file, or None if unset."""
    src = os.environ if environ is None else environ
    token_id = src.get("MODAL_TOKEN_ID", "")
    token_secret = src.get("MODAL_TOKEN_SECRET", "")
    if not token_id and not token_secret:
        return None
    profile = src.get("MODAL_PROFILE") or "default"
    section_key = profile if _TOML_BARE_KEY.fullmatch(profile) else json.dumps(profile)
    lines = [f"[{section_key}]", "active = true"]
    if token_id:
        lines.append(f"token_id = {json.dumps(token_id)}")
    if token_secret:
        lines.append(f"token_secret = {json.dumps(token_secret)}")
    with tempfile.NamedTemporaryFile("w", prefix="radiant-modal-", suffix=".toml", delete=False) as f:
        os.chmod(f.name, 0o600)
        f.write("\n".join(lines) + "\n")
        return f.name


def _read_modal_credentials(config_path: str, profile: str | None = None) -> tuple[str, str] | None:
    """Read (token_id, token_secret) from a Modal TOML config file."""
    path = Path(config_path)
    if not path.is_file():
        return None
    with path.open("rb") as f:
        data = tomllib.load(f)
    section: dict | None = None
    if profile:
        cand = data.get(profile)
        if isinstance(cand, dict):
            section = cand
    else:
        for val in data.values():
            if isinstance(val, dict) and val.get("active") is True:
                section = val
                break
        if section is None:
            cand = data.get("default")
            if isinstance(cand, dict):
                section = cand
    if not section:
        return None
    token_id = section.get("token_id")
    token_secret = section.get("token_secret")
    if isinstance(token_id, str) and token_id and isinstance(token_secret, str) and token_secret:
        return token_id, token_secret
    return None


@dataclass(frozen=True)
class Built:
    image_id: str
    log: str
    seconds: float


def _tail(text: str) -> str:
    return text if len(text) <= MAX_LOG_BYTES else "[earlier output trimmed]\n" + text[-MAX_LOG_BYTES:]


def _format_output(chunks: deque[str], *, trimmed: bool, hf_infra_marker: str) -> tuple[str, str]:
    out = "".join(chunks)
    if hf_infra_marker:
        out = out.replace(hf_infra_marker, "[HF_INFRA]")
    log = redact_text(("[earlier output trimmed]\n" + out) if trimmed else _tail(out))
    return out, log


class _CountingStream:
    """Forwards writes to an underlying stream while counting non-whitespace characters written."""

    def __init__(self, stream) -> None:
        self._stream = stream
        self.chars_written = 0

    def write(self, data: str) -> int:
        if data:
            self.chars_written += len(data.strip())
        return self._stream.write(data)

    def flush(self) -> None:
        self._stream.flush()

    def isatty(self) -> bool:
        return False

    def __getattr__(self, name: str):
        return getattr(self._stream, name)


def _fetch_failed_image_logs(image) -> str:
    """Best-effort fetch of the failed layer's build logs (covers cached failed Modal layers)."""
    logs_mgr = getattr(image, "logs", None)
    fetch = getattr(logs_mgr, "fetch", None)
    if not callable(fetch):
        return ""
    parts: list[str] = []
    total = 0
    try:
        for entry in fetch(layers=1):
            msg = getattr(entry, "message", None)
            if isinstance(msg, str) and msg:
                parts.append(msg)
                total += len(msg)
                if total >= MAX_LOG_BYTES:
                    break
    except Exception:
        return ""
    return "".join(parts)


def build_image(
    code_dir: Path | None,
    weights_dir: Path | None,
    timeout_s: float,
    *,
    app_name: str = "radiant-validator",
    environment: str | None = None,
    weights_spec: dict | None = None,
    hf_token: str = "",
    code_zip: Path | None = None,
    code_zip_bytes: bytes | None = None,
    lock_text: str | None = None,
    expected_code_sha256: str = "",
    max_zip_mb: int = 64,
    max_unzipped_mb: int = 256,
) -> Built:
    if code_dir is None and code_zip is None and code_zip_bytes is None:
        raise ValueError("build_image requires code_dir, code_zip, or code_zip_bytes")
    hf_infra_marker = f"RADIANT_HF_INFRA_{secrets.token_hex(12)}" if weights_spec is not None else ""
    spec_path: str | None = None
    cred_path: str | None = None
    temp_code_zip: str | None = None
    try:
        resolved_code_zip = str(code_zip) if code_zip is not None else None
        if code_zip_bytes is not None:
            with tempfile.NamedTemporaryFile("wb", prefix="radiant-code-", suffix=".zip", delete=False) as zf:
                temp_code_zip = zf.name
                os.chmod(zf.name, 0o600)
                zf.write(code_zip_bytes)
                resolved_code_zip = zf.name
        spec = {
            "code_dir": str(code_dir) if code_dir is not None else None,
            "code_zip": resolved_code_zip,
            "lock_text": lock_text,
            "expected_code_sha256": expected_code_sha256,
            "max_zip_mb": int(max_zip_mb),
            "max_unzipped_mb": int(max_unzipped_mb),
            "weights_dir": str(weights_dir) if weights_dir is not None else None,
            "weights_spec": weights_spec,
            "hf_token": hf_token or "",
            "hf_infra_marker": hf_infra_marker,
            "app_name": app_name,
            "environment": environment or None,
        }
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            os.chmod(f.name, 0o600)
            json.dump(spec, f)
            spec_path = f.name
        cred_path = _write_modal_config()
        t0 = time.monotonic()
        deadline = t0 + timeout_s
        proc = subprocess.Popen([sys.executable, "-u", "-m", "build.modal_image", spec_path], stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, start_new_session=True,
                                env=_child_env(modal_config_path=cred_path),
                                cwd=str(Path(__file__).resolve().parents[1]))
        chunks: deque[str] = deque()
        buf_len = 0
        trimmed = False
        ids: list[str] = []
        hf_infra_hit = False

        def _drain_stdout() -> None:
            nonlocal buf_len, trimmed, hf_infra_hit
            assert proc.stdout is not None
            line_buf = ""
            skip_line = False
            prev_tail = ""
            try:
                while True:
                    chunk = proc.stdout.read(8192)
                    if not chunk:
                        break
                    if hf_infra_marker and not hf_infra_hit:
                        if hf_infra_marker in (prev_tail + chunk):
                            hf_infra_hit = True
                        prev_tail = (prev_tail + chunk)[-len(hf_infra_marker):]
                    chunks.append(chunk)
                    buf_len += len(chunk)
                    while buf_len > MAX_LOG_BYTES:
                        excess = buf_len - MAX_LOG_BYTES
                        if len(chunks[0]) <= excess:
                            buf_len -= len(chunks.popleft())
                        else:
                            chunks[0] = chunks[0][excess:]
                            buf_len -= excess
                        trimmed = True
                    pos = 0
                    while pos < len(chunk):
                        nl = chunk.find("\n", pos)
                        if skip_line:
                            if nl == -1:
                                break
                            skip_line = False
                            pos = nl + 1
                            continue
                        part = chunk[pos:] if nl == -1 else chunk[pos:nl]
                        line_buf += part
                        if nl != -1:
                            line = line_buf.rstrip("\r")
                            if line.startswith(IMAGE_PREFIX):
                                ids.append(line[len(IMAGE_PREFIX):].strip())
                            line_buf = ""
                            pos = nl + 1
                        else:
                            if len(line_buf) >= len(IMAGE_PREFIX) and not line_buf.startswith(IMAGE_PREFIX):
                                line_buf = ""
                                skip_line = True
                            elif len(line_buf) > 4096:
                                line_buf = line_buf[:4096]
                            break
                if line_buf:
                    line = line_buf.rstrip("\r")
                    if line.startswith(IMAGE_PREFIX):
                        ids.append(line[len(IMAGE_PREFIX):].strip())
            finally:
                proc.stdout.close()

        reader = threading.Thread(target=_drain_stdout, daemon=True)
        reader.start()
        try:
            proc.wait(timeout=timeout_s)
            remaining = max(5.0, deadline - time.monotonic())
            reader.join(timeout=remaining)
            if reader.is_alive():
                raise subprocess.TimeoutExpired(proc.args, timeout_s)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
            reader.join(timeout=5.0)
            _, partial_log = _format_output(chunks, trimmed=trimmed, hf_infra_marker=hf_infra_marker)
            timeout_msg = f"image build exceeded {timeout_s:.0f}s"
            full_log = f"{partial_log}\n{timeout_msg}" if partial_log.strip() else timeout_msg
            raise R.SolutionRejected(R.BUILD_TIMEOUT, timeout_msg, log=full_log) from None
    finally:
        for path in (spec_path, cred_path, temp_code_zip):
            if path is not None:
                try:
                    os.unlink(path)
                except FileNotFoundError:
                    pass
    out, log = _format_output(chunks, trimmed=trimmed, hf_infra_marker=hf_infra_marker)
    if proc.returncode == INFRA_EXIT_CODE or (proc.returncode != 0 and hf_infra_hit):
        last = redact_text("\n".join(out.strip().splitlines()[-15:]))
        raise R.InfraUnavailable(R.BUILD_INFRA_ERROR, f"Modal build infrastructure error: {last[-1500:]}")
    if proc.returncode != 0 or not ids:
        last = redact_text("\n".join(out.strip().splitlines()[-15:]))
        detail = f"exit {proc.returncode}: {last[-1500:]}"
        raise R.SolutionRejected(R.BUILD_FAILED, detail, log=log or detail)
    return Built(ids[-1], log, time.monotonic() - t0)


def _child(spec_path: str) -> int:
    import modal

    from radiant_sdk.validate import solution_image

    spec = json.loads(Path(spec_path).read_text())
    code_dir = Path(spec["code_dir"]) if spec.get("code_dir") else None
    code_zip = Path(spec["code_zip"]) if spec.get("code_zip") else None
    weights_dir = Path(spec["weights_dir"]) if spec.get("weights_dir") else None
    weights_spec = spec.get("weights_spec")
    hf_token = spec.get("hf_token") or ""
    hf_infra_marker = spec.get("hf_infra_marker") or ""
    if spec.get("lock_text") is not None:
        lock = str(spec["lock_text"])
    elif code_dir is not None:
        lock = (code_dir / "requirements.lock").read_text()
    else:
        lock = ""
    config_path = os.environ.get("MODAL_CONFIG_PATH")
    try:
        creds = _read_modal_credentials(config_path, os.environ.get("MODAL_PROFILE")) if config_path else None
        client_ctx = modal.Client.from_credentials(*creds) if creds else contextlib.nullcontext(None)
        with client_ctx as client, tempfile.TemporaryDirectory(prefix="radiant-wspec-") as wspec_dir:
            app = modal.App.lookup(
                spec["app_name"],
                client=client,
                create_if_missing=True,
                environment_name=spec["environment"],
            )
            extra: dict[str, object] = {}
            if code_zip is not None:
                extra.update({
                    "code_zip": code_zip,
                    "expected_code_sha256": str(spec.get("expected_code_sha256") or ""),
                    "max_zip_mb": int(spec.get("max_zip_mb") or 64),
                    "max_unzipped_mb": int(spec.get("max_unzipped_mb") or 256),
                    "spec_dir": Path(wspec_dir),
                })
            if weights_spec is not None:
                image = solution_image(
                    modal,
                    code_dir,
                    None,
                    lock,
                    weights_spec=weights_spec,
                    hf_token=hf_token,
                    hf_infra_marker=hf_infra_marker,
                    spec_dir=Path(wspec_dir),
                    **{k: v for k, v in extra.items() if k != "spec_dir"},
                )
            elif extra:
                image = solution_image(modal, code_dir, weights_dir, lock, **extra)
            else:
                image = solution_image(modal, code_dir, weights_dir, lock)
            tee = _CountingStream(sys.stdout)
            try:
                with contextlib.redirect_stdout(tee), modal.enable_output():
                    built = image.build(app)
            except Exception as exc:
                if type(exc).__name__ != "ImageBuildError":
                    raise
                fetched = _fetch_failed_image_logs(image) if tee.chars_written == 0 else ""
                if fetched:
                    print(fetched, end="" if fetched.endswith("\n") else "\n", flush=True)
                if hf_infra_marker and (hf_infra_marker in str(exc) or hf_infra_marker in fetched):
                    print(f"modal infra error: {type(exc).__name__}: {exc}", flush=True)
                    return INFRA_EXIT_CODE
                print(f"{type(exc).__name__}: {exc}", flush=True)
                sys.stderr.flush()
                return 1
    except Exception as exc:
        if (
            type(exc).__name__ in _MODAL_INFRA_EXC
            or isinstance(exc, (ConnectionError, TimeoutError, OSError))
            or (hf_infra_marker and hf_infra_marker in str(exc))
        ):
            print(f"modal infra error: {type(exc).__name__}: {exc}", flush=True)
            return INFRA_EXIT_CODE
        raise
    print(IMAGE_PREFIX + built.object_id, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(_child(sys.argv[1]))
