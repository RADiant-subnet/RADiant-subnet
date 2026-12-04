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
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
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
    "MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET", "MODAL_PROFILE", "MODAL_ENVIRONMENT", "MODAL_CONFIG_PATH",
    "SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY",
})


def _child_env(environ: dict[str, str] | None = None) -> dict[str, str]:
    """Minimal environment for the build child: Modal + system vars only, no DB/S3/HF secrets."""
    src = os.environ if environ is None else environ
    return {k: v for k, v in src.items() if k in _CHILD_ENV_ALLOW}


@dataclass(frozen=True)
class Built:
    image_id: str
    log: str
    seconds: float


def _tail(text: str) -> str:
    return text if len(text) <= MAX_LOG_BYTES else "[earlier output trimmed]\n" + text[-MAX_LOG_BYTES:]


def build_image(code_dir: Path, weights_dir: Path, timeout_s: float, *, app_name: str = "radiant-validator",
                environment: str | None = None) -> Built:
    spec = {"code_dir": str(code_dir), "weights_dir": str(weights_dir), "app_name": app_name,
            "environment": environment or None}
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(spec, f)
    t0 = time.monotonic()
    deadline = t0 + timeout_s
    proc = subprocess.Popen([sys.executable, "-m", "build.modal_image", f.name], stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, start_new_session=True,
                            env=_child_env(), cwd=str(Path(__file__).resolve().parents[1]))
    chunks: deque[str] = deque()
    buf_len = 0
    trimmed = False
    ids: list[str] = []

    def _drain_stdout() -> None:
        nonlocal buf_len, trimmed
        assert proc.stdout is not None
        line_buf = ""
        skip_line = False
        try:
            while True:
                chunk = proc.stdout.read(8192)
                if not chunk:
                    break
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
        raise R.SolutionRejected(R.BUILD_TIMEOUT, f"image build exceeded {timeout_s:.0f}s") from None
    finally:
        os.unlink(f.name)
    out = "".join(chunks)
    log = redact_text(("[earlier output trimmed]\n" + out) if trimmed else _tail(out))
    if proc.returncode == INFRA_EXIT_CODE:
        last = redact_text("\n".join(out.strip().splitlines()[-15:]))
        raise R.InfraUnavailable(R.BUILD_INFRA_ERROR, f"Modal build infrastructure error: {last[-1500:]}")
    if proc.returncode != 0 or not ids:
        last = redact_text("\n".join(out.strip().splitlines()[-15:]))
        raise R.SolutionRejected(R.BUILD_FAILED, f"exit {proc.returncode}: {last[-1500:]}")
    return Built(ids[-1], log, time.monotonic() - t0)


def _child(spec_path: str) -> int:
    import modal

    from radiant_sdk.validate import solution_image

    spec = json.loads(Path(spec_path).read_text())
    code_dir, weights_dir = Path(spec["code_dir"]), Path(spec["weights_dir"])
    lock = (code_dir / "requirements.lock").read_text()
    try:
        app = modal.App.lookup(spec["app_name"], create_if_missing=True, environment_name=spec["environment"])
        image = solution_image(modal, code_dir, weights_dir, lock)
        with modal.enable_output():
            built = image.build(app)
    except Exception as exc:
        if type(exc).__name__ in _MODAL_INFRA_EXC or isinstance(exc, (ConnectionError, TimeoutError, OSError)):
            print(f"modal infra error: {type(exc).__name__}: {exc}", flush=True)
            return INFRA_EXIT_CODE
        raise
    print(IMAGE_PREFIX + built.object_id, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(_child(sys.argv[1]))
