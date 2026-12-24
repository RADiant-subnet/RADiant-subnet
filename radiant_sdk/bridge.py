"""Pure-stdlib root netns bridge for isolated R6 Miner Sandboxes (Option B).

Runs directly under ``/usr/local/bin/python -S -P /opt/radiant/radiant_sdk/bridge.py``
(zero third-party imports, zero ``site-packages``/``.pth`` loading, injected in the
final root-owned Modal image layer AFTER unprivileged ``nobody`` installs miner wheels).

Responsibilities (strictly minimal trusted surface):
  1. Bind HTTP/1.1 Keep-Alive on ``0.0.0.0:8000`` guarded by a per-sandbox 256-bit
     Bearer token (``RADIANT_INFERENCE_TOKEN``) and emit ``STARTED_MARKER`` once ready.
  2. On ``POST /load`` (or ``--auto-load``), spawn the untrusted miner worker
     (``/opt/miner-venv/bin/python -P -m radiant_sdk.harness --_serve-worker``) as
     unprivileged ``nobody:nogroup`` inside a fresh interface-less Linux network
     namespace (``unshare(CLONE_NEWUSER | CLONE_NEWNET)``) — blocking IPv4, IPv6,
     cloud metadata, and Modal's internal DNS resolver ``172.21.0.1:53``.
  3. Relay single ``POST /inference`` request bodies 1-at-a-time over an inherited
     ``AF_UNIX`` ``socketpair`` FD (length-prefixed, zero ``/dev/shm`` temp files,
     64 KiB worker response cap) and return the worker's response to the Coordinator.

All timing (``host_load_s``, ``host_eval_s``), billing (``cost_usd``), output validation,
drift checks, and timeouts are measured externally by the clean CPU Coordinator Sandbox.
"""

from __future__ import annotations

import argparse
import ctypes
import hmac
import http.server
import json
import math
import os
import pwd
import shutil
import signal
import socket
import socketserver
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

BRIDGE_HEADER = "X-Radiant-Bridge"
STARTED_MARKER = "RADIANT_HARNESS_STARTED"
DEFAULT_INFERENCE_PORT = 8000
MAX_INFERENCE_BODY_BYTES = 96 * 1024 * 1024  # 96 MiB cap for base64 JSON envelope
MAX_WORKER_RESPONSE_BYTES = 65_536           # 64 KiB cap on worker IPC response frames
MAX_TRAILER_BYTES = 16 * 1024
DEFAULT_SOCKET_TIMEOUT_S = 120.0
_INFERENCE_TOKEN_ENV = "RADIANT_INFERENCE_TOKEN"

_ALLOWED_REASON_CODES = frozenset({
    "IMPORT_FAILED",
    "INIT_FAILED",
    "LOAD_TIMEOUT",
    "LOAD_CRASH",
    "EVAL_TIMEOUT",
    "EVAL_CRASH",
    "BAD_OUTPUT",
    "SCORE_DRIFT",
    "SANDBOX_FAILED",
})

_FORBIDDEN_WORKER_ENV = frozenset({
    "RADIANT_INFERENCE_TOKEN",
    "RADIANT_PROTO_TOKEN",
    "RADIANT_STARTUP_WAIT_S",
    "HF_TOKEN",
    "HF_PIN_TOKEN",
    "DATAHIVE_API_KEY",
    "MODAL_TOKEN_ID",
    "MODAL_TOKEN_SECRET",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "DATABASE_URL",
})


def _sanitize_reason(code: Any, default: str = "EVAL_CRASH") -> str:
    if isinstance(code, str):
        up = code.strip().upper()
        if up in _ALLOWED_REASON_CODES:
            return up
    if isinstance(default, str):
        up_def = default.strip().upper()
        if up_def in _ALLOWED_REASON_CODES:
            return up_def
    return "EVAL_CRASH"


_LIBC: Any = None


def _init_libc() -> Any:
    """Pre-load libc once on Linux before HTTP threads spawn (avoids post-fork dlopen deadlock)."""
    global _LIBC
    if _LIBC is None and sys.platform.startswith("linux"):
        _LIBC = ctypes.CDLL("libc.so.6", use_errno=True)
    return _LIBC


def _harden_parent_process() -> None:
    """Set PR_SET_DUMPABLE=0 on Linux so worker code cannot inspect /proc/<ppid>."""
    if not sys.platform.startswith("linux"):
        return
    try:
        PR_SET_DUMPABLE = 4
        libc = _init_libc()
        if libc is not None:
            libc.prctl(PR_SET_DUMPABLE, 0, 0, 0, 0)
    except OSError:
        pass


def _ensure_world_readable(root: Path) -> None:
    """Ensure ``nobody`` can traverse and read staged solution/weights/SDK trees (symlink-safe)."""
    if not root.exists() or root.is_symlink():
        return
    try:
        st = root.lstat()
        if stat.S_ISDIR(st.st_mode):
            os.chmod(root, (st.st_mode | 0o555) & ~0o022)
        elif stat.S_ISREG(st.st_mode):
            os.chmod(root, (st.st_mode | 0o444) & ~0o022)
    except OSError:
        return
    if not root.is_dir():
        return
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        for d in dirnames:
            p = os.path.join(dirpath, d)
            if not os.path.islink(p):
                try:
                    os.chmod(p, (os.lstat(p).st_mode | 0o555) & ~0o022)
                except OSError:
                    pass
        for f in filenames:
            p = os.path.join(dirpath, f)
            if not os.path.islink(p):
                try:
                    os.chmod(p, (os.lstat(p).st_mode | 0o444) & ~0o022)
                except OSError:
                    pass


def _unprivileged_worker_ids() -> tuple[int, int] | None:
    """Return ``(uid, gid)`` for ``nobody`` when running as root on POSIX."""
    if os.name != "posix" or os.geteuid() != 0:
        return None
    try:
        pw = pwd.getpwnam("nobody")
        return int(pw.pw_uid), int(pw.pw_gid)
    except KeyError:
        return 65534, 65534


def _isolate_worker_netns() -> None:
    """Place the untrusted miner worker into an empty Linux network namespace (zero DNS/egress)."""
    if not sys.platform.startswith("linux"):
        return
    CLONE_NEWUSER = 0x10000000
    CLONE_NEWNET = 0x40000000
    libc = _LIBC if _LIBC is not None else ctypes.CDLL("libc.so.6", use_errno=True)
    if libc.unshare(CLONE_NEWUSER | CLONE_NEWNET) != 0:
        err = ctypes.get_errno()
        try:
            os.write(
                2,
                f"bridge isolation failed: unshare(CLONE_NEWUSER|CLONE_NEWNET) failed (errno={err})\n".encode("ascii", "replace"),
            )
        except OSError:
            pass
        os._exit(2)


def _build_netns_probe_code() -> str:
    """Return valid Python source that verifies ``172.21.0.1:53`` is unreachable inside the isolated netns."""
    return (
        "import socket, sys\n"
        "s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)\n"
        "s.settimeout(0.5)\n"
        "try:\n"
        "    s.connect(('172.21.0.1', 53))\n"
        "    sys.exit('unexpected route to 172.21.0.1:53 inside isolated netns')\n"
        "except OSError:\n"
        "    sys.exit(0)\n"
        "finally:\n"
        "    s.close()\n"
    )


def _probe_worker_netns_available(unpriv: tuple[int, int] | None) -> tuple[bool, str]:
    """Verify ``unshare(CLONE_NEWUSER|CLONE_NEWNET)`` succeeds using trusted ``sys.executable -S -P``."""
    if not sys.platform.startswith("linux"):
        return True, ""
    probe_code = _build_netns_probe_code()
    popen_kwargs: dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
        "close_fds": True,
        "start_new_session": True,
        "preexec_fn": _isolate_worker_netns,
    }
    if unpriv is not None:
        popen_kwargs["user"] = unpriv[0]
        popen_kwargs["group"] = unpriv[1]
        popen_kwargs["extra_groups"] = []
    try:
        res = subprocess.run(
            [sys.executable, "-S", "-P", "-c", probe_code],
            timeout=10.0,
            **popen_kwargs,
        )
    except Exception as exc:
        return False, f"netns probe error: {exc}"
    if res.returncode != 0:
        detail = (res.stderr or res.stdout or "").strip()[-300:]
        return False, f"netns probe exited {res.returncode}: {detail}"
    return True, ""


def _probe_gpu_name(device: str) -> tuple[str, str | None]:
    """Resolve ``('cuda'|'cpu', observed_gpu_name)`` without importing torch or numpy."""
    if device == "cpu":
        return "cpu", None
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        if res.returncode == 0:
            lines = [ln.strip() for ln in (res.stdout or "").splitlines() if ln.strip()]
            if lines:
                return "cuda", lines[0]
    except (OSError, subprocess.SubprocessError):
        pass
    return ("cuda" if device == "cuda" else "cpu"), None


def _kill_worker_tree(proc: subprocess.Popen | None, worker_uid: int | None) -> None:
    """Terminate the worker process group and any extra processes owned by ``worker_uid`` on Linux."""
    if proc is not None:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            try:
                proc.kill()
            except OSError:
                pass
        try:
            proc.wait(timeout=3.0)
        except Exception:
            pass
    if worker_uid is not None and sys.platform.startswith("linux"):
        my_pid = os.getpid()
        proc_root = Path("/proc")
        if proc_root.is_dir():
            for entry in proc_root.iterdir():
                if not entry.name.isdigit():
                    continue
                pid = int(entry.name)
                if pid <= 1 or pid == my_pid:
                    continue
                try:
                    st = os.stat(entry)
                except OSError:
                    continue
                if st.st_uid == worker_uid:
                    try:
                        os.kill(pid, signal.SIGKILL)
                    except OSError:
                        pass


def _send_frame(sock: socket.socket, payload: bytes) -> None:
    sock.sendall(struct.pack("!I", len(payload)) + payload)


def _recv_exact(sock: socket.socket, n: int) -> bytes | None:
    chunks: list[bytes] = []
    got = 0
    while got < n:
        part = sock.recv(n - got)
        if not part:
            return None
        chunks.append(part)
        got += len(part)
    return b"".join(chunks)


def _recv_frame(sock: socket.socket, max_bytes: int) -> bytes | None:
    hdr = _recv_exact(sock, 4)
    if hdr is None:
        return None
    (length,) = struct.unpack("!I", hdr)
    if length > max_bytes:
        raise ValueError(f"worker IPC frame {length} bytes exceeds limit {max_bytes}")
    if length == 0:
        return b""
    return _recv_exact(sock, length)


class _BridgeRuntime:
    """Manages one netns-isolated miner worker subprocess connected via an AF_UNIX socketpair."""

    def __init__(
        self,
        *,
        worker_python: str,
        solution_dir: str,
        weights_dir: str,
        labels: tuple[str, ...],
        decimals: int,
        resolved_device: str,
        observed_gpu: str | None,
        load_timeout_s: float,
        eval_timeout_s: float,
        require_netns: bool,
        unpriv: tuple[int, int] | None,
        sdk_root: str,
    ) -> None:
        self._worker_python = worker_python
        self._solution_dir = solution_dir
        self._weights_dir = weights_dir
        self._labels = labels
        self._decimals = int(decimals)
        self._resolved_device = resolved_device
        self._observed_gpu = observed_gpu
        self._load_timeout_s = max(1.0, float(load_timeout_s))
        self._eval_timeout_s = max(1.0, float(eval_timeout_s))
        self._require_netns = require_netns
        self._unpriv = unpriv
        self._sdk_root = sdk_root

        self._state_lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._state: str = "idle"  # idle | loading | ready | failed | shutting_down
        self._fail_code: str | None = None
        self._fail_detail: str = ""
        self._proc: subprocess.Popen | None = None
        self._sock: socket.socket | None = None
        self._worker_home: str | None = None
        self._server: http.server.HTTPServer | None = None
        self._slow_requests: dict[str, float] = {}
        self._active_request: tuple[str, float] | None = None

    def attach_server(self, server: http.server.HTTPServer) -> None:
        self._server = server

    def _detach_worker_locked(self) -> tuple[socket.socket | None, subprocess.Popen | None, str | None]:
        sock, self._sock = self._sock, None
        proc, self._proc = self._proc, None
        home, self._worker_home = self._worker_home, None
        return sock, proc, home

    def _cleanup_worker_resources(
        self,
        sock: socket.socket | None,
        proc: subprocess.Popen | None,
        home: str | None,
    ) -> None:
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass
        _kill_worker_tree(proc, self._unpriv[0] if self._unpriv else None)
        # In ephemeral isolated Modal sandboxes (--require-netns), container teardown wipes
        # overlayfs on exit; skipping shutil.rmtree prevents an inode-flood DoS in $TMPDIR
        # from stalling error/shutdown responses past the proxy timeout.
        if home and not self._require_netns:
            shutil.rmtree(home, ignore_errors=True)

    def _mark_failed(self, code: str, detail: str) -> tuple[str, str]:
        safe_code = _sanitize_reason(code, default="EVAL_CRASH")
        safe_detail = str(detail or safe_code)[:500]
        with self._state_lock:
            if self._state != "shutting_down":
                self._state = "failed"
                self._fail_code = safe_code
                self._fail_detail = safe_detail
            sock, proc, home = self._detach_worker_locked()
        self._cleanup_worker_resources(sock, proc, home)
        return safe_code, safe_detail

    def health_response(self) -> tuple[int, dict[str, Any]]:
        with self._state_lock:
            state = self._state
            code = self._fail_code
            detail = self._fail_detail
        if state == "ready":
            body: dict[str, Any] = {
                "status": "ok",
                "ready": True,
                "labels": list(self._labels),
            }
            if self._observed_gpu:
                body["observed_gpu"] = self._observed_gpu
            return 200, body
        if state in ("idle", "loading"):
            return 503, {"status": state, "ready": False}
        if state == "shutting_down":
            return 503, {"status": "shutting_down", "ready": False}
        return 500, {
            "status": "failed",
            "ready": False,
            "reason_code": code or "EVAL_CRASH",
            "error": detail or "miner worker failed",
        }

    def trigger_load(self) -> tuple[int, dict[str, Any]]:
        should_spawn = False
        already_ready = False
        with self._state_lock:
            if self._state == "ready":
                already_ready = True
            elif self._state == "failed":
                return 500, {
                    "status": "failed",
                    "ready": False,
                    "reason_code": self._fail_code or "LOAD_CRASH",
                    "error": self._fail_detail or "miner load failed",
                }
            elif self._state == "shutting_down":
                return 503, {"status": "shutting_down", "ready": False}
            elif self._state == "idle":
                self._state = "loading"
                should_spawn = True
        if already_ready:
            return self.health_response()
        if should_spawn:
            threading.Thread(target=self._run_load, daemon=True).start()
        return 202, {"status": "loading", "ready": False}

    def _run_load(self) -> None:
        parent_sock: socket.socket | None = None
        child_sock: socket.socket | None = None
        worker_home: str | None = None
        proc: subprocess.Popen | None = None
        try:
            parent_sock, child_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
            child_fd = child_sock.fileno()
            os.set_inheritable(child_fd, True)

            child_env = {
                k: v for k, v in os.environ.items()
                if k not in _FORBIDDEN_WORKER_ENV
            }
            existing_pp = [p for p in child_env.get("PYTHONPATH", "").split(os.pathsep) if p]
            if self._sdk_root not in existing_pp:
                existing_pp.insert(0, self._sdk_root)
            child_env["PYTHONPATH"] = os.pathsep.join(existing_pp)
            child_env["PYTHONDONTWRITEBYTECODE"] = "1"

            worker_home = tempfile.mkdtemp(prefix="radiant-worker-")
            if self._unpriv is not None:
                os.chown(worker_home, self._unpriv[0], self._unpriv[1])
            os.chmod(worker_home, 0o700)
            child_env["HOME"] = worker_home
            child_env["TMPDIR"] = worker_home
            child_env["XDG_CACHE_HOME"] = worker_home
            child_env["TORCH_HOME"] = worker_home

            cmd = [
                self._worker_python, "-P", "-m", "radiant_sdk.harness", "--_serve-worker",
                str(child_fd),
                "--solution", self._solution_dir,
                "--weights", self._weights_dir,
                "--labels", ",".join(self._labels),
                "--decimals", str(self._decimals),
                "--device", self._resolved_device,
            ]
            popen_kwargs: dict[str, Any] = {
                "stdin": subprocess.DEVNULL,
                "stdout": subprocess.DEVNULL,
                "stderr": subprocess.DEVNULL if self._require_netns else None,
                "close_fds": True,
                "pass_fds": (child_fd,),
                "start_new_session": True,
                "env": child_env,
            }
            if self._unpriv is not None:
                popen_kwargs["user"] = self._unpriv[0]
                popen_kwargs["group"] = self._unpriv[1]
                popen_kwargs["extra_groups"] = []
            if self._require_netns and sys.platform.startswith("linux"):
                popen_kwargs["preexec_fn"] = _isolate_worker_netns

            proc = subprocess.Popen(cmd, **popen_kwargs)
            child_sock.close()
            child_sock = None

            with self._state_lock:
                if self._state == "shutting_down":
                    _kill_worker_tree(proc, self._unpriv[0] if self._unpriv else None)
                    parent_sock.close()
                    if not self._require_netns:
                        shutil.rmtree(worker_home, ignore_errors=True)
                    return
                self._proc = proc
                self._sock = parent_sock
                self._worker_home = worker_home

            parent_sock.settimeout(self._load_timeout_s)
            try:
                raw_msg = _recv_frame(parent_sock, MAX_WORKER_RESPONSE_BYTES)
            except (TimeoutError, socket.timeout):
                self._mark_failed("LOAD_TIMEOUT", f"load_model exceeded {self._load_timeout_s:.1f}s")
                return
            except Exception as exc:
                self._mark_failed("LOAD_CRASH", f"worker IPC failed during load: {exc}")
                return

            if raw_msg is None:
                self._mark_failed("LOAD_CRASH", "miner worker exited unexpectedly during load_model")
                return
            try:
                msg = json.loads(raw_msg.decode("utf-8"))
            except Exception as exc:
                self._mark_failed("LOAD_CRASH", f"malformed worker load message: {exc}")
                return
            if not isinstance(msg, dict):
                self._mark_failed("LOAD_CRASH", "invalid worker load payload")
                return
            if msg.get("event") == "error":
                self._mark_failed(
                    _sanitize_reason(msg.get("code"), default="LOAD_CRASH"),
                    str(msg.get("detail") or "miner load_model failed"),
                )
                return
            if msg.get("event") != "loaded":
                self._mark_failed("LOAD_CRASH", f"unexpected worker load event: {msg.get('event')!r}")
                return

            with self._state_lock:
                if self._state == "loading":
                    self._state = "ready"
        except Exception as exc:
            if child_sock is not None:
                try:
                    child_sock.close()
                except OSError:
                    pass
            if parent_sock is not None and self._sock is not parent_sock:
                try:
                    parent_sock.close()
                except OSError:
                    pass
            if proc is not None and self._proc is not proc:
                _kill_worker_tree(proc, self._unpriv[0] if self._unpriv else None)
            if worker_home and self._worker_home != worker_home and not self._require_netns:
                shutil.rmtree(worker_home, ignore_errors=True)
            self._mark_failed("LOAD_CRASH", f"failed to launch miner worker: {exc}")

    def infer(self, raw_body: bytes, *, timeout_s: float, request_id: str = "") -> tuple[int, bytes]:
        with self._infer_lock:
            with self._state_lock:
                state = self._state
                sock = self._sock
                fail_code = self._fail_code
                fail_detail = self._fail_detail
            if state in ("idle", "loading"):
                return 503, json.dumps({"error": f"miner worker is {state}", "status": state}).encode("utf-8")
            if state == "shutting_down":
                return 503, json.dumps({"error": "miner bridge is shutting down"}).encode("utf-8")
            if state != "ready" or sock is None:
                return 500, json.dumps({
                    "status": "failed",
                    "reason_code": fail_code or "EVAL_CRASH",
                    "error": fail_detail or "miner worker is not running",
                }).encode("utf-8")

            req_timeout = max(1.0, min(self._eval_timeout_s, float(timeout_s)))
            t_req = time.monotonic()
            if request_id:
                with self._state_lock:
                    self._active_request = (request_id, t_req)
            try:
                sock.settimeout(req_timeout)
                _send_frame(sock, raw_body)
                raw_resp = _recv_frame(sock, MAX_WORKER_RESPONSE_BYTES)
            except (TimeoutError, socket.timeout):
                code, detail = self._mark_failed("EVAL_TIMEOUT", f"predict exceeded {req_timeout:.1f}s timeout")
                return 500, json.dumps({"status": "failed", "reason_code": code, "error": detail}).encode("utf-8")
            except ValueError as exc:
                code, detail = self._mark_failed("EVAL_CRASH", str(exc))
                return 500, json.dumps({"status": "failed", "reason_code": code, "error": detail}).encode("utf-8")
            except OSError as exc:
                code, detail = self._mark_failed("EVAL_CRASH", f"worker IPC error during predict: {exc}")
                return 500, json.dumps({"status": "failed", "reason_code": code, "error": detail}).encode("utf-8")
            finally:
                dt = time.monotonic() - t_req
                with self._state_lock:
                    if self._active_request is not None and self._active_request[0] == request_id:
                        self._active_request = None
                    if request_id and dt >= 10.0:
                        if request_id not in self._slow_requests and len(self._slow_requests) >= 32:
                            self._slow_requests.pop(next(iter(self._slow_requests)))
                        self._slow_requests[request_id] = max(self._slow_requests.get(request_id, 0.0), round(dt, 4))

            if raw_resp is None:
                code, detail = self._mark_failed("EVAL_CRASH", "miner worker exited unexpectedly during predict")
                return 500, json.dumps({"status": "failed", "reason_code": code, "error": detail}).encode("utf-8")
            try:
                envelope = json.loads(raw_resp.decode("utf-8"))
            except Exception as exc:
                code, detail = self._mark_failed("EVAL_CRASH", f"malformed worker response JSON: {exc}")
                return 500, json.dumps({"status": "failed", "reason_code": code, "error": detail}).encode("utf-8")
            if not isinstance(envelope, dict):
                code, detail = self._mark_failed("EVAL_CRASH", "worker response must be a JSON object")
                return 500, json.dumps({"status": "failed", "reason_code": code, "error": detail}).encode("utf-8")

            status = envelope.get("status")
            if status == 200 and isinstance(envelope.get("body"), dict):
                encoded = json.dumps(envelope["body"], separators=(",", ":")).encode("utf-8")
                if len(encoded) > MAX_WORKER_RESPONSE_BYTES:
                    code, detail = self._mark_failed("EVAL_CRASH", "worker prediction payload exceeded 64 KiB cap")
                    return 500, json.dumps({"status": "failed", "reason_code": code, "error": detail}).encode("utf-8")
                return 200, encoded
            if status == 422:
                err_msg = str(envelope.get("error") or "invalid prediction")[:500]
                return 422, json.dumps({"error": err_msg}).encode("utf-8")

            code, detail = self._mark_failed(
                _sanitize_reason(envelope.get("code"), default="EVAL_CRASH"),
                str(envelope.get("error") or "miner worker returned fatal error"),
            )
            return 500, json.dumps({"status": "failed", "reason_code": code, "error": detail}).encode("utf-8")

    def failed_reason_code(self) -> str | None:
        """Return the confirmed worker failure reason code if the worker already crashed/timed out."""
        with self._state_lock:
            return self._fail_code

    def slow_requests_snapshot(self) -> dict[str, float]:
        """Return completed slow requests plus any currently in-flight stalled request elapsed >= 10s."""
        now = time.monotonic()
        with self._state_lock:
            snap = dict(self._slow_requests)
            if self._active_request is not None:
                req_id, started_at = self._active_request
                elapsed = round(max(0.0, now - started_at), 4)
                if req_id and elapsed >= 10.0:
                    snap[req_id] = max(snap.get(req_id, 0.0), elapsed)
            return snap

    def shutdown(self) -> None:
        with self._state_lock:
            self._state = "shutting_down"
            sock, proc, home = self._detach_worker_locked()
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_WR)
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass
        if proc is not None:
            try:
                proc.wait(timeout=0.5)
            except Exception:
                pass
            if proc.poll() is None:
                _kill_worker_tree(proc, self._unpriv[0] if self._unpriv else None)
        elif self._unpriv is not None:
            _kill_worker_tree(None, self._unpriv[0])
        if home and not self._require_netns:
            shutil.rmtree(home, ignore_errors=True)
        srv = self._server
        if srv is not None:
            threading.Thread(target=srv.shutdown, daemon=True).start()


class _BridgeHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def _make_handler(runtime: _BridgeRuntime, auth_token: str, eval_timeout_s: float) -> type[http.server.BaseHTTPRequestHandler]:
    class _Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def setup(self) -> None:
            super().setup()
            try:
                self.connection.settimeout(DEFAULT_SOCKET_TIMEOUT_S)
            except OSError:
                pass

        def _check_auth(self) -> bool:
            if not auth_token:
                return True
            hdr = self.headers.get("Authorization", "")
            if not hdr.startswith("Bearer "):
                self._send_json(401, {"error": "unauthorized"}, close=True)
                return False
            supplied = hdr[len("Bearer "):]
            if not hmac.compare_digest(supplied, auth_token):
                self._send_json(401, {"error": "unauthorized"}, close=True)
                return False
            return True

        def _send_bytes(self, status: int, body: bytes, *, close: bool = False) -> None:
            conn_hdr = (self.headers.get("Connection") or "").lower()
            should_close = close or conn_hdr == "close"
            self.close_connection = should_close
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header(BRIDGE_HEADER, "1")
            self.send_header("Connection", "close" if should_close else "keep-alive")
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()

        def _send_json(self, status: int, payload: dict[str, Any], *, close: bool = False) -> None:
            self._send_bytes(status, json.dumps(payload, separators=(",", ":")).encode("utf-8"), close=close)

        def _read_body(self) -> bytes | None:
            te = (self.headers.get("Transfer-Encoding") or "").lower()
            if "chunked" in te:
                buf = bytearray()
                while True:
                    line = self.rfile.readline(MAX_TRAILER_BYTES + 2)
                    if not line:
                        self._send_json(400, {"error": "unexpected EOF reading chunk size"}, close=True)
                        return None
                    size_str = line.split(b";", 1)[0].strip()
                    try:
                        chunk_size = int(size_str, 16)
                    except ValueError:
                        self._send_json(400, {"error": "invalid chunk size"}, close=True)
                        return None
                    if chunk_size < 0 or len(buf) + chunk_size > MAX_INFERENCE_BODY_BYTES:
                        self._send_json(413, {"error": "request body exceeds 96 MiB limit"}, close=True)
                        return None
                    if chunk_size == 0:
                        trailer_bytes = 0
                        while True:
                            tline = self.rfile.readline(MAX_TRAILER_BYTES + 2)
                            if not tline or tline in (b"\r\n", b"\n"):
                                break
                            trailer_bytes += len(tline)
                            if trailer_bytes > MAX_TRAILER_BYTES:
                                self._send_json(400, {"error": "chunk trailers exceed limit"}, close=True)
                                return None
                        return bytes(buf)
                    chunk = self.rfile.read(chunk_size)
                    if len(chunk) != chunk_size:
                        self._send_json(400, {"error": "truncated chunk body"}, close=True)
                        return None
                    buf.extend(chunk)
                    crlf = self.rfile.read(2)
                    if crlf != b"\r\n":
                        self._send_json(400, {"error": "missing CRLF after chunk"}, close=True)
                        return None
            raw_len = self.headers.get("Content-Length")
            if raw_len is None:
                return b""
            try:
                length = int(raw_len)
            except ValueError:
                self._send_json(400, {"error": "invalid Content-Length"}, close=True)
                return None
            if length < 0 or length > MAX_INFERENCE_BODY_BYTES:
                self._send_json(413, {"error": "request body exceeds 96 MiB limit"}, close=True)
                return None
            if length == 0:
                return b""
            data = self.rfile.read(length)
            if len(data) != length:
                self._send_json(400, {"error": "truncated request body"}, close=True)
                return None
            return data

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if not self._check_auth():
                return
            if path == "/ping":
                self._send_json(200, {"status": "pong"})
                return
            if path == "/health":
                st, body = runtime.health_response()
                self._send_json(st, body)
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            if not self._check_auth():
                return
            body = self._read_body()
            if body is None:
                return
            if path == "/load":
                st, payload = runtime.trigger_load()
                self._send_json(st, payload)
                return
            if path == "/shutdown":
                payload: dict[str, Any] = {"status": "shutting_down"}
                slow = runtime.slow_requests_snapshot()
                if slow:
                    payload["slow_requests"] = slow
                fail_code = runtime.failed_reason_code()
                if fail_code:
                    payload["failed_reason_code"] = fail_code
                try:
                    self._send_json(200, payload, close=True)
                finally:
                    threading.Thread(target=runtime.shutdown, daemon=True).start()
                return
            if path == "/inference":
                raw_to = (self.headers.get("X-Radiant-Timeout") or "").strip()
                req_timeout = eval_timeout_s
                if raw_to:
                    try:
                        parsed_to = float(raw_to)
                        if math.isfinite(parsed_to) and parsed_to > 0.0:
                            req_timeout = min(eval_timeout_s, parsed_to)
                    except ValueError:
                        pass
                req_id = (self.headers.get("X-Radiant-Request-Id") or "").strip()[:64]
                st, resp_bytes = runtime.infer(body, timeout_s=req_timeout, request_id=req_id)
                self._send_bytes(st, resp_bytes, close=(st >= 500))
                return
            self._send_json(404, {"error": "not found"})

    return _Handler


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="radiant_sdk.bridge")
    p.add_argument("--worker-python", required=True, help="Python interpreter in MINER_VENV")
    p.add_argument("--solution", default="/solution")
    p.add_argument("--weights", default="/weights")
    p.add_argument("--labels", required=True)
    p.add_argument("--decimals", type=int, default=3)
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=DEFAULT_INFERENCE_PORT)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--load-timeout", type=float, default=300.0)
    p.add_argument("--eval-timeout", type=float, default=600.0)
    p.add_argument("--require-netns", action="store_true")
    p.add_argument("--auto-load", action="store_true")
    p.add_argument("--allow-unauthenticated", action="store_true")
    p.add_argument("--no-drop-privileges", action="store_true")
    args = p.parse_args(argv)

    if args.require_netns and args.no_drop_privileges:
        print("bridge refusing --no-drop-privileges with --require-netns", file=sys.stderr, flush=True)
        os._exit(2)

    _init_libc()
    _harden_parent_process()
    auth_token = os.environ.pop(_INFERENCE_TOKEN_ENV, "")
    if not auth_token and not args.allow_unauthenticated:
        print(f"bridge requires {_INFERENCE_TOKEN_ENV} to be set", file=sys.stderr, flush=True)
        os._exit(2)

    if args.require_netns and os.path.exists("/inputs"):
        print("bridge isolation failed: /inputs must not be mounted in miner sandbox", file=sys.stderr, flush=True)
        os._exit(2)

    unpriv = None if args.no_drop_privileges else _unprivileged_worker_ids()
    if unpriv is not None:
        _ensure_world_readable(Path(args.solution))
        _ensure_world_readable(Path(args.weights))
        _ensure_world_readable(Path(__file__).resolve().parent)
    if args.require_netns:
        ok_netns, err_netns = _probe_worker_netns_available(unpriv)
        if not ok_netns:
            print(f"bridge isolation failed: {err_netns}", file=sys.stderr, flush=True)
            os._exit(2)

    resolved_device, observed_gpu = _probe_gpu_name(args.device)
    labels = tuple(lbl.strip() for lbl in args.labels.split(",") if lbl.strip())
    sdk_root = str(Path(__file__).resolve().parents[1])

    runtime = _BridgeRuntime(
        worker_python=args.worker_python,
        solution_dir=args.solution,
        weights_dir=args.weights,
        labels=labels,
        decimals=args.decimals,
        resolved_device=resolved_device,
        observed_gpu=observed_gpu,
        load_timeout_s=args.load_timeout,
        eval_timeout_s=args.eval_timeout,
        require_netns=args.require_netns,
        unpriv=unpriv,
        sdk_root=sdk_root,
    )
    server = _BridgeHTTPServer((str(args.host), int(args.port)), _make_handler(runtime, auth_token, float(args.eval_timeout)))
    runtime.attach_server(server)

    def _on_signal(_signum: int, _frame: Any) -> None:
        threading.Thread(target=runtime.shutdown, daemon=True).start()

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(sig, _on_signal)
        except (OSError, ValueError):
            pass

    if args.auto_load:
        runtime.trigger_load()

    # Signal container + socket readiness to Modal start_sandbox(). Nothing else on stdout is read.
    sys.stdout.write(STARTED_MARKER + "\n")
    sys.stdout.flush()

    try:
        server.serve_forever(poll_interval=0.05)
    finally:
        server.server_close()
        runtime.shutdown()
    os._exit(0)


if __name__ == "__main__":
    main()
