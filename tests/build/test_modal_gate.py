"""Unit tests for build/modal_gate.py: isolated Modal CPU static-gate sandbox."""

from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import types
import zipfile

import pytest

from build.modal_gate import (
    GATE_SANDBOX_CPU,
    GATE_SANDBOX_MEMORY_MIB,
    GATE_STARTED_MARKER,
    _GATE_SANDBOX_PY,
    inspect_zip_in_modal,
)
from radiant_sdk import reasons as R
from radiant_sdk.checks import code_sha256, read_zip
from radiant_sdk.packaging import collect, deterministic_zip

REPO = Path(__file__).resolve().parents[2]
FIXTURE = REPO / "campaign" / "fixtures" / "testnet-cxr-001.json"


def _manifest() -> dict:
    from campaign.manifest import normalise_pins

    return normalise_pins(json.loads(FIXTURE.read_text()))


def _reference_files(tmp_path: Path) -> dict[str, bytes]:
    d = tmp_path / "miner"
    shutil.copytree(REPO / "radiant_sdk/reference_miner", d, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(d / ".env.template", d / ".env")
    files, _ = collect(d)
    return files


class _SubprocessStreamWriter:
    def __init__(self, proc: subprocess.Popen):
        self._proc = proc
        self._eof = False

    def write(self, data: bytes | str) -> None:
        assert self._proc.stdin is not None
        raw = data.encode("utf-8") if isinstance(data, str) else bytes(data)
        self._proc.stdin.write(raw)

    def drain(self) -> None:
        assert self._proc.stdin is not None
        if not self._proc.stdin.closed:
            self._proc.stdin.flush()
            if self._eof:
                self._proc.stdin.close()

    def write_eof(self) -> None:
        self._eof = True


class _SubprocessTextReader:
    def __init__(self, pipe, sink: list[str] | None = None):
        self._pipe = pipe
        self._sink = sink

    def __iter__(self):
        while True:
            chunk = self._pipe.read1(4096)
            if not chunk:
                break
            text = chunk.decode("utf-8", "replace")
            if self._sink is not None:
                self._sink.append(text)
            yield text


class _SubprocessSandbox:
    """Runs the real _GATE_SANDBOX_PY in a local child Python process, mimicking Modal Sandbox."""

    def __init__(self, args: tuple[str, ...], *, env: dict[str, str], stdout_sink: list[str] | None = None):
        child_env = {
            **os.environ,
            **env,
            "PYTHONPATH": str(REPO),
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        cmd = [sys.executable, *args[1:]]
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=child_env,
        )
        self.stdin = _SubprocessStreamWriter(self._proc)
        self.stdout = _SubprocessTextReader(self._proc.stdout, sink=stdout_sink)
        self.stderr = _SubprocessTextReader(self._proc.stderr)
        self.terminated = False

    @property
    def returncode(self):
        return self._proc.returncode

    def wait(self, raise_on_termination: bool = False):
        self._proc.wait()

    def terminate(self):
        self.terminated = True
        if self._proc.poll() is None:
            self._proc.kill()
            self._proc.wait()


def _make_fake_modal(sandbox_factory, captured: dict):
    class _FakeImage:
        def add_local_file(self, *a, **k):
            return self

        def run_commands(self, *a, **k):
            return self

        def env(self, *a, **k):
            return self

        def add_local_dir(self, *a, **k):
            return self

    class _FakeModal:
        class App:
            @staticmethod
            def lookup(name, *, create_if_missing=False, environment_name=None):
                captured["app_lookup"] = (name, create_if_missing, environment_name)
                return "fake-app"

        class Image:
            @staticmethod
            def debian_slim(**kwargs):
                captured["debian_slim"] = kwargs
                return _FakeImage()

        class Sandbox:
            @staticmethod
            def create(*args, **kwargs):
                captured["create_args"] = args
                captured["create_kwargs"] = kwargs
                return sandbox_factory(args, kwargs)

    return _FakeModal


def test_inspect_zip_in_modal_end_to_end_and_zero_host_unzip(tmp_path, monkeypatch):
    manifest = _manifest()
    files = _reference_files(tmp_path)
    secret_hf_token = "hf_SuperSecretMinerToken1234567890"
    files[".env"] = (
        b"HF_REPO_ID=radiant-bittensor/densenet121-res224-all-safetensors\n"
        b"HF_REVISION=" + b"a" * 40 + b"\n"
        b"HF_TOKEN=" + secret_hf_token.encode() + b"\n"
    )
    raw_zip = deterministic_zip(files)
    sha = "sha256:" + hashlib.sha256(raw_zip).hexdigest()
    csha = code_sha256(files)

    captured: dict = {}
    raw_stdout_chunks: list[str] = []
    fake_modal = _make_fake_modal(
        lambda args, kwargs: _SubprocessSandbox(args, env=kwargs.get("env") or {}, stdout_sink=raw_stdout_chunks),
        captured,
    )

    # Prove the validator host never touches zipfile.ZipFile while gating.
    def _forbid_zipfile(*_a, **_k):
        raise AssertionError("validator host must not decompress miner zips")

    monkeypatch.setattr(zipfile, "ZipFile", _forbid_zipfile)

    res = inspect_zip_in_modal(
        raw_zip,
        manifest=manifest,
        expected_sha256=sha,
        expected_code_sha256=csha,
        resumed=False,
        environment="staging",
        modal_mod=fake_modal,
    )

    assert res.ok is True
    assert res.stage == "static_ok"
    assert res.descriptor["gpu"] == "L40S"
    assert res.env["HF_REPO_ID"] == "radiant-bittensor/densenet121-res224-all-safetensors"
    assert res.env["HF_TOKEN"] == secret_hf_token
    assert res.stripped_bytes is not None
    assert "model.py" in res.files and ".env" in res.files
    assert isinstance(res.lock_text, str)

    # Confidentiality: raw Modal sandbox stdout must NEVER contain plaintext HF_TOKEN, env repo, or unrevealed code.
    raw_stdout = "".join(raw_stdout_chunks)
    assert secret_hf_token not in raw_stdout
    assert "densenet121-res224-all-safetensors" not in raw_stdout
    assert "ChestXRayClassifier" not in raw_stdout
    # Verify ZIP stream frames carry the sealed envelope (nonce + MAC + ciphertext), not raw base64 ZIP bytes.
    import base64
    from build.modal_gate import _SEAL_OVERHEAD_BYTES
    zip_frames = [
        line.split("RADIANT_GATE_ZIP ", 1)[1]
        for line in raw_stdout.splitlines()
        if "RADIANT_GATE_ZIP " in line
    ]
    assert zip_frames
    sealed_zip_blob = base64.b64decode("".join(zip_frames), validate=True)
    assert len(sealed_zip_blob) == len(res.stripped_bytes) + _SEAL_OVERHEAD_BYTES

    # Verify strict sandbox isolation parameters.
    kw = captured["create_kwargs"]
    assert kw["block_network"] is True
    assert kw["secrets"] == []
    assert kw["include_oidc_identity_token"] is False
    assert kw["cpu"] == GATE_SANDBOX_CPU
    assert kw["memory"] == (GATE_SANDBOX_MEMORY_MIB, GATE_SANDBOX_MEMORY_MIB)
    assert kw["tags"] == {"purpose": "radiant-static-gate"}
    assert "RADIANT_GATE_TOKEN" in kw["env"]
    assert captured["app_lookup"] == ("radiant-validator", True, "staging")

    # Verify the returned stripped archive via resumed=True (still without host zipfile).
    res2 = inspect_zip_in_modal(
        res.stripped_bytes,
        manifest=manifest,
        expected_sha256=sha,
        expected_code_sha256=csha,
        resumed=True,
        modal_mod=fake_modal,
    )
    assert res2.ok is True
    assert res2.stage == "static_ok"
    assert res2.descriptor == res.descriptor
    assert res2.env == {}
    assert ".env" not in res2.files
    assert res2.stripped_bytes is None

    # Undo monkeypatch to verify the stripped zip content directly.
    monkeypatch.undo()
    unpacked = read_zip(res.stripped_bytes, max_zip_mb=10, max_unzipped_mb=50)
    assert ".env" not in unpacked
    assert code_sha256(unpacked) == csha


@pytest.mark.parametrize("case,expected_stage,expected_code,expect_stripped", [
    ("zip_slip", "g1", R.PATH_ESCAPE, False),
    ("symlink", "g1", R.SYMLINK, False),
    ("lzma", "g1", R.ZIP_INVALID, False),
    ("code_sha_mismatch", "g1", R.CODE_SHA256_MISMATCH, False),
    ("zip_bomb", "g1", R.UNZIPPED_TOO_LARGE, False),
    ("pyc", "g2_g4", R.OPAQUE_BINARY, True),
    ("missing_override", "g2_g4", R.CONTRACT_MISSING_OVERRIDE, True),
    ("obfuscated", "g2_g4", R.OBFUSCATED, True),
])
def test_inspect_zip_in_modal_rejects_malicious_fixtures_at_exact_stage(
    tmp_path, case, expected_stage, expected_code, expect_stripped
):
    manifest = _manifest()
    files = _reference_files(tmp_path)
    csha = code_sha256(files)

    if case == "zip_slip":
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for k, v in files.items():
                zf.writestr(k, v)
            zf.writestr("../../evil.py", b"x = 1\n")
        raw = buf.getvalue()
    elif case == "symlink":
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for k, v in files.items():
                zf.writestr(k, v)
            info = zipfile.ZipInfo("src/link.py")
            info.external_attr = 0o120777 << 16
            zf.writestr(info, b"/etc/passwd")
        raw = buf.getvalue()
    elif case == "lzma":
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_LZMA) as zf:
            for k, v in files.items():
                zf.writestr(k, v)
        raw = buf.getvalue()
    elif case == "code_sha_mismatch":
        raw = deterministic_zip(files)
        csha = "sha256:" + "1" * 64
    elif case == "zip_bomb":
        bomb = {**files, "src/big.txt": b"a" * 51_000_000}
        raw = deterministic_zip(bomb)
        csha = code_sha256(bomb)
    elif case == "pyc":
        bad = {**files, "src/cache.pyc": b"\x55\x0d\x0d\x0a\x00\x00\x00\x00\xe3binary"}
        raw = deterministic_zip(bad)
        csha = code_sha256(bad)
    elif case == "missing_override":
        src = files["model.py"].decode()
        bad = {**files, "model.py": src[:src.index("    def map_to_labels")].encode()}
        raw = deterministic_zip(bad)
        csha = code_sha256(bad)
    elif case == "obfuscated":
        bad = {**files, "model.py": files["model.py"] + b"\nimport base64\nexec(base64.b64decode('cHJpbnQoMSk='))\n"}
        raw = deterministic_zip(bad)
        csha = code_sha256(bad)
    else:
        raise AssertionError(case)

    sha = "sha256:" + hashlib.sha256(raw).hexdigest()
    captured: dict = {}
    fake_modal = _make_fake_modal(
        lambda args, kwargs: _SubprocessSandbox(args, env=kwargs.get("env") or {}),
        captured,
    )

    res = inspect_zip_in_modal(
        raw,
        manifest=manifest,
        expected_sha256=sha,
        expected_code_sha256=csha,
        resumed=False,
        modal_mod=fake_modal,
    )

    assert res.ok is False
    assert res.stage == expected_stage
    assert res.error_code == expected_code
    if expect_stripped:
        assert res.stripped_bytes is not None
        unpacked = read_zip(res.stripped_bytes, max_zip_mb=10, max_unzipped_mb=50)
        assert ".env" not in unpacked
        assert code_sha256(unpacked) == csha
    else:
        assert res.stripped_bytes is None


def test_inspect_zip_in_modal_resumed_rejects_unexpected_env(tmp_path):
    manifest = _manifest()
    files = _reference_files(tmp_path)
    raw = deterministic_zip(files)  # still has .env!
    sha = "sha256:" + hashlib.sha256(raw).hexdigest()
    csha = code_sha256(files)
    captured: dict = {}
    fake_modal = _make_fake_modal(
        lambda args, kwargs: _SubprocessSandbox(args, env=kwargs.get("env") or {}),
        captured,
    )
    res = inspect_zip_in_modal(
        raw,
        manifest=manifest,
        expected_sha256=sha,
        expected_code_sha256=csha,
        resumed=True,
        modal_mod=fake_modal,
    )
    assert res.ok is False and res.stage == "g1" and res.error_code == R.ZIP_INVALID


def test_inspect_zip_in_modal_maps_oom_crash_timeout_and_infra_correctly():
    manifest = _manifest()
    raw = b"PK\x05\x06" + b"\x00" * 18
    sha = "sha256:" + hashlib.sha256(raw).hexdigest()
    csha = "sha256:" + "0" * 64

    class _NoopStdin:
        def write(self, _d): pass
        def drain(self): pass
        def write_eof(self): pass

    class _FakeSb:
        def __init__(self, lines: list[str], rc: int, stderr_lines: list[str] = (), delay_s: float = 0.0):
            self._lines = lines
            self.returncode = rc
            self._stderr = list(stderr_lines)
            self._delay_s = delay_s
            self.stdin = _NoopStdin()
            self.terminated = False

        @property
        def stdout(self):
            import time

            for ln in self._lines:
                yield ln
            if self._delay_s:
                time.sleep(self._delay_s)

        @property
        def stderr(self):
            return iter(self._stderr)

        def wait(self, raise_on_termination: bool = False):
            pass

        def terminate(self):
            self.terminated = True

    # 1. Pre-start sandbox creation error -> InfraUnavailable(SANDBOX_START_FAILED)
    captured: dict = {}
    modal_err = _make_fake_modal(lambda _a, _k: (_ for _ in ()).throw(RuntimeError("modal 503")), captured)
    with pytest.raises(R.InfraUnavailable) as e_infra:
        inspect_zip_in_modal(raw, manifest=manifest, expected_sha256=sha, expected_code_sha256=csha, modal_mod=modal_err)
    assert e_infra.value.code == R.SANDBOX_START_FAILED

    # 2. Exit before start marker -> InfraUnavailable(SANDBOX_START_FAILED)
    modal_nostart = _make_fake_modal(lambda _a, _k: _FakeSb([], rc=1), captured)
    with pytest.raises(R.InfraUnavailable) as e_nostart:
        inspect_zip_in_modal(raw, manifest=manifest, expected_sha256=sha, expected_code_sha256=csha, modal_mod=modal_nostart)
    assert e_nostart.value.code == R.SANDBOX_START_FAILED

    # 3. OOM-kill (exit 137) AFTER start marker -> SolutionRejected(UNZIPPED_TOO_LARGE)
    modal_oom = _make_fake_modal(
        lambda _a, kw: _FakeSb([f"{kw['env']['RADIANT_GATE_TOKEN']} {GATE_STARTED_MARKER}\n"], rc=137),
        captured,
    )
    with pytest.raises(R.SolutionRejected) as e_oom:
        inspect_zip_in_modal(raw, manifest=manifest, expected_sha256=sha, expected_code_sha256=csha, modal_mod=modal_oom)
    assert e_oom.value.code == R.UNZIPPED_TOO_LARGE

    # 4. Non-zero crash AFTER start marker -> SolutionRejected(ZIP_INVALID)
    modal_crash = _make_fake_modal(
        lambda _a, kw: _FakeSb(
            [f"{kw['env']['RADIANT_GATE_TOKEN']} {GATE_STARTED_MARKER}\n"],
            rc=2,
            stderr_lines=["Segmentation fault\n"],
        ),
        captured,
    )
    with pytest.raises(R.SolutionRejected) as e_crash:
        inspect_zip_in_modal(raw, manifest=manifest, expected_sha256=sha, expected_code_sha256=csha, modal_mod=modal_crash)
    assert e_crash.value.code == R.ZIP_INVALID and "Segmentation fault" in e_crash.value.detail

    # 5. Timeout AFTER start marker -> SolutionRejected(ZIP_INVALID)
    modal_timeout = _make_fake_modal(
        lambda _a, kw: _FakeSb(
            [f"{kw['env']['RADIANT_GATE_TOKEN']} {GATE_STARTED_MARKER}\n"],
            rc=0,
            delay_s=2.0,
        ),
        captured,
    )
    with pytest.raises(R.SolutionRejected) as e_to:
        inspect_zip_in_modal(
            raw,
            manifest=manifest,
            expected_sha256=sha,
            expected_code_sha256=csha,
            timeout_s=0.2,
            modal_mod=modal_timeout,
        )
    assert e_to.value.code == R.ZIP_INVALID and "exceeded" in e_to.value.detail


def test_inspect_zip_in_modal_host_revalidates_forged_sandbox_metadata():
    import base64
    import threading
    from build.modal_gate import _seal_blob

    manifest = _manifest()
    raw = b"PK\x05\x06" + b"\x00" * 18
    sha = "sha256:" + hashlib.sha256(raw).hexdigest()
    csha = "sha256:" + "0" * 64
    stripped_sha = hashlib.sha256(raw).hexdigest()

    class _KeyCaptureStdin:
        def __init__(self, key_ready: threading.Event, key_box: list[bytes]):
            self._buf = bytearray()
            self._ready = key_ready
            self._box = key_box

        def write(self, data):
            self._buf.extend(data if isinstance(data, (bytes, bytearray)) else data.encode("utf-8"))
            if not self._ready.is_set() and b"\n" in self._buf:
                line = bytes(self._buf.split(b"\n", 1)[0])
                hdr = json.loads(line.decode("utf-8"))
                self._box.append(base64.b64decode(hdr["response_key_b64"]))
                self._ready.set()

        def drain(self):
            pass

        def write_eof(self):
            pass

    class _ForgedSb:
        def __init__(self, token: str, payload: dict, *, emit_zip: bool = True, wrong_key: bool = False):
            self._token = token
            self._payload = payload
            self._emit_zip = emit_zip
            self._wrong_key = wrong_key
            self._key_ready = threading.Event()
            self._key_box: list[bytes] = []
            self.returncode = 0
            self.stdin = _KeyCaptureStdin(self._key_ready, self._key_box)

        @property
        def stdout(self):
            yield f"{self._token} {GATE_STARTED_MARKER}\n"
            assert self._key_ready.wait(timeout=5.0)
            key = (b"\xff" * 32) if self._wrong_key else self._key_box[0]
            if self._emit_zip:
                sealed_zip = base64.b64encode(_seal_blob(key, b"zip", raw)).decode("ascii")
                yield f"{self._token} RADIANT_GATE_ZIP {sealed_zip}\n"
            sealed_res = base64.b64encode(
                _seal_blob(key, b"result", json.dumps(self._payload).encode("utf-8"))
            ).decode("ascii")
            yield f"{self._token} RADIANT_GATE_RESULT {sealed_res}\n"

        @property
        def stderr(self):
            return iter(())

        def wait(self, raise_on_termination: bool = False):
            pass

        def terminate(self):
            pass

    # 1. Forged disallowed GPU H100 must still be rejected by host re-validation.
    forged_payload = {
        "ok": True,
        "stage": "static_ok",
        "files": {"model.py": 10},
        "descriptor": {
            "base_class": manifest["solution"]["base_class"],
            "sdk_version": manifest["solution"]["sdk_version"],
            "gpu": "H100",
            "cpus": 2,
            "memory_mib": 4096,
            "batch_size": 1,
        },
        "env": {"HF_REPO_ID": "a/b", "HF_REVISION": "a" * 40, "HF_TOKEN": ""},
        "has_lock": False,
        "lock_sha256": "",
        "has_stripped": True,
        "stripped_sha256": stripped_sha,
    }
    captured: dict = {}
    fake_modal = _make_fake_modal(
        lambda _a, kw: _ForgedSb(kw["env"]["RADIANT_GATE_TOKEN"], forged_payload),
        captured,
    )
    with pytest.raises(R.SolutionRejected) as exc:
        inspect_zip_in_modal(raw, manifest=manifest, expected_sha256=sha, expected_code_sha256=csha, modal_mod=fake_modal)
    assert exc.value.code == R.GPU_NOT_ALLOWED

    # 2. Fresh success without stripped archive is rejected as incomplete protocol response (InfraUnavailable).
    missing_strip = {
        **forged_payload,
        "descriptor": {**forged_payload["descriptor"], "gpu": "T4"},
        "has_stripped": False,
        "stripped_sha256": "",
    }
    fake_modal_nostrip = _make_fake_modal(
        lambda _a, kw: _ForgedSb(kw["env"]["RADIANT_GATE_TOKEN"], missing_strip, emit_zip=False),
        captured,
    )
    with pytest.raises(R.InfraUnavailable) as e_nostrip:
        inspect_zip_in_modal(raw, manifest=manifest, expected_sha256=sha, expected_code_sha256=csha, modal_mod=fake_modal_nostrip)
    assert e_nostrip.value.code == R.SANDBOX_START_FAILED

    # 3. Forged unknown rejection reason code is sanitized to ZIP_INVALID.
    forged_err = {"ok": False, "stage": "g1", "code": "CUSTOM_EXFIL_CHANNEL", "detail": "x", "has_stripped": False}
    fake_modal2 = _make_fake_modal(
        lambda _a, kw: _ForgedSb(kw["env"]["RADIANT_GATE_TOKEN"], forged_err, emit_zip=False),
        captured,
    )
    res = inspect_zip_in_modal(raw, manifest=manifest, expected_sha256=sha, expected_code_sha256=csha, modal_mod=fake_modal2)
    assert res.ok is False and res.error_code == R.ZIP_INVALID

    # 4. Unauthenticated / wrong-key result fails MAC verification -> InfraUnavailable.
    fake_bad_mac = _make_fake_modal(
        lambda _a, kw: _ForgedSb(kw["env"]["RADIANT_GATE_TOKEN"], forged_err, emit_zip=False, wrong_key=True),
        captured,
    )
    with pytest.raises(R.InfraUnavailable) as e_mac:
        inspect_zip_in_modal(raw, manifest=manifest, expected_sha256=sha, expected_code_sha256=csha, modal_mod=fake_bad_mac)
    assert e_mac.value.code == R.SANDBOX_START_FAILED


def test_inspect_zip_in_modal_large_comment_only_and_large_hashed_lockfiles(tmp_path):
    manifest = _manifest()
    files = _reference_files(tmp_path)
    captured: dict = {}
    fake_modal = _make_fake_modal(
        lambda args, kwargs: _SubprocessSandbox(args, env=kwargs.get("env") or {}),
        captured,
    )

    # 1. 300 KB comment-only requirements.lock passes both fresh and resumed without rejection.
    big_comment_lock = (b"# " + b"c" * 98 + b"\n") * 3000  # 300,000 bytes (> 256 KB)
    files_comment = {**files, "requirements.lock": big_comment_lock}
    raw_comment = deterministic_zip(files_comment)
    sha_c = "sha256:" + hashlib.sha256(raw_comment).hexdigest()
    csha_c = code_sha256(files_comment)

    res = inspect_zip_in_modal(
        raw_comment, manifest=manifest, expected_sha256=sha_c, expected_code_sha256=csha_c,
        resumed=False, modal_mod=fake_modal,
    )
    assert res.ok is True and res.lock_text == "" and res.stripped_bytes is not None

    res_resumed = inspect_zip_in_modal(
        res.stripped_bytes, manifest=manifest, expected_sha256=sha_c, expected_code_sha256=csha_c,
        resumed=True, modal_mod=fake_modal,
    )
    assert res_resumed.ok is True and res_resumed.lock_text == ""

    # 2. 300 KB real hashed requirements.lock streams via RADIANT_GATE_LOCK chunks without hitting result cap.
    entry = f"pkg==1.0.0 --hash=sha256:{'a' * 64}\n".encode("utf-8")
    big_real_lock = entry * 4000  # ~340 KB
    files_real = {**files, "requirements.lock": big_real_lock}
    raw_real = deterministic_zip(files_real)
    sha_r = "sha256:" + hashlib.sha256(raw_real).hexdigest()
    csha_r = code_sha256(files_real)

    res2 = inspect_zip_in_modal(
        raw_real, manifest=manifest, expected_sha256=sha_r, expected_code_sha256=csha_r,
        resumed=False, modal_mod=fake_modal,
    )
    assert res2.ok is True and res2.lock_text == big_real_lock.decode("utf-8")


def test_inspect_zip_in_modal_handles_stdin_err_oversized_result_timeout_err_and_hung_terminate(monkeypatch):
    import threading
    import time
    import build.modal_gate as mg

    monkeypatch.setattr(mg, "GATE_STDIN_ERR_DRAIN_S", 0.15)
    monkeypatch.setattr(mg, "GATE_TERMINATE_TIMEOUT_S", 0.15)

    manifest = _manifest()
    raw = b"PK\x05\x06" + b"\x00" * 18
    sha = "sha256:" + hashlib.sha256(raw).hexdigest()
    csha = "sha256:" + "0" * 64
    captured: dict = {}

    # 1. Stdin transport failure before EOF -> InfraUnavailable quickly (not waiting for full 120s timeout / ZIP_INVALID).
    class _BrokenStdin:
        def write(self, _d): pass
        def drain(self): raise ConnectionError("gRPC stream reset")
        def write_eof(self): pass

    class _WaitingSb:
        def __init__(self, token: str):
            self._token = token
            self._stop = threading.Event()
            self.stdin = _BrokenStdin()
            self.returncode = 0

        @property
        def stdout(self):
            yield f"{self._token} {GATE_STARTED_MARKER}\n"
            self._stop.wait(timeout=5.0)

        @property
        def stderr(self):
            return iter(())

        def wait(self, raise_on_termination: bool = False):
            pass

        def terminate(self):
            self._stop.set()

    t0 = time.monotonic()
    fake_stdin_err = _make_fake_modal(lambda _a, kw: _WaitingSb(kw["env"]["RADIANT_GATE_TOKEN"]), captured)
    with pytest.raises(R.InfraUnavailable) as e_stdin:
        inspect_zip_in_modal(
            raw, manifest=manifest, expected_sha256=sha, expected_code_sha256=csha,
            timeout_s=30, modal_mod=fake_stdin_err,
        )
    assert e_stdin.value.code == R.SANDBOX_START_FAILED
    assert (time.monotonic() - t0) < 3.0

    # 2. Oversized RADIANT_GATE_RESULT line (complete & partial) -> SolutionRejected(ZIP_INVALID), never SANDBOX_START_FAILED.
    class _NoopStdin:
        def write(self, _d): pass
        def drain(self): pass
        def write_eof(self): pass

    for split_chunks in (False, True):
        class _HugeResultSb:
            def __init__(self, token: str, split: bool):
                self._token = token
                self._split = split
                self.stdin = _NoopStdin()
                self.returncode = 0

            @property
            def stdout(self):
                yield f"{self._token} {GATE_STARTED_MARKER}\n"
                huge = f"{self._token} RADIANT_GATE_RESULT " + ("x" * (mg.GATE_MAX_RESULT_BYTES * 2)) + "\n"
                if self._split:
                    for off in range(0, len(huge), 4096):
                        yield huge[off:off + 4096]
                else:
                    yield huge

            @property
            def stderr(self):
                return iter(())

            def wait(self, raise_on_termination: bool = False):
                pass

            def terminate(self):
                pass

        fake_huge = _make_fake_modal(
            lambda _a, kw, s=split_chunks: _HugeResultSb(kw["env"]["RADIANT_GATE_TOKEN"], s), captured
        )
        with pytest.raises(R.SolutionRejected) as e_huge:
            inspect_zip_in_modal(raw, manifest=manifest, expected_sha256=sha, expected_code_sha256=csha, modal_mod=fake_huge)
        assert e_huge.value.code == R.ZIP_INVALID and "oversized" in e_huge.value.detail

    # 3. Modal SandboxTimeoutError from sb.wait() -> SolutionRejected(ZIP_INVALID) AND hung sb.terminate() is bounded!
    SandboxTimeoutError = type("SandboxTimeoutError", (Exception,), {})
    term_release = threading.Event()

    class _ProviderTimeoutAndHungTermSb:
        def __init__(self, token: str):
            self._token = token
            self.stdin = _NoopStdin()
            self.returncode = None

        @property
        def stdout(self):
            yield f"{self._token} {GATE_STARTED_MARKER}\n"

        @property
        def stderr(self):
            return iter(())

        def wait(self, raise_on_termination: bool = False):
            raise SandboxTimeoutError("provider execution timeout")

        def terminate(self):
            term_release.wait(timeout=5.0)

    t1 = time.monotonic()
    fake_pt = _make_fake_modal(lambda _a, kw: _ProviderTimeoutAndHungTermSb(kw["env"]["RADIANT_GATE_TOKEN"]), captured)
    try:
        with pytest.raises(R.SolutionRejected) as e_pt:
            inspect_zip_in_modal(raw, manifest=manifest, expected_sha256=sha, expected_code_sha256=csha, modal_mod=fake_pt)
        assert e_pt.value.code == R.ZIP_INVALID and "exceeded" in e_pt.value.detail
        assert (time.monotonic() - t1) < 2.0
    finally:
        term_release.set()

    # 4. Sandbox creation hanging past start_timeout_s raises InfraUnavailable and terminates late sandbox.
    late_release = threading.Event()
    late_terminated = threading.Event()

    class _LateSb:
        def terminate(self):
            late_terminated.set()

    def _slow_create(_a, _k):
        late_release.wait(timeout=5.0)
        return _LateSb()

    fake_slow = _make_fake_modal(_slow_create, captured)
    t2 = time.monotonic()
    try:
        with pytest.raises(R.InfraUnavailable) as e_slow:
            inspect_zip_in_modal(
                raw, manifest=manifest, expected_sha256=sha, expected_code_sha256=csha,
                start_timeout_s=0.15, modal_mod=fake_slow,
            )
        assert e_slow.value.code == R.SANDBOX_START_FAILED
        assert (time.monotonic() - t2) < 2.0
    finally:
        late_release.set()
    assert late_terminated.wait(timeout=2.0)

    # 5. Stdin failure arriving AFTER stdout EOF (with nonzero exit) still reports InfraUnavailable, not ZIP_INVALID.
    eof_sent = threading.Event()

    class _LateFailStdin:
        def write(self, _d): pass
        def drain(self):
            eof_sent.wait(timeout=2.0)
            time.sleep(0.05)
            raise ConnectionError("late stdin failure after stdout EOF")
        def write_eof(self): pass

    class _EarlyEofSb:
        def __init__(self, token: str):
            self._token = token
            self.stdin = _LateFailStdin()
            self.returncode = 2

        @property
        def stdout(self):
            yield f"{self._token} {GATE_STARTED_MARKER}\n"
            eof_sent.set()

        @property
        def stderr(self):
            return iter(())

        def wait(self, raise_on_termination: bool = False):
            pass

        def terminate(self):
            pass

    fake_late_stdin = _make_fake_modal(lambda _a, kw: _EarlyEofSb(kw["env"]["RADIANT_GATE_TOKEN"]), captured)
    with pytest.raises(R.InfraUnavailable) as e_late_stdin:
        inspect_zip_in_modal(raw, manifest=manifest, expected_sha256=sha, expected_code_sha256=csha, modal_mod=fake_late_stdin)
    assert e_late_stdin.value.code == R.SANDBOX_START_FAILED

    # 6. Final stdin drain error + complete verdict whose stdout EOF lags past GATE_STDIN_ERR_DRAIN_S still returns verdict!
    import base64

    class _FinalDrainFailStdin:
        def __init__(self, key_ready: threading.Event, key_box: list[bytes]):
            self._buf = bytearray()
            self._ready = key_ready
            self._box = key_box
            self._eof = False

        def write(self, data):
            self._buf.extend(data if isinstance(data, (bytes, bytearray)) else data.encode("utf-8"))
            if not self._ready.is_set() and b"\n" in self._buf:
                line = bytes(self._buf.split(b"\n", 1)[0])
                hdr = json.loads(line.decode("utf-8"))
                self._box.append(base64.b64decode(hdr["response_key_b64"]))
                self._ready.set()

        def drain(self):
            if self._eof:
                raise ConnectionError("final EOF drain reset")

        def write_eof(self):
            self._eof = True

    class _SlowEofVerdictSb:
        def __init__(self, token: str):
            self._token = token
            self._key_ready = threading.Event()
            self._key_box: list[bytes] = []
            self.stdin = _FinalDrainFailStdin(self._key_ready, self._key_box)
            self.returncode = 0

        @property
        def stdout(self):
            yield f"{self._token} {GATE_STARTED_MARKER}\n"
            assert self._key_ready.wait(timeout=5.0)
            key = self._key_box[0]
            verdict = {"ok": False, "stage": "g1", "code": R.PATH_ESCAPE, "detail": "bad path", "has_stripped": False}
            sealed = base64.b64encode(mg._seal_blob(key, b"result", json.dumps(verdict).encode("utf-8"))).decode("ascii")
            yield f"{self._token} RADIANT_GATE_RESULT {sealed}\n"
            # Lag EOF beyond GATE_STDIN_ERR_DRAIN_S (0.15s) to prove the verdict is preserved.
            time.sleep(0.35)

        @property
        def stderr(self):
            return iter(())

        def wait(self, raise_on_termination: bool = False):
            pass

        def terminate(self):
            pass

    fake_verdict_lag = _make_fake_modal(lambda _a, kw: _SlowEofVerdictSb(kw["env"]["RADIANT_GATE_TOKEN"]), captured)
    res_lag = inspect_zip_in_modal(
        raw, manifest=manifest, expected_sha256=sha, expected_code_sha256=csha,
        timeout_s=5, modal_mod=fake_verdict_lag,
    )
    assert res_lag.ok is False and res_lag.stage == "g1" and res_lag.error_code == R.PATH_ESCAPE

    # 7. Stalled stdin transfer (drain hangs until timeout without delivery) -> InfraUnavailable, never ZIP_INVALID.
    stall_release = threading.Event()

    class _StalledStdin:
        def write(self, _d): pass
        def drain(self):
            stall_release.wait(timeout=5.0)
        def write_eof(self): pass

    class _StalledTransferSb:
        def __init__(self, token: str):
            self._token = token
            self._stop = threading.Event()
            self.stdin = _StalledStdin()
            self.returncode = 0

        @property
        def stdout(self):
            yield f"{self._token} {GATE_STARTED_MARKER}\n"
            self._stop.wait(timeout=5.0)

        @property
        def stderr(self):
            return iter(())

        def wait(self, raise_on_termination: bool = False):
            pass

        def terminate(self):
            self._stop.set()
            stall_release.set()

    fake_stall = _make_fake_modal(lambda _a, kw: _StalledTransferSb(kw["env"]["RADIANT_GATE_TOKEN"]), captured)
    try:
        with pytest.raises(R.InfraUnavailable) as e_stall:
            inspect_zip_in_modal(
                raw, manifest=manifest, expected_sha256=sha, expected_code_sha256=csha,
                timeout_s=0.2, modal_mod=fake_stall,
            )
        assert e_stall.value.code == R.SANDBOX_START_FAILED
    finally:
        stall_release.set()

    # 8. Stalled transfer completing *during* post-timeout writer.join() stays InfraUnavailable (not ZIP_INVALID).
    class _PostDeadlineCompleteStdin:
        def write(self, _d): pass
        def drain(self):
            time.sleep(0.35)
        def write_eof(self): pass

    class _PostDeadlineCompleteSb:
        def __init__(self, token: str):
            self._token = token
            self._stop = threading.Event()
            self.stdin = _PostDeadlineCompleteStdin()
            self.returncode = 0

        @property
        def stdout(self):
            yield f"{self._token} {GATE_STARTED_MARKER}\n"
            self._stop.wait(timeout=5.0)

        @property
        def stderr(self):
            return iter(())

        def wait(self, raise_on_termination: bool = False):
            pass

        def terminate(self):
            self._stop.set()

    fake_late_done = _make_fake_modal(lambda _a, kw: _PostDeadlineCompleteSb(kw["env"]["RADIANT_GATE_TOKEN"]), captured)
    with pytest.raises(R.InfraUnavailable) as e_late_done:
        inspect_zip_in_modal(
            raw, manifest=manifest, expected_sha256=sha, expected_code_sha256=csha,
            timeout_s=0.15, modal_mod=fake_late_done,
        )
    assert e_late_done.value.code == R.SANDBOX_START_FAILED

    # 9. Confirmed RADIANT_GATE_RECEIVED + failed final stdin drain + exit 137 -> UNZIPPED_TOO_LARGE (not InfraUnavailable).
    class _ReceivedThenOomSb:
        def __init__(self, token: str):
            self._token = token
            self._received_emitted = threading.Event()
            self.returncode = 137
            outer = self

            class _LateAckErrStdin:
                def __init__(self):
                    self._eof = False

                def write(self, _d): pass

                def drain(self):
                    if self._eof:
                        outer._received_emitted.wait(timeout=2.0)
                        raise ConnectionError("broken pipe on OOM")

                def write_eof(self):
                    self._eof = True

            self.stdin = _LateAckErrStdin()

        @property
        def stdout(self):
            yield f"{self._token} {GATE_STARTED_MARKER}\n"
            yield f"{self._token} RADIANT_GATE_RECEIVED\n"
            self._received_emitted.set()
            time.sleep(0.05)

        @property
        def stderr(self):
            return iter(())

        def wait(self, raise_on_termination: bool = False):
            pass

        def terminate(self):
            pass

    fake_rcvd_oom = _make_fake_modal(lambda _a, kw: _ReceivedThenOomSb(kw["env"]["RADIANT_GATE_TOKEN"]), captured)
    with pytest.raises(R.SolutionRejected) as e_rcvd_oom:
        inspect_zip_in_modal(raw, manifest=manifest, expected_sha256=sha, expected_code_sha256=csha, modal_mod=fake_rcvd_oom)
    assert e_rcvd_oom.value.code == R.UNZIPPED_TOO_LARGE

    # 10. Complete verdict followed by stdout stream error before EOF still validates and returns the verdict.
    class _PostVerdictStreamErrSb:
        def __init__(self, token: str):
            self._token = token
            self._key_ready = threading.Event()
            self._key_box: list[bytes] = []
            self.stdin = _FinalDrainFailStdin(self._key_ready, self._key_box)
            self.returncode = 0

        @property
        def stdout(self):
            yield f"{self._token} {GATE_STARTED_MARKER}\n"
            assert self._key_ready.wait(timeout=5.0)
            verdict = {"ok": False, "stage": "g1", "code": R.PATH_ESCAPE, "detail": "bad path", "has_stripped": False}
            sealed = base64.b64encode(
                mg._seal_blob(self._key_box[0], b"result", json.dumps(verdict).encode("utf-8"))
            ).decode("ascii")
            yield f"{self._token} RADIANT_GATE_RESULT {sealed}\n"
            raise ConnectionError("stdout log stream dropped after verdict")

        @property
        def stderr(self):
            return iter(())

        def wait(self, raise_on_termination: bool = False):
            pass

        def terminate(self):
            pass

    fake_post_verdict_err = _make_fake_modal(
        lambda _a, kw: _PostVerdictStreamErrSb(kw["env"]["RADIANT_GATE_TOKEN"]), captured
    )
    res_pve = inspect_zip_in_modal(
        raw, manifest=manifest, expected_sha256=sha, expected_code_sha256=csha, modal_mod=fake_post_verdict_err
    )
    assert res_pve.ok is False and res_pve.error_code == R.PATH_ESCAPE

    # 11. Hung stderr stream on nonzero exit does not stall past _read_stderr_tail deadline.
    stderr_release = threading.Event()

    class _HungStderrSb:
        def __init__(self, token: str):
            self._token = token
            self.stdin = _NoopStdin()
            self.returncode = 2

        @property
        def stdout(self):
            yield f"{self._token} {GATE_STARTED_MARKER}\n"
            yield f"{self._token} RADIANT_GATE_RECEIVED\n"

        @property
        def stderr(self):
            stderr_release.wait(timeout=5.0)
            yield "late stderr\n"

        def wait(self, raise_on_termination: bool = False):
            pass

        def terminate(self):
            stderr_release.set()

    orig_read_stderr = mg._read_stderr_tail
    monkeypatch.setattr(
        mg,
        "_read_stderr_tail",
        lambda sb, max_bytes=mg.GATE_MAX_STDERR_BYTES: orig_read_stderr(sb, max_bytes=max_bytes, timeout_s=0.15),
    )
    fake_hung_stderr = _make_fake_modal(lambda _a, kw: _HungStderrSb(kw["env"]["RADIANT_GATE_TOKEN"]), captured)
    t3 = time.monotonic()
    try:
        with pytest.raises(R.SolutionRejected) as e_hs:
            inspect_zip_in_modal(raw, manifest=manifest, expected_sha256=sha, expected_code_sha256=csha, modal_mod=fake_hung_stderr)
        assert e_hs.value.code == R.ZIP_INVALID
        assert (time.monotonic() - t3) < 2.0
    finally:
        stderr_release.set()
