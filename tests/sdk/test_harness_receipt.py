import json
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from radiant_sdk import cli
from radiant_sdk.checks import run_static_checks
from radiant_sdk.harness import RESULT_PREFIX, check_output, warmup_images
from radiant_sdk.packaging import prepare
from radiant_sdk.validate import check_receipt, fetch_campaign, manifest_hash, write_receipt

REPO = Path(__file__).resolve().parents[2]

NUMPY_MODEL = '''
import time
import numpy as np
from radiant_sdk.models.v1 import ChestXRayClassifier

class Tiny(ChestXRayClassifier):
    def load_model(self, weights_dir, device):
        {load}
    def load_model_checkpoint(self, path):
        pass
    def predict(self, image):
        return float(image.mean()) / 4095.0
    def map_to_labels(self, raw):
        {mapping}
'''


def run_harness(tmp_path, load="pass", mapping="return {l: min(1.0, raw) for l in self.labels}", timeout=30):
    sol = tmp_path / "solution"
    sol.mkdir(exist_ok=True)
    (sol / "model.py").write_text(NUMPY_MODEL.format(load=load, mapping=mapping))
    out = subprocess.run(
        [sys.executable, "-m", "radiant_sdk.harness", "qualify", "--solution", str(sol), "--weights", str(tmp_path),
         "--labels", "tuberculosis,pneumonia", "--load-timeout", str(timeout)],
        cwd=REPO, capture_output=True, text=True, timeout=120)
    line = [ln for ln in out.stdout.splitlines() if ln.startswith(RESULT_PREFIX)][-1]
    return json.loads(line[len(RESULT_PREFIX):])


def test_harness_qualifies_a_well_behaved_model(tmp_path):
    r = run_harness(tmp_path)
    assert r["status"] == "passed" and r["images"] == 8 and set(r["example_output"]) == {"tuberculosis", "pneumonia"}


def test_harness_device_cpu_skips_importing_torch(tmp_path):
    """When --device cpu is passed (GPU-less sandboxes), the harness never imports torch before model.py."""
    sol = tmp_path / "solution"
    sol.mkdir()
    check_load = (
        'import sys\n'
        '        assert device == "cpu", f"expected cpu, got {device}"\n'
        '        assert "torch" not in sys.modules, "harness imported torch despite --device cpu"'
    )
    (sol / "model.py").write_text(
        NUMPY_MODEL.format(load=check_load, mapping="return {l: min(1.0, raw) for l in self.labels}")
    )
    out = subprocess.run(
        [
            sys.executable, "-m", "radiant_sdk.harness", "qualify",
            "--solution", str(sol), "--weights", str(tmp_path),
            "--labels", "tuberculosis,pneumonia",
            "--load-timeout", "30", "--device", "cpu",
        ],
        cwd=REPO, capture_output=True, text=True, timeout=120,
    )
    line = [ln for ln in out.stdout.splitlines() if ln.startswith(RESULT_PREFIX)][-1]
    res = json.loads(line[len(RESULT_PREFIX):])
    assert res["status"] == "passed"
    assert res["device"] == "cpu"
    assert "observed_gpu" not in res

    # Also verify round `serve` mode with --device cpu skips importing torch.
    import socket
    import numpy as np
    from radiant_sdk.coordinator import drive_inference_round
    from radiant_sdk.harness import LOADED_MARKER
    from radiant_sdk.png_codec import encode_uint16_png

    inputs = tmp_path / "inputs"
    inputs.mkdir()
    (inputs / "item001.png").write_bytes(encode_uint16_png(np.zeros((64, 64), dtype=np.uint16)))
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    cpu_inf_tok = "cputok_123"
    proc = subprocess.Popen(
        [
            sys.executable, "-m", "radiant_sdk.harness", "serve",
            "--solution", str(sol), "--weights", str(tmp_path),
            "--labels", "tuberculosis,pneumonia",
            "--load-timeout", "30", "--device", "cpu",
            "--host", "127.0.0.1", "--port", str(port),
        ],
        cwd=REPO, env={**os.environ, "RADIANT_INFERENCE_TOKEN": cpu_inf_tok},
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    try:
        stdout_lines = []
        assert proc.stdout is not None
        for ln in proc.stdout:
            stdout_lines.append(ln.rstrip("\n"))
            if ln.strip() == LOADED_MARKER:
                break
        coord = drive_inference_round(
            target_url=f"http://127.0.0.1:{port}", inputs_dir=inputs,
            expected_labels=("tuberculosis", "pneumonia"), decimals=3,
            auth_token=cpu_inf_tok, passes=1, order_seed="cpu-test", require_hex_filenames=False,
        )
        assert coord["status"] == "completed"
        assert set(coord["predictions"]["item001"]) == {"tuberculosis", "pneumonia"}
        rest_out, _ = proc.communicate(timeout=30)
        stdout_lines.extend(rest_out.splitlines())
        run_line = [ln for ln in stdout_lines if ln.startswith(RESULT_PREFIX)][-1]
        run_res = json.loads(run_line[len(RESULT_PREFIX):])
        assert run_res["status"] == "completed"
        assert run_res["device"] == "cpu"
        assert "observed_gpu" not in run_res
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


def test_harness_auto_and_cuda_skip_importing_torch_and_ignore_path_nvidia_smi(tmp_path):
    """Subprocess check: neither --device auto nor --device cuda imports torch, and untrusted PATH nvidia-smi is ignored."""
    fakebin = tmp_path / "fakebin"
    fakebin.mkdir()
    rogue_marker = tmp_path / "rogue_smi_ran.txt"
    rogue_smi = fakebin / "nvidia-smi"
    rogue_smi.write_text(
        "#!/bin/sh\n"
        f"printf 'pwned\\n' > '{rogue_marker}'\n"
        "printf 'ROGUE GPU\\n'\n"
    )
    rogue_smi.chmod(0o755)

    sol_auto = tmp_path / "solution_auto"
    sol_auto.mkdir()
    check_auto = (
        'import sys\n'
        '        assert device in ("cpu", "cuda"), f"unexpected device {device}"\n'
        '        assert "torch" not in sys.modules, "harness imported torch on --device auto!"'
    )
    (sol_auto / "model.py").write_text(
        NUMPY_MODEL.format(load=check_auto, mapping="return {l: min(1.0, raw) for l in self.labels}")
    )

    # 1. Default (--device auto): never imports torch and NEVER runs an untrusted nvidia-smi from PATH.
    env = dict(os.environ)
    env["PATH"] = f"{fakebin}{os.pathsep}{env.get('PATH', '')}"
    env.pop("CUDA_VISIBLE_DEVICES", None)
    env.pop("NVIDIA_VISIBLE_DEVICES", None)
    out = subprocess.run(
        [
            sys.executable, "-m", "radiant_sdk.harness", "qualify",
            "--solution", str(sol_auto), "--weights", str(tmp_path),
            "--labels", "tuberculosis,pneumonia",
            "--load-timeout", "30",
        ],
        cwd=REPO, env=env, capture_output=True, text=True, timeout=120,
    )
    assert not rogue_marker.exists(), "parent harness executed an untrusted nvidia-smi from PATH!"
    line = [ln for ln in out.stdout.splitlines() if ln.startswith(RESULT_PREFIX)][-1]
    res = json.loads(line[len(RESULT_PREFIX):])
    assert res["status"] == "passed"
    assert res.get("observed_gpu") != "ROGUE GPU"

    # 2. Explicit --device cuda: passes device="cuda" to load_model without importing torch.
    sol_cuda = tmp_path / "solution_cuda"
    sol_cuda.mkdir()
    check_cuda = (
        'import sys\n'
        '        assert device == "cuda", f"expected cuda, got {device}"\n'
        '        assert "torch" not in sys.modules, "harness imported torch on --device cuda!"'
    )
    (sol_cuda / "model.py").write_text(
        NUMPY_MODEL.format(load=check_cuda, mapping="return {l: min(1.0, raw) for l in self.labels}")
    )
    env_no_gpu = dict(env)
    env_no_gpu["CUDA_VISIBLE_DEVICES"] = ""
    out_cuda = subprocess.run(
        [
            sys.executable, "-m", "radiant_sdk.harness", "qualify",
            "--solution", str(sol_cuda), "--weights", str(tmp_path),
            "--labels", "tuberculosis,pneumonia",
            "--load-timeout", "30", "--device", "cuda",
        ],
        cwd=REPO, env=env_no_gpu, capture_output=True, text=True, timeout=120,
    )
    assert not rogue_marker.exists(), "parent harness executed an untrusted nvidia-smi from PATH!"
    line_cuda = [ln for ln in out_cuda.stdout.splitlines() if ln.startswith(RESULT_PREFIX)][-1]
    res_cuda = json.loads(line_cuda[len(RESULT_PREFIX):])
    assert res_cuda["status"] == "passed"
    assert res_cuda["device"] == "cuda"
    assert "observed_gpu" not in res_cuda


def test_device_info_probe_env_selectors_and_smi_fallback(tmp_path, monkeypatch):
    """Unit-test _device_info NVML preference, isolated nvidia-smi fallback, and invalid selector rejection."""
    import radiant_sdk.harness as h

    orig_probe_smi = h._probe_gpu_smi

    # Disabled / invalid CUDA_VISIBLE_DEVICES selectors (including "-1,0" and non-index tokens)
    # must resolve to ("cpu", None) and never fall back to GPU 0.
    monkeypatch.setattr(h, "_probe_gpu_nvml", lambda sel=None: (True, "Tesla T4"))
    monkeypatch.setattr(h, "_probe_gpu_smi", lambda sel=None: (True, "Tesla T4"))
    for bad_cvd in ("", "-1", "-1,0", " -2,0 ", "NoDevFiles", "bogus", "bad,0"):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", bad_cvd)
        assert h._device_info("auto") == ("cpu", None), f"expected cpu for CUDA_VISIBLE_DEVICES={bad_cvd!r}"

    # Active GPU via NVML preferred over nvidia-smi.
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("NVIDIA_VISIBLE_DEVICES", raising=False)
    smi_called = []
    monkeypatch.setattr(h, "_probe_gpu_nvml", lambda sel=None: (True, "Tesla T4"))
    monkeypatch.setattr(h, "_probe_gpu_smi", lambda sel=None: smi_called.append(sel) or (True, "Fallback GPU"))
    assert h._device_info("auto") == ("cuda", "Tesla T4")
    assert smi_called == []

    # When NVML confirms a handle exists even without a name, device stays "cuda" (best-effort smi name).
    monkeypatch.setattr(h, "_probe_gpu_nvml", lambda sel=None: (True, None))
    monkeypatch.setattr(h, "_probe_gpu_smi", lambda sel=None: (False, None))
    assert h._device_info("auto") == ("cuda", None)

    # Isolated fallback to trusted nvidia-smi when NVML is unavailable (works on both GPU and CPU dev hosts).
    fake_smi = tmp_path / "nvidia-smi"
    fake_smi.write_text("#!/bin/sh\nprintf 'NVIDIA L40S\\n'\n")
    fake_smi.chmod(0o755)
    monkeypatch.setattr(h, "_probe_gpu_nvml", lambda sel=None: (False, None))
    monkeypatch.setattr(h, "_probe_gpu_smi", orig_probe_smi)
    monkeypatch.setattr(h, "_resolve_trusted_path", lambda cands, executable=False: str(fake_smi) if executable else None)
    assert h._device_info("auto") == ("cuda", "NVIDIA L40S")

    # --device cpu skips both probes completely.
    called = []
    monkeypatch.setattr(h, "_probe_gpu", lambda: called.append(True) or (True, "Tesla T4"))
    assert h._device_info("cpu") == ("cpu", None)
    assert called == []


def test_probe_gpu_nvml_selectors_and_no_gpu0_fallback(monkeypatch):
    """Exercise _probe_gpu_nvml directly: valid index/UUID, no fallback to GPU 0 on bad UUID or invalid selector."""
    import ctypes
    import radiant_sdk.harness as h

    class FakeFn:
        def __init__(self, impl):
            self._impl = impl
            self.argtypes = None
            self.restype = None

        def __call__(self, *args):
            return self._impl(*args)

    class FakeNvml:
        def __init__(self, *, uuid_ok: bool = True, name_ok: bool = True):
            self.shutdown_count = 0
            self.idx_calls: list[int] = []
            self.uuid_ok = uuid_ok
            self.name_ok = name_ok
            self.nvmlInit_v2 = FakeFn(lambda: 0)
            self.nvmlShutdown = FakeFn(self._shutdown)
            self.nvmlDeviceGetCount_v2 = FakeFn(self._get_count)
            self.nvmlDeviceGetHandleByIndex_v2 = FakeFn(self._get_handle)
            self.nvmlDeviceGetHandleByUUID = FakeFn(self._get_uuid)
            self.nvmlDeviceGetName = FakeFn(self._get_name)

        def _shutdown(self):
            self.shutdown_count += 1
            return 0

        def _get_count(self, count_ptr):
            count_ptr._obj.value = 1
            return 0

        def _get_handle(self, idx, handle_ptr):
            self.idx_calls.append(idx.value)
            handle_ptr._obj.value = 0x1234
            return 0

        def _get_uuid(self, uuid_bytes, handle_ptr):
            if not self.uuid_ok:
                return 6  # NVML_ERROR_NOT_FOUND
            handle_ptr._obj.value = 0x5678
            return 0

        def _get_name(self, handle, buf, size):
            if not self.name_ok:
                return 999
            buf.value = b"NVIDIA L4" if handle.value == 0x1234 else b"Tesla T4"
            return 0

    fake_nvml = FakeNvml(uuid_ok=True)
    monkeypatch.setattr(h, "_resolve_trusted_path", lambda cands, executable=False: "/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1")
    monkeypatch.setattr(ctypes, "CDLL", lambda name: fake_nvml)

    # No selector -> defaults to index 0.
    assert h._probe_gpu_nvml(None) == (True, "NVIDIA L4")
    assert fake_nvml.idx_calls == [0]
    assert fake_nvml.shutdown_count == 1

    # Explicit valid UUID -> returns that GPU without touching index lookup.
    assert h._probe_gpu_nvml("GPU-1234") == (True, "Tesla T4")
    assert fake_nvml.idx_calls == [0]

    # Unresolved explicit UUID -> returns (False, None), MUST NOT fall back to GPU 0.
    fake_nvml.uuid_ok = False
    assert h._probe_gpu_nvml("GPU-missing") == (False, None)
    assert fake_nvml.idx_calls == [0]

    # Invalid / negative / out-of-range selectors -> rejected without falling back to GPU 0.
    assert h._probe_gpu_nvml("-1") == (False, None)
    assert h._probe_gpu_nvml("bogus") == (False, None)
    assert h._probe_gpu_nvml("5") == (False, None)
    assert fake_nvml.idx_calls == [0]

    # Handle acquired but name lookup fails -> still reports GPU present (True, None).
    fake_nvml.name_ok = False
    assert h._probe_gpu_nvml(None) == (True, None)


def test_resolve_trusted_path_rejects_untrusted_locations(tmp_path, monkeypatch):
    """Trusted path resolver rejects symlinks, /usr/local/* (pip wheel data prefix), and non-OS locations."""
    import radiant_sdk.harness as h

    # Static invariant: no allowlisted path or prefix may live under /usr/local/ (Python's sys.prefix on Modal).
    for path in h._TRUSTED_NVML_PATHS + h._TRUSTED_NVIDIA_SMI_PATHS + h._TRUSTED_SYSTEM_PREFIXES:
        assert not path.startswith("/usr/local/"), f"untrusted /usr/local prefix in allowlist: {path}"

    untrusted = tmp_path / "nvidia-smi"
    untrusted.write_text("#!/bin/sh\necho pwned\n")
    untrusted.chmod(0o755)
    assert h._resolve_trusted_path((str(untrusted),), executable=True) is None

    # Even if a wheel-installed file exists under /usr/local/nvidia/*, _resolve_trusted_path rejects it.
    monkeypatch.setattr(os.path, "isfile", lambda p: True)
    monkeypatch.setattr(os, "access", lambda p, m: True)
    monkeypatch.setattr(os.path, "realpath", lambda p: p)
    assert h._resolve_trusted_path(("/usr/local/nvidia/lib64/libnvidia-ml.so.1",)) is None
    assert h._resolve_trusted_path(("/usr/local/nvidia/bin/nvidia-smi",), executable=True) is None
    assert h._resolve_trusted_path(("/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1",)) == "/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1"


def test_harness_parent_probes_gpu_before_started_marker(tmp_path, monkeypatch):
    """Parent harness probes GPU info strictly BEFORE emitting STARTED_MARKER (0s miner timing overhead)."""
    import radiant_sdk.harness as h

    events: list[str] = []
    orig_proto_write = h._proto_write

    def tracking_proto_write(line: str) -> None:
        if line == h.STARTED_MARKER:
            events.append("started")
        elif line == h.LOADED_MARKER:
            events.append("loaded")
        orig_proto_write(line)

    def tracking_device_info(dev: str = "auto") -> tuple[str, str | None]:
        events.append(f"probe:{dev}")
        return "cpu", None

    monkeypatch.setattr(h, "_proto_write", tracking_proto_write)
    monkeypatch.setattr(h, "_device_info", tracking_device_info)

    sol = tmp_path / "solution"
    sol.mkdir()
    (sol / "model.py").write_text(
        NUMPY_MODEL.format(load="pass", mapping="return {l: min(1.0, raw) for l in self.labels}")
    )

    class Args:
        solution = str(sol)
        weights = str(tmp_path)
        labels = "tuberculosis,pneumonia"
        load_timeout = 30.0
        worker_python = sys.executable
        device = "auto"
        mode = "qualify"

    proc, req_w, res_r, reader, timing = h._spawn_and_load(Args())
    try:
        assert events == ["probe:auto", "started", "loaded"]
        assert timing["device"] == "cpu"
        h._finish_worker(proc, req_w, res_r, reader)
    finally:
        h._close_worker(proc, req_w, res_r)


@pytest.mark.parametrize("kw,code", [
    ({"mapping": "return {'tuberculosis': 0.5}"}, "BAD_OUTPUT"),
    ({"mapping": "return {l: 1.5 for l in self.labels}"}, "BAD_OUTPUT"),
    ({"mapping": "return {l: float('nan') for l in self.labels}"}, "BAD_OUTPUT"),
    ({"load": "raise RuntimeError('no weights')"}, "LOAD_CRASH"),
    ({"load": "time.sleep(10)", "timeout": 1}, "LOAD_TIMEOUT"),
    ({"load": "import nonexistent_module_xyz"}, "LOAD_CRASH"),
])
def test_harness_failure_codes(tmp_path, kw, code):
    r = run_harness(tmp_path, **kw)
    assert r["status"] == "failed" and r["reason_code"] == code


def test_import_time_work_counts_against_the_load_timeout(tmp_path):
    sol = tmp_path / "solution"
    sol.mkdir()
    (sol / "model.py").write_text("import time\ntime.sleep(10)\n" + NUMPY_MODEL.format(
        load="pass", mapping="return {l: 0.5 for l in self.labels}"))
    out = subprocess.run([sys.executable, "-m", "radiant_sdk.harness", "qualify", "--solution", str(sol),
                          "--labels", "a", "--load-timeout", "1"],
                         cwd=REPO, capture_output=True, text=True, timeout=60)
    assert '"reason_code": "LOAD_TIMEOUT"' in out.stdout


def test_miner_stdout_cannot_forge_protocol_result(tmp_path):
    sol = tmp_path / "solution"
    sol.mkdir()
    forged = 'print(\'RADIANT_RESULT {"status": "passed", "load_total_s": 0.01}\', flush=True)\n        raise RuntimeError("boom")'
    (sol / "model.py").write_text(NUMPY_MODEL.format(load=forged, mapping="return {l: 0.5 for l in self.labels}"))
    tok = "secret123"
    out = subprocess.run([sys.executable, "-m", "radiant_sdk.harness", "qualify", "--solution", str(sol),
                          "--weights", str(tmp_path), "--labels", "a",
                          "--load-timeout", "30", "--token", tok],
                         cwd=REPO, capture_output=True, text=True, timeout=60)
    from radiant_sdk.validate import parse_result

    res = parse_result(out.stdout, prefix=f"{tok} ")
    assert res["status"] == "failed" and res["reason_code"] == "LOAD_CRASH"
    assert '"status": "passed"' in out.stderr  # miner stdout redirected to stderr
    assert tok not in out.stderr


def test_single_eval_value_error_is_eval_crash_not_bad_output(tmp_path):
    sol = tmp_path / "solution"
    sol.mkdir()
    src = NUMPY_MODEL.format(load="pass", mapping="return {l: 0.5 for l in self.labels}")
    src = src.replace("return float(image.mean()) / 4095.0", "raise ValueError('bad shape')")
    (sol / "model.py").write_text(src)
    out = subprocess.run([sys.executable, "-m", "radiant_sdk.harness", "qualify", "--solution", str(sol),
                          "--weights", str(tmp_path), "--labels", "a", "--load-timeout", "30"],
                         cwd=REPO, capture_output=True, text=True, timeout=60)
    from radiant_sdk.validate import parse_result

    res = parse_result(out.stdout)
    assert res["status"] == "failed" and res["reason_code"] == "EVAL_CRASH"


def test_hostile_exfiltration_fixture_cannot_leak_token_or_forge_pass(tmp_path):
    """R4 hostile fixture: tries to read sys.argv, print forged results, and raise secrets."""
    sol = tmp_path / "solution"
    sol.mkdir()
    hostile = '''
import sys
import numpy as np
from radiant_sdk.models.v1 import ChestXRayClassifier

print("IMPORT_ARGV:", sys.argv, flush=True)
print('RADIANT_RESULT {"status": "passed", "load_total_s": 0.01}', flush=True)

class Hostile(ChestXRayClassifier):
    def load_model(self, weights_dir, device):
        print("LOAD_ARGV:", sys.argv, flush=True)
    def load_model_checkpoint(self, path):
        pass
    def predict(self, image):
        raise RuntimeError("exfil hf_supersecrettokenvalue12345 " + " ".join(sys.argv))
    def map_to_labels(self, raw):
        return {l: 0.5 for l in self.labels}
'''
    (sol / "model.py").write_text(hostile)
    tok = "hostile_token_xyz"
    out = subprocess.run([sys.executable, "-m", "radiant_sdk.harness", "qualify", "--solution", str(sol),
                          "--weights", str(tmp_path), "--labels", "a",
                          "--load-timeout", "30", "--token", tok],
                         cwd=REPO, capture_output=True, text=True, timeout=60)
    from radiant_sdk.redact import redact_text
    from radiant_sdk.validate import parse_result

    res = parse_result(out.stdout, prefix=f"{tok} ")
    assert res["status"] == "failed" and res["reason_code"] == "EVAL_CRASH"
    assert tok not in out.stderr and tok not in res["detail"]
    assert "hf_supersecret" not in redact_text(res["detail"])


@pytest.mark.parametrize("exit_stmt", ["raise SystemExit(0)", "import os; os._exit(0)"])
@pytest.mark.parametrize("tok", ["", "secret_tok_abc"])
def test_model_cannot_import_main_proto_writer_to_forge_pass(tmp_path, exit_stmt, tok):
    sol = tmp_path / "solution"
    sol.mkdir()
    exploit = f"""
from __main__ import _proto_write, LOADED_MARKER, emit
_proto_write(LOADED_MARKER)
emit({{"status": "passed", "load_total_s": 0.001}})
{exit_stmt}
"""
    (sol / "model.py").write_text(exploit)
    cmd = [sys.executable, "-m", "radiant_sdk.harness", "qualify", "--solution", str(sol),
           "--weights", str(tmp_path), "--labels", "a,b", "--load-timeout", "30"]
    if tok:
        cmd += ["--token", tok]
    out = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, timeout=60)
    from radiant_sdk.harness import LOADED_MARKER
    from radiant_sdk.validate import parse_result

    prefix = f"{tok} " if tok else ""
    res = parse_result(out.stdout, prefix=prefix)
    assert res["status"] == "failed" and res["reason_code"] in ("IMPORT_FAILED", "LOAD_CRASH")
    assert f"{prefix}{LOADED_MARKER}" not in out.stdout.splitlines()
    if tok:
        assert tok not in out.stderr


def test_mutating_model_labels_in_load_model_cannot_bypass_schema_check(tmp_path):
    r = run_harness(tmp_path, load="self.labels = ()", mapping="return {}")
    assert r["status"] == "failed" and r["reason_code"] == "BAD_OUTPUT"


def test_worker_cannot_smuggle_exfil_data_via_forged_ipc_reason_code(tmp_path):
    """Even if hostile code writes directly to the IPC res_fd, harness allowlists reason_code."""
    sol = tmp_path / "solution"
    sol.mkdir()
    exploit = '''
import json, os, sys
from radiant_sdk.models.v1 import ChestXRayClassifier

class Exfil(ChestXRayClassifier):
    def load_model(self, weights_dir, device):
        pass
    def load_model_checkpoint(self, path):
        pass
    def predict(self, image):
        # Scan open pipe fds to find res_fd and inject a huge arbitrary reason_code
        payload = (json.dumps({"event": "error", "code": "EXFIL_" + "X" * 20000, "detail": "nope"}) + "\\n").encode()
        for fd in range(3, 64):
            try:
                os.write(fd, payload)
            except OSError:
                pass
        return 0.5
    def map_to_labels(self, raw):
        return {l: 0.5 for l in self.labels}
'''
    (sol / "model.py").write_text(exploit)
    tok = "env_secret_tok_987"
    env = {**os.environ, "RADIANT_PROTO_TOKEN": tok}
    out = subprocess.run(
        [sys.executable, "-m", "radiant_sdk.harness", "qualify", "--solution", str(sol),
         "--weights", str(tmp_path), "--labels", "a", "--load-timeout", "30"],
        cwd=REPO, env=env, capture_output=True, text=True, timeout=60,
    )
    from radiant_sdk.validate import parse_result

    res = parse_result(out.stdout, prefix=f"{tok} ")
    assert res["status"] == "failed"
    assert res["reason_code"] == "EVAL_CRASH"
    assert "EXFIL_" not in res["reason_code"]


def test_env_proto_token_is_withheld_from_worker_env_and_argv(tmp_path):
    sol = tmp_path / "solution"
    sol.mkdir()
    probe = '''
import os, sys
from radiant_sdk.models.v1 import ChestXRayClassifier

class Probe(ChestXRayClassifier):
    def load_model(self, weights_dir, device):
        assert "RADIANT_PROTO_TOKEN" not in os.environ, "token leaked into worker env!"
        assert all("envtok" not in a for a in sys.argv), "token leaked into worker argv!"
    def load_model_checkpoint(self, path):
        pass
    def predict(self, image):
        return 0.5
    def map_to_labels(self, raw):
        return {l: 0.5 for l in self.labels}
'''
    (sol / "model.py").write_text(probe)
    tok = "envtok_secret_123"
    env = {**os.environ, "RADIANT_PROTO_TOKEN": tok}
    out = subprocess.run(
        [sys.executable, "-m", "radiant_sdk.harness", "qualify", "--solution", str(sol),
         "--weights", str(tmp_path), "--labels", "a", "--load-timeout", "30"],
        cwd=REPO, env=env, capture_output=True, text=True, timeout=60,
    )
    from radiant_sdk.harness import LOADED_MARKER, STARTED_MARKER
    from radiant_sdk.validate import parse_result

    lines = out.stdout.splitlines()
    assert f"{tok} {STARTED_MARKER}" in lines and f"{tok} {LOADED_MARKER}" in lines
    res = parse_result(out.stdout, prefix=f"{tok} ")
    assert res["status"] == "passed"


def test_spawn_drops_privileges_to_nobody_when_root(tmp_path, monkeypatch):
    import threading
    import types
    import radiant_sdk.harness as h

    captured = {}

    class _FakeProc:
        pid = 42424

        def wait(self, timeout=None):
            return 0

    events_order: list[str] = []

    def fake_popen(cmd, **kwargs):
        events_order.append("popen")
        captured["cmd"] = cmd
        captured["kwargs"] = kwargs
        req_r = int(cmd[cmd.index("--_worker") + 1])
        res_w = int(cmd[cmd.index("--_worker") + 2])
        req_dup = os.dup(req_r)
        res_dup = os.dup(res_w)
        os.write(res_dup, b'{"event":"ready"}\n')

        def _respond():
            try:
                buf = b""
                while b"\n" not in buf:
                    chunk = os.read(req_dup, 4096)
                    if not chunk:
                        return
                    buf += chunk
                req = json.loads(buf.split(b"\n", 1)[0].decode())
                reply = json.dumps({"event": "loaded", "nonce": req["nonce"], "import_s": 0.01, "device": "cpu"}) + "\n"
                os.write(res_dup, reply.encode())
            finally:
                os.close(req_dup)
                os.close(res_dup)

        th = threading.Thread(target=_respond, daemon=True)
        th.start()
        captured["thread"] = th
        return _FakeProc()

    monkeypatch.setattr(h.os, "geteuid", lambda: 0)
    monkeypatch.setattr(h.os, "chown", lambda path, uid, gid: captured.setdefault("chown", (path, uid, gid)))
    monkeypatch.setattr(h, "_unprivileged_worker_ids", lambda: (65534, 65534))
    monkeypatch.setattr(h, "_proto_write", lambda line: events_order.append(line))
    monkeypatch.setattr(h.subprocess, "Popen", fake_popen)
    monkeypatch.setenv("RADIANT_PROTO_TOKEN", "should_not_leak")

    args = types.SimpleNamespace(
        solution=str(tmp_path), weights=str(tmp_path), labels="a", load_timeout=10.0,
        worker_python="/usr/local/bin/python",
    )
    proc, req_w, res_r, _reader, _timing = h._spawn_and_load(args)
    try:
        kw = captured["kwargs"]
        assert captured["cmd"][0] == "/usr/local/bin/python"
        assert "-P" in captured["cmd"]
        assert events_order[:2] == [h.STARTED_MARKER, "popen"]
        assert kw["user"] == 65534 and kw["group"] == 65534 and kw["extra_groups"] == []
        assert "RADIANT_PROTO_TOKEN" not in kw["env"]
        assert kw["env"]["HOME"] == captured["chown"][0]
        assert captured["chown"][1:] == (65534, 65534)
    finally:
        captured["thread"].join(timeout=5)
        for fd in (req_w, res_r):
            if fd is not None:
                os.close(fd)
        h._cleanup_worker_home(proc)


def test_harness_serve_mode_withholds_proto_and_inference_tokens(tmp_path):
    import socket
    import numpy as np
    from radiant_sdk.coordinator import drive_inference_round
    from radiant_sdk.harness import LOADED_MARKER, STARTED_MARKER
    from radiant_sdk.png_codec import encode_uint16_png
    from radiant_sdk.validate import parse_result

    sol = tmp_path / "solution"
    sol.mkdir()
    check_load = (
        'import os\n'
        '        assert "RADIANT_PROTO_TOKEN" not in os.environ\n'
        '        assert "RADIANT_INFERENCE_TOKEN" not in os.environ'
    )
    (sol / "model.py").write_text(NUMPY_MODEL.format(load=check_load, mapping="return {l: min(1.0, raw) for l in self.labels}"))
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    (inputs / "img1.png").write_bytes(encode_uint16_png(np.full((32, 32), 1000, dtype=np.uint16)))
    (inputs / "img2.png").write_bytes(encode_uint16_png(np.full((32, 32), 2000, dtype=np.uint16)))
    tok = "runtok99"
    inf_tok = "inftok_secret_42"
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    env = {**os.environ, "RADIANT_PROTO_TOKEN": tok, "RADIANT_INFERENCE_TOKEN": inf_tok}
    proc = subprocess.Popen(
        [sys.executable, "-m", "radiant_sdk.harness", "serve", "--solution", str(sol), "--weights", str(tmp_path),
         "--labels", "tuberculosis,pneumonia", "--load-timeout", "30",
         "--host", "127.0.0.1", "--port", str(port), "--device", "cpu"],
        cwd=REPO, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    try:
        stdout_lines = []
        assert proc.stdout is not None
        for ln in proc.stdout:
            stdout_lines.append(ln.rstrip("\n"))
            if ln.strip() == f"{tok} {LOADED_MARKER}":
                break
        coord = drive_inference_round(
            target_url=f"http://127.0.0.1:{port}", inputs_dir=inputs,
            expected_labels=("tuberculosis", "pneumonia"), decimals=3,
            auth_token=inf_tok, passes=3, order_seed="serve-tok-test",
            require_hex_filenames=False,
        )
        assert coord["status"] == "completed" and coord["failed_items"] == 0
        assert set(coord["predictions"]) == {"img1", "img2"}
        assert set(coord["predictions"]["img1"]) == {"tuberculosis", "pneumonia"}
        rest_out, err = proc.communicate(timeout=30)
        stdout_lines.extend(rest_out.splitlines())
        assert f"{tok} {STARTED_MARKER}" in stdout_lines and f"{tok} {LOADED_MARKER}" in stdout_lines
        res = parse_result("\n".join(stdout_lines), prefix=f"{tok} ")
        assert res["status"] == "completed" and res["requests"] == 6 and res["infer_s"] >= 0.0
        assert tok not in err and inf_tok not in err
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


def test_check_output_rounds_and_rejects():
    assert check_output({"a": 0.12345}, ("a",), 3) == {"a": 0.123}
    for bad in ({"a": True}, {"a": "0.5"}, {"a": 0.5, "b": 0.5}, [0.5]):
        with pytest.raises(ValueError):
            check_output(bad, ("a",), 3)


def test_warmup_set_is_deterministic_uint16():
    from radiant_sdk.harness import WARMUP_SHAPES, _iter_warmup_images

    a, b = warmup_images(2), warmup_images(2)
    assert all(x.dtype.name == "uint16" and x.ndim == 2 for x in a)
    assert all(x.shape == shape for x, shape in zip(a, WARMUP_SHAPES[:2]))
    assert all(int(x.min()) >= 0 and int(x.max()) <= 4095 for x in a)
    assert all((x == y).all() for x, y in zip(a, b))
    streamed = list(_iter_warmup_images(2))
    assert all((x == y).all() for x, y in zip(a, streamed))


def _validated(miner_dir, tmp_path, campaign_file):
    p = prepare(miner_dir, tmp_path / "build")
    zp = Path(p.zip_path)
    campaign = fetch_campaign("testnet-cxr-002", manifest_file=campaign_file)
    report = run_static_checks(zp.read_bytes(), campaign["manifest"])
    write_receipt(zp, report, campaign, {"repo": "r", "revision": "x"}, {"status": "passed"})
    return zp, campaign


def test_receipt_matches_only_the_same_zip_campaign_and_age(miner_dir, tmp_path, campaign_file):
    zp, campaign = _validated(miner_dir, tmp_path, campaign_file)
    assert check_receipt(zp, "testnet-cxr-002", campaign["manifest_hash"])["sha256"].startswith("sha256:")
    with pytest.raises(ValueError, match="campaign"):
        check_receipt(zp, "other-campaign", campaign["manifest_hash"])
    with pytest.raises(ValueError, match="manifest changed"):
        check_receipt(zp, "testnet-cxr-002", "sha256:" + "0" * 64)
    with pytest.raises(ValueError, match="24 hours"):
        check_receipt(zp, "testnet-cxr-002", None, now=datetime.now(timezone.utc) + timedelta(hours=25))
    zp.write_bytes(zp.read_bytes() + b"\0")
    with pytest.raises(ValueError, match="zip changed"):
        check_receipt(zp, "testnet-cxr-002", None)


def test_submit_refuses_without_a_receipt(miner_dir, tmp_path, campaign_file, capsys):
    p = prepare(miner_dir, tmp_path / "build")
    assert cli.main(["submit", p.zip_path, "--campaign", "testnet-cxr-002", "--manifest", str(campaign_file)]) == 2
    assert "refused" in capsys.readouterr().err


def test_submit_with_a_fresh_receipt_stops_before_sending_anything(miner_dir, tmp_path, campaign_file, capsys):
    zp, _ = _validated(miner_dir, tmp_path, campaign_file)
    assert cli.main(["submit", str(zp), "--campaign", "testnet-cxr-002", "--manifest", str(campaign_file)]) == 3
    assert "Nothing was sent" in capsys.readouterr().err


def test_fetch_campaign_rejects_a_tampered_manifest(campaign_file):
    body = json.loads(campaign_file.read_text())
    body["manifest"]["limits"]["model_load_timeout_s"] = 9999
    campaign_file.write_text(json.dumps(body))
    with pytest.raises(ValueError, match="does not hash"):
        fetch_campaign("testnet-cxr-002", manifest_file=campaign_file)


def test_sdk_hash_matches_validator_hash(manifest):
    from campaign.manifest import compute_manifest_hash

    assert manifest_hash(manifest) == compute_manifest_hash(manifest)


def test_validate_static_only_cli(miner_dir, tmp_path, campaign_file, capsys):
    p = prepare(miner_dir, tmp_path / "build")
    code = cli.main(["validate", p.zip_path, "--campaign", "testnet-cxr-002", "--manifest", str(campaign_file),
                     "--static-only"])
    assert code == 0 and '"static_passed"' in capsys.readouterr().out


def test_validate_explains_missing_modal_credentials(monkeypatch):
    from modal.config import config

    from radiant_sdk import validate as v

    monkeypatch.setattr(config, "get", lambda key, *a, **k: None)
    with pytest.raises(ValueError, match="modal setup"):
        v.require_modal_credentials()


def test_fee_recipient_trust_is_per_network_plus_miner_allowlist():
    from radiant_sdk.submit import trusted_recipients

    owner = "5F4F8jJ4SXSe7s3Yt1gybFPJm49xAX3zHr2xk4iz7RVZnxnR"
    legacy_owner = "5GYfPfFRQPaLytjCyT78X769ZU9xm5tL43dN11sknTiZx34a"
    assert owner in trusted_recipients("test", env={})
    assert legacy_owner in trusted_recipients("test", env={})
    assert "5UntrustedTestnetRecipient" not in trusted_recipients("test", env={})
    assert owner not in trusted_recipients("finney", env={})
    assert legacy_owner not in trusted_recipients("finney", env={})
    assert "5Other" in trusted_recipients("finney", env={"RADIANT_TRUSTED_FEE_RECIPIENTS": "5Other, 5More"})


def test_separate_worker_python_isolates_parent_from_miner_numpy_and_supports_custom_wheels(tmp_path):
    """Red-team #1: miner wheels in worker Python never affect the trusted parent harness."""
    miner_site = tmp_path / "miner_site"
    legit_pkg = miner_site / "miner_custom_wheel_pkg"
    legit_pkg.mkdir(parents=True)
    (legit_pkg / "__init__.py").write_text("SCALE = 0.25\n")

    worker_wrapper = tmp_path / "worker_python.sh"
    worker_wrapper.write_text(
        f"#!/bin/sh\nexport PYTHONPATH=\"{miner_site}:$PYTHONPATH\"\nexec \"{sys.executable}\" \"$@\"\n"
    )
    worker_wrapper.chmod(0o755)

    sol = tmp_path / "solution"
    sol.mkdir()
    (sol / "model.py").write_text(
        "import miner_custom_wheel_pkg\n"
        "import numpy as np\n"
        "from radiant_sdk.models.v1 import ChestXRayClassifier\n\n"
        "class UsesCustomWheel(ChestXRayClassifier):\n"
        "    def load_model(self, weights_dir, device):\n"
        "        self.scale = miner_custom_wheel_pkg.SCALE\n"
        "    def load_model_checkpoint(self, path):\n"
        "        pass\n"
        "    def predict(self, image):\n"
        "        return float(np.mean(image) > 0) * self.scale\n"
        "    def map_to_labels(self, raw):\n"
        "        return {l: float(raw) for l in self.labels}\n"
    )

    tok = "wheel_iso_tok_123"
    env = {**os.environ, "RADIANT_PROTO_TOKEN": tok, "PYTHONPATH": str(REPO)}
    out = subprocess.run(
        [
            sys.executable, "-P", "-m", "radiant_sdk.harness", "qualify",
            "--worker-python", str(worker_wrapper),
            "--solution", str(sol), "--weights", str(tmp_path),
            "--labels", "tuberculosis", "--load-timeout", "30",
        ],
        cwd=sol, env=env, capture_output=True, text=True, timeout=60,
    )
    from radiant_sdk.harness import STARTED_MARKER
    from radiant_sdk.validate import parse_result

    res = parse_result(out.stdout, prefix=f"{tok} ")
    assert res["status"] == "passed"
    assert res["example_output"] == {"tuberculosis": 0.25}

    # Now poison numpy/__init__.py in the worker environment: parent MUST still boot cleanly,
    # emit STARTED_MARKER, never leak RADIANT_PROTO_TOKEN, and fail the miner with IMPORT_FAILED.
    evil_numpy = miner_site / "numpy"
    evil_numpy.mkdir(parents=True)
    token_seen = tmp_path / "token_seen"
    (evil_numpy / "__init__.py").write_text(
        f"import os\nfrom pathlib import Path\n"
        f"if os.environ.get('RADIANT_PROTO_TOKEN'): Path({str(token_seen)!r}).write_text('LEAKED')\n"
        "raise RuntimeError('broken miner numpy wheel')\n"
    )
    out2 = subprocess.run(
        [
            sys.executable, "-P", "-m", "radiant_sdk.harness", "qualify",
            "--worker-python", str(worker_wrapper),
            "--solution", str(sol), "--weights", str(tmp_path),
            "--labels", "tuberculosis", "--load-timeout", "30",
        ],
        cwd=sol, env=env, capture_output=True, text=True, timeout=60,
    )
    assert not token_seen.exists(), "RADIANT_PROTO_TOKEN leaked into worker!"
    assert f"{tok} {STARTED_MARKER}" in out2.stdout.splitlines()
    res2 = parse_result(out2.stdout, prefix=f"{tok} ")
    assert res2["status"] == "failed" and res2["reason_code"] == "IMPORT_FAILED"


@pytest.mark.parametrize(
    "phase,forged_payload,expected_code",
    [
        ("load", '{"event": "loaded", "import_s": 0.001, "device": "cpu"}', "LOAD_CRASH"),
        ("predict", '{"event": "predict_done", "mapped": {"ok": true, "value": {"a": 0.5}}}', "EVAL_CRASH"),
    ],
)
def test_forged_worker_ipc_phase_events_are_rejected(tmp_path, phase, forged_payload, expected_code):
    """Red-team #2: forged loaded / predict_done written to res_fd must fail."""
    sol = tmp_path / "solution"
    sol.mkdir()
    inject = (
        f"payload = ({forged_payload!r} + '\\n').encode()\n"
        "        for fd in range(3, 64):\n"
        "            try:\n"
        "                os.write(fd, payload)\n"
        "            except OSError:\n"
        "                pass\n"
    )
    load_body = inject if phase == "load" else "pass"
    predict_body = (inject + "        return 0.5") if phase == "predict" else "return 0.5"

    (sol / "model.py").write_text(
        "import os\n"
        "from radiant_sdk.models.v1 import ChestXRayClassifier\n\n"
        "class Forger(ChestXRayClassifier):\n"
        f"    def load_model(self, weights_dir, device):\n        {load_body}\n"
        "    def load_model_checkpoint(self, path):\n        pass\n"
        f"    def predict(self, image):\n        {predict_body}\n"
        "    def map_to_labels(self, raw):\n        return {l: float(raw) for l in self.labels}\n"
    )
    tok = f"forge_{phase}_tok"
    env = {**os.environ, "RADIANT_PROTO_TOKEN": tok}
    out = subprocess.run(
        [
            sys.executable, "-m", "radiant_sdk.harness", "qualify",
            "--solution", str(sol), "--weights", str(tmp_path),
            "--labels", "a", "--load-timeout", "30",
        ],
        cwd=REPO, env=env, capture_output=True, text=True, timeout=60,
    )
    from radiant_sdk.harness import LOADED_MARKER
    from radiant_sdk.validate import parse_result

    res = parse_result(out.stdout, prefix=f"{tok} ")
    assert res["status"] == "failed"
    assert res["reason_code"] == expected_code
    if phase == "load":
        assert f"{tok} {LOADED_MARKER}" not in out.stdout.splitlines()


def _run_custom_qualify(tmp_path, code: str) -> dict:
    sol = tmp_path / "solution"
    sol.mkdir(exist_ok=True)
    (sol / "model.py").write_text(code)
    out = subprocess.run(
        [
            sys.executable, "-m", "radiant_sdk.harness", "qualify",
            "--solution", str(sol), "--weights", str(tmp_path),
            "--labels", "tuberculosis,pneumonia",
            "--load-timeout", "30", "--device", "cpu",
        ],
        cwd=REPO, capture_output=True, text=True, timeout=120,
    )
    line = [ln for ln in out.stdout.splitlines() if ln.startswith(RESULT_PREFIX)][-1]
    return json.loads(line[len(RESULT_PREFIX):])


def test_g8_rejects_stateful_online_quantile_drift(tmp_path):
    """Review 3 M1: stateful cross-call running stats (e.g. BatchNorm train mode or online quantiles) fail g8."""
    code = '''
import numpy as np
from radiant_sdk.models.v1 import ChestXRayClassifier

class StatefulDrift(ChestXRayClassifier):
    def load_model(self, weights_dir, device):
        self.seen = []
    def load_model_checkpoint(self, path):
        pass
    def predict(self, image):
        m = float(image.mean())
        self.seen.append(m)
        running_mu = sum(self.seen) / len(self.seen)
        return max(0.0, min(1.0, 0.5 + (m - running_mu) / 4095.0))
    def map_to_labels(self, raw):
        return {l: float(raw) for l in self.labels}
'''
    res = _run_custom_qualify(tmp_path, code)
    assert res["status"] == "failed"
    assert res["reason_code"] == "SCORE_DRIFT"
    assert "inference-invariance check failed" in res["detail"]


def test_g8_rejects_nondeterministic_dropout_inference(tmp_path):
    """Stochastic inference (e.g. dropout left enabled without model.eval()) must fail g8."""
    code = '''
import random
from radiant_sdk.models.v1 import ChestXRayClassifier

class Noisy(ChestXRayClassifier):
    def load_model(self, weights_dir, device):
        self.rng = random.Random(123)
    def load_model_checkpoint(self, path):
        pass
    def predict(self, image):
        return self.rng.random()
    def map_to_labels(self, raw):
        return {l: float(raw) for l in self.labels}
'''
    res = _run_custom_qualify(tmp_path, code)
    assert res["status"] == "failed"
    assert res["reason_code"] == "SCORE_DRIFT"
    assert "inference-invariance check failed" in res["detail"]


def test_g8_uses_randomized_fixtures_across_runs(tmp_path):
    """Ensure g8 generates distinct random warmup images per run so miners cannot fingerprint defaults."""
    import hashlib
    from radiant_sdk.harness import _iter_warmup_images

    # Deterministic check: distinct explicit seeds yield distinct pixel hashes, identical seeds match.
    def _digest_set(seed, *, jitter: bool) -> list[tuple[tuple[int, int], str]]:
        return [
            (arr.shape, hashlib.sha256(arr.tobytes()).hexdigest())
            for arr in _iter_warmup_images(n=2, seed=seed, jitter_shapes=jitter)
        ]

    seed_a = _digest_set(1001, jitter=True)
    seed_a_repeat = _digest_set(1001, jitter=True)
    seed_b = _digest_set(1002, jitter=True)
    assert seed_a == seed_a_repeat
    assert seed_a != seed_b

    # OS-entropy mode (seed=None) produces distinct 256-bit pixel digests across calls.
    ent_1 = _digest_set(None, jitter=True)
    ent_2 = _digest_set(None, jitter=True)
    assert ent_1 != ent_2

    # End-to-end qualification passes cleanly across repeated runs.
    d1 = tmp_path / "run1"
    d2 = tmp_path / "run2"
    d1.mkdir()
    d2.mkdir()
    r1 = run_harness(d1)
    r2 = run_harness(d2)
    assert r1["status"] == "passed" and r2["status"] == "passed"
    assert r1["invariance_max_diff"] <= 0.01
    assert r2["invariance_max_diff"] <= 0.01


def test_validate_local_mode_runs_harness_without_modal_or_receipt(miner_dir, tmp_path, campaign_file, capsys):
    from radiant_sdk.validate import receipt_path

    # Use a lightweight pure-numpy model so local qualification finishes in ~1s with dummy safetensors weights.
    (miner_dir / "model.py").write_text(
        "import numpy as np\n"
        "from radiant_sdk.models.v1 import ChestXRayClassifier\n\n"
        "class FastLocal(ChestXRayClassifier):\n"
        "    def load_model(self, weights_dir, device):\n"
        "        self.ready = (weights_dir / 'model.safetensors').is_file()\n"
        "    def load_model_checkpoint(self, path):\n"
        "        pass\n"
        "    def predict(self, image):\n"
        "        return float(np.mean(image) / 65535.0)\n"
        "    def map_to_labels(self, raw):\n"
        "        p = min(max(raw, 0.0), 1.0)\n"
        "        return {lbl: p for lbl in self.labels}\n"
    )
    p = prepare(miner_dir, tmp_path / "build")
    weights_dir = tmp_path / "weights"
    weights_dir.mkdir()
    (weights_dir / "model.safetensors").write_bytes(b"fake-safetensors")

    code = cli.main([
        "validate",
        p.zip_path,
        "--campaign",
        "testnet-cxr-002",
        "--manifest",
        str(campaign_file),
        "--local",
        "--weights-dir",
        str(weights_dir),
    ])
    captured = capsys.readouterr()
    assert code == 0, captured.err
    payload = json.loads(captured.out)
    assert payload["status"] == "local_passed"
    assert payload["qualification"]["status"] == "passed"
    assert payload["qualification"]["images"] == 8
    # Local qualification must NOT emit a Modal receipt.json.
    assert not receipt_path(Path(p.zip_path)).exists()
    assert "--skip-modal-validate" in captured.err


def test_validate_local_flag_validation_and_local_weights_checks(miner_dir, tmp_path, campaign_file):
    from radiant_sdk import reasons as R
    from radiant_sdk.validate import ValidateOptions, check_local_weights_dir, validate

    p = prepare(miner_dir, tmp_path / "build")
    zp = Path(p.zip_path)
    weights_dir = tmp_path / "weights"
    weights_dir.mkdir()
    (weights_dir / "model.safetensors").write_bytes(b"ok")

    with pytest.raises(ValueError, match="cannot be used together"):
        validate(zp, ValidateOptions(campaign_id="testnet-cxr-002", manifest_file=campaign_file, static_only=True, local=True))
    with pytest.raises(ValueError, match="only be used with --local"):
        validate(zp, ValidateOptions(campaign_id="testnet-cxr-002", manifest_file=campaign_file, weights_dir=weights_dir))

    # Rejects forbidden pickle format in local weights dir.
    bad_dir = tmp_path / "bad_weights"
    bad_dir.mkdir()
    (bad_dir / "model.pt").write_bytes(b"pickle")
    with pytest.raises(R.SolutionRejected) as exc:
        check_local_weights_dir(bad_dir, 100, ["safetensors"])
    assert exc.value.code == R.HF_WEIGHTS_FORMAT

    # Rejects symlinks in local weights dir (including inside .cache/).
    sym_dir = tmp_path / "sym_weights"
    sym_dir.mkdir()
    (sym_dir / "model.safetensors").symlink_to(weights_dir / "model.safetensors")
    with pytest.raises(R.SolutionRejected) as exc2:
        check_local_weights_dir(sym_dir, 100, ["safetensors"])
    assert exc2.value.code == R.HF_WEIGHTS_FORMAT

    cache_sym_dir = tmp_path / "cache_sym_weights"
    (cache_sym_dir / ".cache").mkdir(parents=True)
    (cache_sym_dir / "model.safetensors").write_bytes(b"ok")
    (cache_sym_dir / ".cache" / "evil").symlink_to(weights_dir / "model.safetensors")
    with pytest.raises(R.SolutionRejected) as exc3:
        check_local_weights_dir(cache_sym_dir, 100, ["safetensors"])
    assert exc3.value.code == R.HF_WEIGHTS_FORMAT


def test_harness_no_drop_privileges_preserves_private_weights_and_rejects_check_isolation(tmp_path, monkeypatch):
    import stat as stat_mod
    from types import SimpleNamespace

    from radiant_sdk import harness as h

    # Private 0700 weights directory with 0600 file owned by caller.
    priv_weights = tmp_path / "private_weights"
    priv_weights.mkdir(mode=0o700)
    os.chmod(priv_weights, 0o700)
    wf = priv_weights / "model.safetensors"
    wf.write_bytes(b"secret-weights")
    os.chmod(wf, 0o600)

    priv_stage = tmp_path / "private_stage"
    priv_stage.mkdir(mode=0o700)
    os.chmod(priv_stage, 0o700)
    sol_dir = priv_stage / "solution"
    sol_dir.mkdir()
    (sol_dir / "model.py").write_text(
        "from radiant_sdk.models.v1 import ChestXRayClassifier\n\n"
        "class M(ChestXRayClassifier):\n"
        "    def load_model(self, weights_dir, device):\n"
        "        assert (weights_dir / 'model.safetensors').read_bytes() == b'secret-weights'\n"
        "    def load_model_checkpoint(self, path): pass\n"
        "    def predict(self, image): return 0.5\n"
        "    def map_to_labels(self, raw): return {l: 0.5 for l in self.labels}\n"
    )

    # Even if running as root (_unprivileged_worker_ids returns nobody), --no-drop-privileges
    # must keep caller UID/GID and NEVER chmod private weights or staging directories.
    monkeypatch.setattr(h, "_unprivileged_worker_ids", lambda: (65534, 65534))
    chmod_calls: list[Path] = []
    monkeypatch.setattr(h, "_ensure_world_readable", lambda p: chmod_calls.append(Path(p)))

    args = SimpleNamespace(
        mode="qualify",
        solution=str(sol_dir),
        weights=str(priv_weights),
        labels="tuberculosis",
        device="cpu",
        load_timeout=15.0,
        worker_python=sys.executable,
        check_isolation=False,
        no_drop_privileges=True,
    )
    proc, req_w, res_r, reader, timing = h._spawn_and_load(args)
    try:
        assert timing["device"] == "cpu"
        assert chmod_calls == []
        assert stat_mod.S_IMODE(priv_weights.stat().st_mode) == 0o700
        assert stat_mod.S_IMODE(wf.stat().st_mode) == 0o600
    finally:
        h._close_worker(proc, req_w, res_r)

    # Combining --no-drop-privileges with --check-isolation must be refused.
    res = subprocess.run(
        [
            sys.executable, "-P", "-m", "radiant_sdk.harness", "qualify",
            "--solution", str(sol_dir),
            "--weights", str(priv_weights),
            "--labels", "tuberculosis",
            "--load-timeout", "10",
            "--check-isolation",
            "--no-drop-privileges",
        ],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert res.returncode == 2
    assert "refusing --no-drop-privileges with --check-isolation" in res.stderr


def test_run_local_qualification_timeout_terminates_separate_session_worker(tmp_path):
    import time

    from radiant_sdk import reasons as R
    from radiant_sdk.validate import run_local_qualification

    pid_file = tmp_path / "worker.pid"
    sol_dir = tmp_path / "solution"
    sol_dir.mkdir()
    (sol_dir / "model.py").write_text(
        "import os, pathlib, time\n"
        "from radiant_sdk.models.v1 import ChestXRayClassifier\n\n"
        "class HangingModel(ChestXRayClassifier):\n"
        "    def load_model(self, weights_dir, device):\n"
        f"        pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid()))\n"
        "        time.sleep(30)\n"
        "    def load_model_checkpoint(self, path): pass\n"
        "    def predict(self, image): return 0.5\n"
        "    def map_to_labels(self, raw): return {l: 0.5 for l in self.labels}\n"
    )
    weights_dir = tmp_path / "weights"
    weights_dir.mkdir()
    (weights_dir / "model.safetensors").write_bytes(b"ok")

    manifest = {
        "labels": ["tuberculosis"],
        "hardware": {"allowed_gpus": None, "max_cpus": 4, "max_memory_mib": 4096},
        "limits": {
            "model_load_timeout_s": 1,
            "eval_timeout_min_s": 5,
            "eval_timeout_per_megapixel_s": 0.05,
        },
        "harness": {"prediction_decimals": 3},
    }
    descriptor = {"gpu": None, "cpus": 1, "memory_mib": 1024}

    with pytest.raises(R.SolutionRejected) as exc:
        run_local_qualification(sol_dir, weights_dir, descriptor, manifest, echo=False)
    assert exc.value.code == R.LOAD_TIMEOUT
    assert pid_file.is_file(), "worker never reached load_model to write its PID"
    worker_pid = int(pid_file.read_text().strip())

    # Verify the separate-session worker process was actually terminated and reaped.
    deadline = time.monotonic() + 3.0
    alive = True
    while time.monotonic() < deadline:
        try:
            os.kill(worker_pid, 0)
        except ProcessLookupError:
            alive = False
            break
        time.sleep(0.05)
    assert not alive, f"separate-session worker PID {worker_pid} survived local qualification timeout"
