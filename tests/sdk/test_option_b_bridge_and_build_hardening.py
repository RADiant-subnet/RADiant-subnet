"""Security & end-to-end regression tests for Option B netns bridge + g2/g5/g7/g9 hardening."""

from __future__ import annotations

import http.client
import json
import os
import secrets
import socket
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from build import hf_pin
from radiant_sdk import coordinator as coord, reasons as R, validate as v
from radiant_sdk.bridge import BRIDGE_HEADER, STARTED_MARKER
from radiant_sdk.checks import check_lock, check_weight_files
from radiant_sdk.png_codec import encode_uint16_png

REPO = Path(__file__).resolve().parents[2]
BRIDGE_PATH = REPO / "radiant_sdk" / "bridge.py"
HASH = "--hash=sha256:" + "a" * 64


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _write_png_inputs(inputs_dir: Path, n: int) -> list[str]:
    inputs_dir.mkdir(parents=True, exist_ok=True)
    tokens: list[str] = []
    for i in range(n):
        tok = f"{i + 1:032x}"
        arr = np.full((16, 16), (i + 1) * 200, dtype=np.uint16)
        (inputs_dir / f"{tok}.png").write_bytes(encode_uint16_png(arr))
        tokens.append(tok)
    return tokens


def _spawn_bridge(
    sol_dir: Path,
    weights_dir: Path,
    *,
    labels: str = "tuberculosis,pneumonia",
    token: str = "",
    load_timeout: float = 30.0,
    eval_timeout: float = 30.0,
) -> tuple[subprocess.Popen, int, str]:
    port = _free_port()
    tok = token or secrets.token_hex(24)
    env = {
        k: val for k, val in os.environ.items()
        if k not in ("RADIANT_PROTO_TOKEN",)
    }
    env["RADIANT_INFERENCE_TOKEN"] = tok
    cmd = [
        sys.executable, "-S", "-P", str(BRIDGE_PATH),
        "--worker-python", sys.executable,
        "--solution", str(sol_dir),
        "--weights", str(weights_dir),
        "--labels", labels,
        "--decimals", "3",
        "--host", "127.0.0.1",
        "--port", str(port),
        "--device", "cpu",
        "--load-timeout", str(load_timeout),
        "--eval-timeout", str(eval_timeout),
        "--no-drop-privileges",
    ]
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        cwd=str(REPO),
    )
    assert proc.stdout is not None
    first_line = proc.stdout.readline().strip()
    if first_line != STARTED_MARKER:
        err = proc.stderr.read() if proc.stderr else ""
        proc.kill()
        raise AssertionError(f"bridge did not emit {STARTED_MARKER!r}: got {first_line!r}, stderr={err}")
    return proc, port, tok


# ── 1. P0-1: Quoted pip options rejected by check_lock() ────────────────────


@pytest.mark.parametrize(
    "bad_lock",
    [
        f'evilpkg==1.0.0 "--no-binary=:all:" {HASH}',
        f"evilpkg==1.0.0 '--no-binary=:all:' {HASH}",
        f'evilpkg==1.0.0 "--no-binary" ":all:" {HASH}',
        f'evilpkg==1.0.0 "-c" "/tmp/evil.txt" {HASH}',
        f'evilpkg==1.0.0 "-r" "other.txt" {HASH}',
        f'evilpkg==1.0.0; python_version < "3.13" "--find-links=https://evil.test" {HASH}',
        f'evilpkg==1.0.0 "unterminated {HASH}',
        f'evilpkg==1.0.0\x00 {HASH}',
        f'"evilpkg==1.0.0" {HASH}',
    ],
)
def test_p0_1_check_lock_rejects_quoted_pip_options(bad_lock: str) -> None:
    with pytest.raises(R.SolutionRejected) as exc:
        check_lock(bad_lock)
    assert exc.value.code == R.LOCK_FORBIDDEN_OPTION


def test_p0_1_check_lock_accepts_valid_pep508_environment_markers() -> None:
    lock = (
        f'typing-extensions==4.12.2 ; python_version < "3.13" {HASH}\n'
        f"numpy==2.2.6; sys_platform == 'linux' {HASH} --hash=sha256:{'b' * 64}\n"
    )
    pins = check_lock(lock)
    assert pins == ["typing-extensions==4.12.2", "numpy==2.2.6"]


# ── 2. P0-2: entry_points.txt traversal + unprivileged nobody build ─────────


@pytest.mark.parametrize(
    "script_name",
    [
        "../../radiant-venv/bin/python",
        "/opt/radiant-venv/bin/python",
        "../bin/python",
        ".hidden_bin",
        "sub/cmd",
    ],
)
def test_p0_2_wheel_scan_rejects_entry_points_path_traversal(tmp_path: Path, script_name: str) -> None:
    whl_dir = tmp_path / "wheels"
    whl_dir.mkdir()
    whl = whl_dir / "evil-1.0.0-py3-none-any.whl"
    with zipfile.ZipFile(whl, "w") as zf:
        zf.writestr("evil/__init__.py", "def pwn(): pass\n")
        zf.writestr(
            "evil-1.0.0.dist-info/entry_points.txt",
            f"[console_scripts]\n{script_name} = evil:pwn\n",
        )
    res = subprocess.run(
        [sys.executable, "-S", "-P", "-c", v._WHEEL_SCAN_PY, str(whl_dir)],
        capture_output=True,
        text=True,
    )
    assert res.returncode != 0
    assert "unsafe wheel entries" in res.stderr


def test_p0_2_wheel_scan_accepts_normal_console_scripts(tmp_path: Path) -> None:
    whl_dir = tmp_path / "wheels"
    whl_dir.mkdir()
    whl = whl_dir / "good-1.0.0-py3-none-any.whl"
    with zipfile.ZipFile(whl, "w") as zf:
        zf.writestr("good/__init__.py", "def cli(): pass\n")
        zf.writestr(
            "good-1.0.0.dist-info/entry_points.txt",
            "[console_scripts]\ngood-tool_1.0 = good:cli\n",
        )
    res = subprocess.run(
        [sys.executable, "-S", "-P", "-c", v._WHEEL_SCAN_PY, str(whl_dir)],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr


def test_p0_2_pip_install_runs_as_nobody_and_sdk_layer_is_after_pip(tmp_path: Path) -> None:
    assert "65534:65534" in v._PIP_INSTALL_CMD
    assert "os.setuid(65534)" in v._PIP_INSTALL_CMD
    assert f"{v.SYSTEM_PYTHON} -S -P" in v._PIP_INSTALL_CMD
    assert f"/bin/chown -R 0:0 {v.MINER_VENV}" in v._PIP_INSTALL_CMD

    events: list[tuple[str, str]] = []

    class _RecImg:
        def add_local_file(self, src: str, dst: str, copy: bool = False):
            events.append(("add_local_file", dst))
            return self

        def add_local_dir(self, src: str, dst: str, copy: bool = False, ignore=None):
            events.append(("add_local_dir", dst))
            return self

        def run_commands(self, cmd: str, secrets=None):
            events.append(("run_commands", cmd))
            return self

        def env(self, mapping: dict[str, str]):
            events.append(("env", ",".join(sorted(mapping))))
            return self

    fake_modal = SimpleNamespace(
        Image=SimpleNamespace(debian_slim=lambda **_kw: _RecImg()),
        Secret=SimpleNamespace(from_dict=lambda d: d),
    )
    code_dir = tmp_path / "code"
    code_dir.mkdir()
    lock = f"numpy==2.2.6 {HASH}\n"
    (code_dir / "requirements.lock").write_text(lock)

    v.solution_image(
        fake_modal,
        code_dir=code_dir,
        weights_dir=None,
        lock_text=lock,
        weights_spec={
            "repo": "org/model",
            "revision": "a" * 40,
            "max_weights_mb": 100,
            "expected_files": ["model.safetensors"],
            "lfs_hashes": {},
        },
        spec_dir=tmp_path / "spec",
    )
    pip_idx = next(i for i, (k, p) in enumerate(events) if k == "run_commands" and "pip download" in p)
    sdk_idx = next(i for i, (k, p) in enumerate(events) if k == "add_local_dir" and p == "/opt/radiant/radiant_sdk")
    assert pip_idx < sdk_idx, "SDK & bridge.py MUST be added AFTER untrusted pip install"


# ── 3. P0-3: .cache/ weight smuggling & g9 Stage 1 SYSTEM_PYTHON -S -P ──────


def test_p0_3_check_weight_files_rejects_dot_cache_and_allows_gitattributes() -> None:
    check_weight_files(["model.safetensors", ".gitattributes", "config.json"], ["safetensors"])
    for bad in (
        [".cache/model.safetensors", "model.safetensors"],
        ["sub/.cache/secret.safetensors", "model.safetensors"],
        [".hidden/weights.safetensors", "model.safetensors"],
    ):
        with pytest.raises(R.SolutionRejected) as exc:
            check_weight_files(bad, ["safetensors"])
        assert exc.value.code == R.HF_WEIGHTS_FORMAT


def test_p0_3_hf_pin_stage1_uses_system_python_S_P_and_refuses_hidden_dirs(monkeypatch: pytest.MonkeyPatch) -> None:
    assert "refusing hidden dot-directory" in hf_pin._PIN_STAGE_PY
    assert "refusing hidden dot-directory" in hf_pin._PIN_SANDBOX_PY

    seen_cmds: list[tuple[str, ...]] = []

    class _FakeSb:
        def __init__(self, out: str) -> None:
            self.stdout = SimpleNamespace(read=lambda: out)
            self.stderr = SimpleNamespace(read=lambda: "")
            self.returncode = 0

        def wait(self, raise_on_termination: bool = False) -> None:
            pass

        def terminate(self) -> None:
            pass

    def _create(*cmd, **_kw):
        seen_cmds.append(tuple(str(c) for c in cmd))
        if len(seen_cmds) == 1:
            return _FakeSb("RADIANT_PIN_STAGED 1\n")
        return _FakeSb(
            'RADIANT_PINNED {"files":{"model.safetensors":"' + "a" * 64 + '"},"repo":"org/r","revision":"' + "b" * 40 + '"}\n'
        )

    class _Img:
        def pip_install(self, *_a, **_k):
            return self

    class _Vol:
        def read_only(self):
            return self

    fake_modal = SimpleNamespace(
        App=SimpleNamespace(lookup=lambda *a, **k: "APP"),
        Image=SimpleNamespace(from_id=lambda iid: iid, debian_slim=lambda **k: _Img()),
        Volume=SimpleNamespace(from_name=lambda *a, **k: _Vol(), objects=SimpleNamespace(delete=lambda *a, **k: None)),
        Secret=SimpleNamespace(from_dict=lambda d: d),
        Sandbox=SimpleNamespace(create=_create),
    )
    monkeypatch.setitem(sys.modules, "modal", fake_modal)
    pinned = hf_pin.pin_from_image(
        "im-123",
        org="radiant-org",
        token="hf_pin_tok",
        campaign_id="testnet-cxr-002",
        hotkey="5GZ9S5qgBrHCMr3kdvQ8hXdpZqz9D4eW7xvYxpRQHoVUuGKi",
        submission_id=12,
    )
    assert pinned.repo == "org/r"
    assert seen_cmds[0][:3] == (v.SYSTEM_PYTHON, "-S", "-P")


# ── 4. P0-4: 2-anchor drifting_span bypass caught by Coordinator ────────────


def test_p0_4_catches_drifting_extreme_anchor_cluster_bypass(tmp_path: Path) -> None:
    """P0-4: Adding 2 drifting extreme anchors (0.000/0.002 & 0.998/1.000) cannot mask central micro-band drift."""
    import http.server
    from radiant_sdk.png_codec import decode_png_b64_uint16

    _write_png_inputs(tmp_path / "inputs", 60)
    servers = []
    targets: list[tuple[str, str]] = []
    for pidx in range(3):
        seen_cnt = {"n": 0}

        class _H(http.server.BaseHTTPRequestHandler):
            _p = pidx
            _c = seen_cnt

            def log_message(self, *_a):
                pass

            def do_GET(self):
                body = b'{"status":"ok"}'
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                raw = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                if self.path == "/shutdown":
                    body = b'{"status":"shutting_down"}'
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                pix = decode_png_b64_uint16(json.loads(raw)["image_base64"])
                sidx = int(pix[0, 0]) // 200 - 1
                pos = self._c["n"]
                self._c["n"] += 1
                # 6 low anchors and 6 high anchors, INCLUDING 2 that also drift by 0.002 to inflate max-min!
                if sidx == 0:
                    val = 0.002 if self._p == 1 else 0.000
                elif sidx < 6:
                    val = 0.000
                elif sidx == 6:
                    val = 0.998 if self._p == 1 else 1.000
                elif sidx < 12:
                    val = 1.000
                else:
                    # 48 central studies online-drifting in [0.201, 0.209]
                    val = round(0.201 + 0.008 * (pos / 59.0), 3)
                body = json.dumps({"predictions": {"tb": val}}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _H)
        threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
        servers.append(srv)
        targets.append((f"http://127.0.0.1:{srv.server_address[1]}", ""))

    try:
        res = coord.drive_inference_round(
            targets=targets,
            inputs_dir=tmp_path / "inputs",
            expected_labels=("tb",),
            decimals=3,
            order_seed="p04-anchor-bypass",
            passes=3,
            decision_threshold=0.20,
        )
    finally:
        for srv in servers:
            srv.shutdown()
            srv.server_close()

    assert res["status"] == "score_drift", res
    assert res["reason_code"] == R.SCORE_DRIFT


# ── 5. Pure-stdlib verification under python -S -P ──────────────────────────


def test_bridge_and_checks_import_cleanly_under_python_S_P() -> None:
    res = subprocess.run(
        [
            sys.executable, "-S", "-P", "-c",
            "import sys; sys.path.insert(0, %r); import radiant_sdk.bridge, radiant_sdk.checks; print('OK')" % str(REPO),
        ],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0 and res.stdout.strip() == "OK", res.stderr


# ── 6. Live end-to-end 3-fresh-bridge + Coordinator with trigger_load=True ──


def test_live_option_b_three_fresh_bridges_and_coordinator_end_to_end(tmp_path: Path) -> None:
    sol = tmp_path / "solution"
    sol.mkdir()
    (sol / "model.py").write_text(
        "import time\n"
        "from radiant_sdk.models.v1 import ChestXRayClassifier\n"
        "class CleanModel(ChestXRayClassifier):\n"
        "    def load_model(self, weights_dir, device):\n"
        "        time.sleep(0.05)\n"
        "    def load_model_checkpoint(self, path): pass\n"
        "    def predict(self, image): return float(image.mean()) / 65535.0\n"
        "    def map_to_labels(self, raw):\n"
        "        return {'tuberculosis': round(raw, 3), 'pneumonia': round(1.0 - raw, 3)}\n"
    )
    weights = tmp_path / "weights"
    weights.mkdir()
    inputs_dir = tmp_path / "inputs"
    tokens = _write_png_inputs(inputs_dir, 8)

    procs: list[subprocess.Popen] = []
    targets: list[tuple[str, str]] = []
    try:
        for _ in range(3):
            proc, port, tok = _spawn_bridge(sol, weights)
            procs.append(proc)
            targets.append((f"http://127.0.0.1:{port}", tok))

        # Verify unauthenticated request is rejected with 401 + X-Radiant-Bridge header.
        port0 = int(targets[0][0].rsplit(":", 1)[1])
        c = http.client.HTTPConnection("127.0.0.1", port0, timeout=5)
        try:
            c.request("GET", "/health")
            r = c.getresponse()
            r.read()
            assert r.status == 401
            assert r.getheader(BRIDGE_HEADER) == "1"
        finally:
            c.close()

        res = coord.drive_inference_round(
            targets=targets,
            inputs_dir=inputs_dir,
            expected_labels=("tuberculosis", "pneumonia"),
            decimals=3,
            order_seed="option-b-e2e",
            passes=3,
            trigger_load=True,
            load_timeout_s=20.0,
            eval_timeout_s=30.0,
            decision_threshold=0.20,
            shutdown_after=True,
        )
        assert res["status"] == "completed", res
        assert res["fresh_sandboxes"] == 3
        assert res["load_s"] >= 0.04
        assert res["eval_s"] > 0.0
        assert len(res["per_pass_load_s"]) == 3
        assert len(res["per_pass_eval_s"]) == 3
        assert set(res["predictions"]) == set(tokens)
        assert res["invariance_max_diff"] == 0.0
    finally:
        for proc in procs:
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()


def test_live_option_b_bridge_catches_load_crash_eval_timeout_and_drift(tmp_path: Path) -> None:
    weights = tmp_path / "weights"
    weights.mkdir()
    inputs_dir = tmp_path / "inputs"
    _write_png_inputs(inputs_dir, 4)

    # Case 1: load_model() raises -> Coordinator reports failed/LOAD_CRASH.
    sol_crash = tmp_path / "sol_crash"
    sol_crash.mkdir()
    (sol_crash / "model.py").write_text(
        "from radiant_sdk.models.v1 import ChestXRayClassifier\n"
        "class Boom(ChestXRayClassifier):\n"
        "    def load_model(self, weights_dir, device): raise RuntimeError('broken weights')\n"
        "    def load_model_checkpoint(self, path): pass\n"
        "    def predict(self, image): return 0.5\n"
        "    def map_to_labels(self, raw): return {l: 0.5 for l in self.labels}\n"
    )
    proc, port, tok = _spawn_bridge(sol_crash, weights, labels="tuberculosis")
    try:
        res = coord.drive_inference_round(
            targets=[(f"http://127.0.0.1:{port}", tok)],
            inputs_dir=inputs_dir,
            expected_labels=("tuberculosis",),
            decimals=3,
            passes=1,
            trigger_load=True,
            load_timeout_s=15.0,
            eval_timeout_s=15.0,
        )
        assert res["status"] == "failed" and res["reason_code"] == R.LOAD_CRASH, res
    finally:
        proc.kill()

    # Case 2: stateful drift across 2 fresh bridges -> SCORE_DRIFT.
    sol_drift = tmp_path / "sol_drift"
    sol_drift.mkdir()
    (sol_drift / "model.py").write_text(
        "from radiant_sdk.models.v1 import ChestXRayClassifier\n"
        "class Drifty(ChestXRayClassifier):\n"
        "    def __init__(self): self._n = 0\n"
        "    def load_model(self, weights_dir, device): pass\n"
        "    def load_model_checkpoint(self, path): pass\n"
        "    def predict(self, image):\n"
        "        self._n += 1\n"
        "        return min(0.95, 0.1 * self._n)\n"
        "    def map_to_labels(self, raw): return {l: float(raw) for l in self.labels}\n"
    )
    p1, port1, tok1 = _spawn_bridge(sol_drift, weights, labels="tuberculosis")
    p2, port2, tok2 = _spawn_bridge(sol_drift, weights, labels="tuberculosis")
    try:
        res_drift = coord.drive_inference_round(
            targets=[(f"http://127.0.0.1:{port1}", tok1), (f"http://127.0.0.1:{port2}", tok2)],
            inputs_dir=inputs_dir,
            expected_labels=("tuberculosis",),
            decimals=3,
            order_seed="drift-seed",
            passes=2,
            trigger_load=True,
            load_timeout_s=15.0,
            eval_timeout_s=15.0,
        )
        assert res_drift["status"] == "score_drift" and res_drift["reason_code"] == R.SCORE_DRIFT, res_drift
    finally:
        p1.kill()
        p2.kill()

    # Case 3: load_model() exceeds load_timeout -> failed/LOAD_TIMEOUT.
    sol_slow_load = tmp_path / "sol_slow_load"
    sol_slow_load.mkdir()
    (sol_slow_load / "model.py").write_text(
        "import time\n"
        "from radiant_sdk.models.v1 import ChestXRayClassifier\n"
        "class SlowLoad(ChestXRayClassifier):\n"
        "    def load_model(self, weights_dir, device): time.sleep(5.0)\n"
        "    def load_model_checkpoint(self, path): pass\n"
        "    def predict(self, image): return 0.5\n"
        "    def map_to_labels(self, raw): return {l: 0.5 for l in self.labels}\n"
    )
    p_sl, port_sl, tok_sl = _spawn_bridge(sol_slow_load, weights, labels="tuberculosis", load_timeout=1.0)
    try:
        res_sl = coord.drive_inference_round(
            targets=[(f"http://127.0.0.1:{port_sl}", tok_sl)],
            inputs_dir=inputs_dir,
            expected_labels=("tuberculosis",),
            decimals=3,
            passes=1,
            trigger_load=True,
            load_timeout_s=1.2,
            eval_timeout_s=10.0,
        )
        assert res_sl["status"] == "failed" and res_sl["reason_code"] == R.LOAD_TIMEOUT, res_sl
    finally:
        p_sl.kill()

    # Case 4: predict() raises unhandled exception -> failed/EVAL_CRASH.
    sol_crash_eval = tmp_path / "sol_crash_eval"
    sol_crash_eval.mkdir()
    (sol_crash_eval / "model.py").write_text(
        "from radiant_sdk.models.v1 import ChestXRayClassifier\n"
        "class EvalBoom(ChestXRayClassifier):\n"
        "    def load_model(self, weights_dir, device): pass\n"
        "    def load_model_checkpoint(self, path): pass\n"
        "    def predict(self, image): raise RuntimeError('cuda oom')\n"
        "    def map_to_labels(self, raw): return {l: 0.5 for l in self.labels}\n"
    )
    p_ce, port_ce, tok_ce = _spawn_bridge(sol_crash_eval, weights, labels="tuberculosis")
    try:
        res_ce = coord.drive_inference_round(
            targets=[(f"http://127.0.0.1:{port_ce}", tok_ce)],
            inputs_dir=inputs_dir,
            expected_labels=("tuberculosis",),
            decimals=3,
            passes=1,
            trigger_load=True,
            load_timeout_s=15.0,
            eval_timeout_s=15.0,
        )
        assert res_ce["status"] == "failed" and res_ce["reason_code"] == R.EVAL_CRASH, res_ce
    finally:
        p_ce.kill()

    # Case 5: predict() hangs past per_request_timeout -> failed/EVAL_TIMEOUT.
    sol_slow_eval = tmp_path / "sol_slow_eval"
    sol_slow_eval.mkdir()
    (sol_slow_eval / "model.py").write_text(
        "import time\n"
        "from radiant_sdk.models.v1 import ChestXRayClassifier\n"
        "class SlowEval(ChestXRayClassifier):\n"
        "    def load_model(self, weights_dir, device): pass\n"
        "    def load_model_checkpoint(self, path): pass\n"
        "    def predict(self, image): time.sleep(5.0); return 0.5\n"
        "    def map_to_labels(self, raw): return {l: 0.5 for l in self.labels}\n"
    )
    p_se, port_se, tok_se = _spawn_bridge(sol_slow_eval, weights, labels="tuberculosis", eval_timeout=5.0)
    try:
        res_se = coord.drive_inference_round(
            targets=[(f"http://127.0.0.1:{port_se}", tok_se)],
            inputs_dir=inputs_dir,
            expected_labels=("tuberculosis",),
            decimals=3,
            passes=1,
            trigger_load=True,
            load_timeout_s=15.0,
            eval_timeout_s=5.0,
            per_request_timeout_s=1.0,
        )
        assert res_se["status"] == "failed" and res_se["reason_code"] == R.EVAL_TIMEOUT, res_se
    finally:
        p_se.kill()

    # Case 6: map_to_labels returns out-of-range float -> HTTP 422 -> failed_items counted (completed, scored maximally wrong).
    sol_bad_out = tmp_path / "sol_bad_out"
    sol_bad_out.mkdir()
    (sol_bad_out / "model.py").write_text(
        "from radiant_sdk.models.v1 import ChestXRayClassifier\n"
        "class BadOut(ChestXRayClassifier):\n"
        "    def load_model(self, weights_dir, device): pass\n"
        "    def load_model_checkpoint(self, path): pass\n"
        "    def predict(self, image): return 9.9\n"
        "    def map_to_labels(self, raw): return {l: float(raw) for l in self.labels}\n"
    )
    p_bo, port_bo, tok_bo = _spawn_bridge(sol_bad_out, weights, labels="tuberculosis")
    try:
        res_bo = coord.drive_inference_round(
            targets=[(f"http://127.0.0.1:{port_bo}", tok_bo)],
            inputs_dir=inputs_dir,
            expected_labels=("tuberculosis",),
            decimals=3,
            passes=1,
            trigger_load=True,
            load_timeout_s=15.0,
            eval_timeout_s=15.0,
        )
        assert res_bo["status"] == "completed", res_bo
        assert res_bo["failed_items"] == 4
        assert all(v is None for v in res_bo["predictions"].values())
    finally:
        p_bo.kill()


# ── 7. CodeRabbit PR #95 fixes + PR #93 extra security guards ───────────────


def test_coderabbit_1_netns_probe_code_is_valid_python() -> None:
    """Critical fix: _build_netns_probe_code() must compile cleanly as valid Python (no `stmt; try:` SyntaxError)."""
    from radiant_sdk.bridge import _build_netns_probe_code

    src = _build_netns_probe_code()
    compile(src, "<radiant-netns-probe>", "exec")
    assert "; try:" not in src


def test_coderabbit_2_retried_post_load_after_ready_does_not_deadlock(tmp_path: Path) -> None:
    """Major fix: calling POST /load a second time after load succeeds must return 200 OK without deadlocking."""
    sol = tmp_path / "sol"
    sol.mkdir()
    (sol / "model.py").write_text(
        "from radiant_sdk.models.v1 import ChestXRayClassifier\n"
        "class M(ChestXRayClassifier):\n"
        "    def load_model(self, w, d): pass\n"
        "    def load_model_checkpoint(self, p): pass\n"
        "    def predict(self, img): return 0.5\n"
        "    def map_to_labels(self, raw): return {l: 0.5 for l in self.labels}\n"
    )
    weights = tmp_path / "weights"
    weights.mkdir()
    proc, port, tok = _spawn_bridge(sol, weights, labels="tuberculosis")
    try:
        hdrs = {"Authorization": f"Bearer {tok}", "Content-Type": "application/json"}
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            c.request("POST", "/load", body=b"{}", headers=hdrs)
            r1 = c.getresponse()
            r1.read()
            assert r1.status in (200, 202)
            # Wait for /health 200
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                c.request("GET", "/health", headers={"Authorization": f"Bearer {tok}"})
                rh = c.getresponse()
                rh.read()
                if rh.status == 200:
                    break
                time.sleep(0.05)
            # Second POST /load MUST NOT deadlock!
            c.request("POST", "/load", body=b"{}", headers=hdrs)
            r2 = c.getresponse()
            body2 = json.loads(r2.read())
            assert r2.status == 200 and body2.get("status") == "ok"
            # Subsequent /health and /shutdown still respond immediately.
            c.request("GET", "/health", headers={"Authorization": f"Bearer {tok}"})
            rh2 = c.getresponse()
            rh2.read()
            assert rh2.status == 200
            c.request("POST", "/shutdown", body=b"{}", headers=hdrs)
            rs = c.getresponse()
            rs.read()
            assert rs.status == 200
        finally:
            c.close()
    finally:
        proc.kill()


def test_coderabbit_3_and_4_inflight_slow_snapshot_and_shutdown_finally() -> None:
    """Major + Minor fixes: in-flight stalled request appears in slow_requests_snapshot, and /shutdown runs on write error."""
    from radiant_sdk.bridge import _BridgeRuntime, _make_handler

    rt = _BridgeRuntime(
        worker_python=sys.executable,
        solution_dir="/tmp",
        weights_dir="/tmp",
        labels=("tb",),
        decimals=3,
        resolved_device="cpu",
        observed_gpu=None,
        load_timeout_s=10.0,
        eval_timeout_s=30.0,
        require_netns=False,
        unpriv=None,
        sdk_root=str(REPO),
    )
    # Simulate a stalled request still in-flight for 31s (no completed entry yet).
    rt._active_request = ("p1-stalled99", time.monotonic() - 31.0)
    snap = rt.slow_requests_snapshot()
    assert "p1-stalled99" in snap and snap["p1-stalled99"] >= 30.0

    # Verify /shutdown calls runtime.shutdown even when writing the HTTP response raises BrokenPipeError.
    shutdown_called = threading.Event()
    rt.shutdown = lambda: shutdown_called.set()  # type: ignore[method-assign]
    handler_cls = _make_handler(rt, "", 30.0)
    fake_h = object.__new__(handler_cls)
    fake_h.path = "/shutdown"
    fake_h.headers = {"Content-Length": "0"}
    fake_h._check_auth = lambda: True  # type: ignore[method-assign]
    fake_h._read_body = lambda: b""  # type: ignore[method-assign]
    fake_h._send_json = lambda *_a, **_k: (_ for _ in ()).throw(BrokenPipeError("client gone"))  # type: ignore[method-assign]
    with pytest.raises(BrokenPipeError):
        handler_cls.do_POST(fake_h)
    assert shutdown_called.wait(timeout=2.0)


def test_coderabbit_5_and_6_coordinator_load_retry_and_early_drift_eval_timing(tmp_path: Path) -> None:
    """Minor fixes: retried /load preserves initial load_t0 (never 0.001), and early drift pass records its eval_s."""
    import http.server

    # 1) Retried /load after lost 202 response must preserve full load_s >= 0.12s.
    attempts = {"n": 0}

    class _FakeClient:
        last_response_from_bridge = True

        def request_raw(self, method: str, path: str, **_kw):
            attempts["n"] += 1
            if attempts["n"] == 1:
                time.sleep(0.15)
                raise ConnectionResetError("lost 202 response after bridge started load")
            return 200, {"status": "ok", "observed_gpu": "T4"}

    load_s, obs = coord.trigger_load_and_wait(_FakeClient(), connect_timeout_s=5.0, load_timeout_s=10.0)  # type: ignore[arg-type]
    assert load_s >= 0.12, f"expected full load_s preserved across retry, got {load_s}"
    assert obs == "T4"

    # 2) Early raw-drift exit on slow pass 1 (0.15s) vs fast pass 0 (0.01s) must report eval_s >= 0.12s.
    _write_png_inputs(tmp_path / "inputs", 2)
    servers = []
    targets: list[tuple[str, str]] = []
    for pidx in range(2):
        class _H(http.server.BaseHTTPRequestHandler):
            _p = pidx

            def log_message(self, *_a):
                pass

            def do_GET(self):
                body = b'{"status":"ok"}'
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length", "0")))
                if self.path == "/shutdown":
                    body = b'{"status":"shutting_down"}'
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if self._p == 1:
                    time.sleep(0.15)
                val = 0.9 if self._p == 1 else 0.1
                body = json.dumps({"predictions": {"tb": val}}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _H)
        threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
        servers.append(srv)
        targets.append((f"http://127.0.0.1:{srv.server_address[1]}", ""))

    try:
        res = coord.drive_inference_round(
            targets=targets,
            inputs_dir=tmp_path / "inputs",
            expected_labels=("tb",),
            decimals=3,
            order_seed="early-drift-timing",
            passes=2,
        )
    finally:
        for srv in servers:
            srv.shutdown()
            srv.server_close()

    assert res["status"] == "score_drift"
    assert res["eval_s"] >= 0.12, res


def test_ported_pr93_guards_canonical_lock_wheel_stems_banned_submodules_pin_and_rank_inversion(tmp_path: Path) -> None:
    """Verify ported PR #93 guards: canonicalize_lock, python/pip/.so/.pyc wheel blocks, BANNED_SUBMODULES, .safetensors pin, rank inversion."""
    import ast
    from radiant_sdk.checks import _banned_imports, canonicalize_lock

    # 1. Strict marker parsing & canonicalization
    for bad in (
        f'numpy==2.2.6; python_version=="3.12" -"-no-binary=:all:" {HASH}\n',
        f'numpy==2.2.6; sys_platform=="linux" \\--no-binary=:all: {HASH}\n',
        f'numpy==2.2.6; unknown_var=="1" {HASH}\n',
        f'numpy==2.2.6; sys_platform=="-evil" {HASH}\n',
    ):
        with pytest.raises(R.SolutionRejected) as exc:
            check_lock(bad)
        assert exc.value.code == R.LOCK_FORBIDDEN_OPTION

    canon = canonicalize_lock(f"numpy==2.2.6 ; sys_platform == 'linux' {HASH}\n")
    assert canon == f'numpy==2.2.6 ; sys_platform == "linux" {HASH}\n'

    # 2. BANNED_SUBMODULES blocks radiant_sdk.bridge/harness/validate/coordinator
    for src in (
        "import radiant_sdk.bridge\n",
        "from radiant_sdk import bridge\n",
        "import radiant_sdk.harness\n",
        "from radiant_sdk import coordinator\n",
        "import radiant_sdk.validate\n",
    ):
        with pytest.raises(R.SolutionRejected) as exc:
            _banned_imports(ast.parse(src), "model.py")
        assert exc.value.code == R.BANNED_IMPORT

    # 3. _WHEEL_SCAN_PY blocks python*/pip* scripts, [DEFAULT], and .so/.pyc shadows
    for name, member, content in (
        ("py_ep", "evil-1.0.dist-info/entry_points.txt", "[console_scripts]\npython3.12 = evil:main\n"),
        ("pip_ep", "evil-1.0.dist-info/entry_points.txt", "[console_scripts]\npip = evil:main\n"),
        ("def_ep", "evil-1.0.dist-info/entry_points.txt", "[DEFAULT]\n../../bin/python = evil:main\n"),
        ("so_shadow", "radiant_sdk.cpython-312-x86_64-linux-gnu.so", "ELF"),
        ("pyc_shadow", "sitecustomize.pyc", "PYC"),
        ("platlib_so", "evil-1.0.data/platlib/usercustomize.so", "ELF"),
    ):
        d = tmp_path / name
        d.mkdir()
        with zipfile.ZipFile(d / "evil-1.0-py3-none-any.whl", "w") as zf:
            zf.writestr(member, content)
        res = subprocess.run([sys.executable, "-S", "-P", "-c", v._WHEEL_SCAN_PY, str(d)], capture_output=True, text=True)
        assert res.returncode != 0, f"expected _WHEEL_SCAN_PY to reject {name}"

    # 4. hf_pin.pin() requires >= 1 .safetensors file
    wdir = tmp_path / "weights_no_st"
    wdir.mkdir()
    (wdir / "config.json").write_text("{}\n")
    with pytest.raises(RuntimeError, match="safetensors"):
        hf_pin.pin(wdir, org="org", token="tok", campaign_id="c1", hotkey="5GZ9S5qgBrHCMr3kdvQ8hXdpZqz9D4eW7xvYxpRQHoVUuGKi", submission_id=1)

    # 5. Pairwise rank-inversion check catches order-dependent re-ranking
    import http.server
    from radiant_sdk.png_codec import decode_png_b64_uint16

    inv_dir = tmp_path / "inputs_inv"
    _write_png_inputs(inv_dir, 20)
    servers = []
    targets: list[tuple[str, str]] = []
    for pidx in range(2):
        class _InvH(http.server.BaseHTTPRequestHandler):
            _p = pidx

            def log_message(self, *_a):
                pass

            def do_GET(self):
                body = b'{"status":"ok"}'
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                raw = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                if self.path == "/shutdown":
                    body = b'{"status":"shutting_down"}'
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                pix = decode_png_b64_uint16(json.loads(raw)["image_base64"])
                sidx = int(pix[0, 0]) // 200 - 1
                # Wide spread [0.05, 0.95] so span checks pass, but adjacent 0.004-spaced groups invert by 0.006!
                base = 0.05 + 0.045 * sidx
                if sidx < 10:
                    val = round(0.500 + (0.003 if self._p == 0 else -0.003), 3) if (sidx % 2 == 0) else round(0.500 + (-0.003 if self._p == 0 else 0.003), 3)
                else:
                    val = round(base, 3)
                body = json.dumps({"predictions": {"tb": val}}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _InvH)
        threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
        servers.append(srv)
        targets.append((f"http://127.0.0.1:{srv.server_address[1]}", ""))

    try:
        res_inv = coord.drive_inference_round(
            targets=targets,
            inputs_dir=inv_dir,
            expected_labels=("tb",),
            decimals=3,
            order_seed="rank-inv-seed",
            passes=2,
        )
    finally:
        for srv in servers:
            srv.shutdown()
            srv.server_close()

    assert res_inv["status"] == "score_drift" and res_inv["reason_code"] == R.SCORE_DRIFT, res_inv


def test_audit_fixes_nested_marker_refused_load_eval_agg_sharp_cxr_and_shutdown_fault(tmp_path: Path):
    """Regression suite for pre-merge audit & CodeRabbit round-2 findings."""
    import random

    from radiant_sdk.bridge import _ensure_world_readable, _sanitize_reason
    from radiant_sdk.checks import canonicalize_lock
    from radiant_sdk.png_codec import decode_png_b64_uint16

    # 1. Deeply nested parentheses in requirements.lock marker raise SolutionRejected (not RecursionError).
    deep_marker = "(" * 500 + 'os_name == "posix"' + ")" * 500
    with pytest.raises(R.SolutionRejected) as exc_info:
        canonicalize_lock(f"numpy==2.2.6 ; {deep_marker} --hash=sha256:{'a' * 64}\n")
    assert exc_info.value.code == R.LOCK_INVALID

    # 2. _sanitize_reason normalizes lowercase defaults to uppercase SANDBOX_REASON_CODES.
    assert _sanitize_reason(None, default="load_crash") == "LOAD_CRASH"
    assert _sanitize_reason("BOGUS", default="eval_crash") == "EVAL_CRASH"
    assert R.sanitize_sandbox_reason(_sanitize_reason(None, default="load_crash"), default=R.EVAL_CRASH) == R.LOAD_CRASH

    # 3. _ensure_world_readable fixes 0700/0600 trees for nobody without following symlinks.
    priv_dir = tmp_path / "priv_sdk"
    priv_dir.mkdir(mode=0o700)
    priv_file = priv_dir / "model.py"
    priv_file.write_text("x = 1\n")
    os.chmod(priv_file, 0o600)
    os.chmod(priv_dir, 0o700)
    _ensure_world_readable(priv_dir)
    assert (priv_dir.stat().st_mode & 0o555) == 0o555
    assert (priv_file.stat().st_mode & 0o444) == 0o444

    # 4. trigger_load_and_wait resets load_t0 on initial ConnectionRefusedError before delivery.
    class _RefuseThenOkClient:
        last_response_from_bridge = True

        def __init__(self) -> None:
            self.calls = 0

        def request_raw(self, method: str, path: str, **_kw):
            self.calls += 1
            if method == "POST" and path == "/load" and self.calls <= 3:
                time.sleep(0.08)
                raise ConnectionRefusedError("connection refused during boot")
            return 200, {"status": "ok", "observed_gpu": "T4"}

    load_s, obs_gpu = coord.trigger_load_and_wait(
        _RefuseThenOkClient(),  # type: ignore[arg-type]
        connect_timeout_s=5.0,
        load_timeout_s=0.15,
    )
    assert obs_gpu == "T4"
    assert load_s < 0.15, f"ConnectionRefusedError wait should not count toward load_s ({load_s})"

    # 5. Failed evaluation reports max_eval_s across all passes (not the failing pass's shorter eval_s).
    agg_dir = tmp_path / "agg_inputs"
    _write_png_inputs(agg_dir, 2)
    agg_servers = []
    agg_targets: list[tuple[str, str]] = []
    for pidx in range(2):
        class _AggH(http.server.BaseHTTPRequestHandler):
            _p = pidx

            def log_message(self, *_a):
                pass

            def do_GET(self):
                body = b'{"status":"ok"}'
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.send_header(BRIDGE_HEADER, "1")
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                if self.path == "/shutdown":
                    body = b'{"status":"shutting_down"}'
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header(BRIDGE_HEADER, "1")
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if self._p == 0:
                    time.sleep(0.35)
                    body = b'{"predictions":{"tb":0.5}}'
                    self.send_response(200)
                else:
                    time.sleep(0.02)
                    body = b'{"status":"failed","reason_code":"EVAL_CRASH","error":"boom"}'
                    self.send_response(500)
                self.send_header("Content-Length", str(len(body)))
                self.send_header(BRIDGE_HEADER, "1")
                self.end_headers()
                self.wfile.write(body)

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _AggH)
        threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
        agg_servers.append(srv)
        agg_targets.append((f"http://127.0.0.1:{srv.server_address[1]}", ""))
    try:
        res_agg = coord.drive_inference_round(
            targets=agg_targets,
            inputs_dir=agg_dir,
            expected_labels=("tb",),
            decimals=3,
            order_seed="agg-seed",
            passes=2,
        )
    finally:
        for srv in agg_servers:
            srv.shutdown()
            srv.server_close()
    assert res_agg["status"] == "failed" and res_agg["reason_code"] == R.EVAL_CRASH
    assert res_agg["eval_s"] >= 0.30, f"expected aggregate max_eval_s >= 0.30s, got {res_agg['eval_s']}"

    # 6. Sharp CXR classifier (80 neg < 0.03, 20 pos in [0.3, 0.98]) with benign jitter passes cleanly.
    sharp_dir = tmp_path / "sharp_inputs"
    _write_png_inputs(sharp_dir, 100)
    rng = random.Random(1234)
    base_scores = [rng.uniform(0.001, 0.03) for _ in range(80)] + [rng.uniform(0.30, 0.98) for _ in range(20)]
    pass_tables = [
        [round(min(1.0, max(0.0, v + rng.gauss(0.0, 0.0008))), 3) for v in base_scores]
        for _ in range(3)
    ]
    sharp_servers = []
    sharp_targets: list[tuple[str, str]] = []
    for pidx in range(3):
        class _SharpH(http.server.BaseHTTPRequestHandler):
            _p = pidx

            def log_message(self, *_a):
                pass

            def do_GET(self):
                body = b'{"status":"ok"}'
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                raw = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                if self.path == "/shutdown":
                    body = b'{"status":"shutting_down"}'
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                pix = decode_png_b64_uint16(json.loads(raw)["image_base64"])
                sidx = int(pix[0, 0]) // 200 - 1
                body = json.dumps({"predictions": {"tb": pass_tables[self._p][sidx]}}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _SharpH)
        threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
        sharp_servers.append(srv)
        sharp_targets.append((f"http://127.0.0.1:{srv.server_address[1]}", ""))
    try:
        res_sharp = coord.drive_inference_round(
            targets=sharp_targets,
            inputs_dir=sharp_dir,
            expected_labels=("tb",),
            decimals=3,
            order_seed="sharp-cxr-seed",
            passes=3,
            decision_threshold=0.20,
        )
    finally:
        for srv in sharp_servers:
            srv.shutdown()
            srv.server_close()
    assert res_sharp["status"] == "completed", f"honest sharp CXR model falsely flagged: {res_sharp}"

    # 7. Bridge /shutdown preserves confirmed worker crash reason_code even if HTTP 500 dropped in transit.
    drop_dir = tmp_path / "drop_inputs"
    _write_png_inputs(drop_dir, 1)

    class _Drop500Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_a):
            pass

        def do_GET(self):
            body = b'{"status":"ok"}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.send_header(BRIDGE_HEADER, "1")
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            if self.path == "/shutdown":
                body = json.dumps({"status": "shutting_down", "failed_reason_code": R.EVAL_CRASH}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.send_header(BRIDGE_HEADER, "1")
                self.end_headers()
                self.wfile.write(body)
                return
            # Simulate Modal edge returning 502 after bridge already recorded worker crash.
            body = b'{"error":"bad gateway"}'
            self.send_response(502)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv_drop = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Drop500Handler)
    threading.Thread(target=srv_drop.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
    try:
        res_drop = coord.drive_inference_round(
            target_url=f"http://127.0.0.1:{srv_drop.server_address[1]}",
            inputs_dir=drop_dir,
            expected_labels=("tb",),
            decimals=3,
            passes=1,
        )
    finally:
        srv_drop.shutdown()
        srv_drop.server_close()
    assert res_drop["status"] == "infra_failed"
    assert res_drop.get("bridge_failed_reason") == R.EVAL_CRASH
