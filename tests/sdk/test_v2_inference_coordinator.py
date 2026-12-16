"""End-to-end tests for v2 single-image HTTP /inference API + CPU Coordinator Sandbox architecture."""

from __future__ import annotations

import base64
import http.client
import io
import json
import os
import secrets
import socket
import struct
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, PngImagePlugin

from campaign.manifest import build_manifest, load_manifest_file
from campaign.models import ManifestError
from data.adapter import decode_strip_uint16_png
from data.round_volume import assert_volume_is_label_free
from radiant_sdk import reasons as R
from radiant_sdk.coordinator import drive_inference_round
from radiant_sdk.harness import LOADED_MARKER, RESULT_PREFIX, STARTED_MARKER
from radiant_sdk.models.v2 import (
    DEFAULT_INFERENCE_PORT,
    INFERENCE_BASE_CLASS,
    ChestXRayClassifierInference,
    create_inference_http_server,
)
from radiant_sdk.png_codec import decode_png_b64_uint16, decode_png_uint16, encode_uint16_png, encode_uint16_png_b64
from round.runner import _descriptor_for_submission
from sandbox.modal_runner import run_round_entry

REPO = Path(__file__).resolve().parents[2]
FIXTURE_001 = REPO / "campaign" / "fixtures" / "testnet-cxr-001.json"
FIXTURE_002 = REPO / "campaign" / "fixtures" / "testnet-cxr-002.json"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _png_chunk_types(raw: bytes) -> list[bytes]:
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"
    out: list[bytes] = []
    pos = 8
    while pos < len(raw):
        length = struct.unpack(">I", raw[pos : pos + 4])[0]
        ctype = raw[pos + 4 : pos + 8]
        out.append(ctype)
        pos += 12 + length
    return out


# ── 1. PNG codec & metadata stripping ───────────────────────────────────────


def test_png_codec_roundtrip_and_strict_metadata_stripping():
    rng = np.random.default_rng(7)
    arr = rng.integers(0, 65536, size=(73, 119), dtype=np.uint16)
    encoded = encode_uint16_png(arr)
    assert _png_chunk_types(encoded) == [b"IHDR", b"IDAT", b"IEND"]
    decoded = decode_png_uint16(encoded)
    assert decoded.dtype == np.uint16 and decoded.shape == arr.shape
    assert np.array_equal(decoded, arr)

    # Data URI base64 roundtrip
    b64 = encode_uint16_png_b64(arr)
    assert np.array_equal(decode_png_b64_uint16(f"data:image/png;base64,{b64}"), arr)

    # Pillow PNG with embedded PHI/report metadata chunks is completely stripped by decode_strip_uint16_png
    pil_img = Image.fromarray(arr.astype(np.uint16))
    info = PngImagePlugin.PngInfo()
    info.add_text("PatientName", "SECRET_PHI")
    info.add_text("Findings", "tuberculosis definite")
    info.add_itxt("Report", "cavitary upper lobe lesion")
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG", pnginfo=info)
    dirty_png = buf.getvalue()
    assert b"SECRET_PHI" in dirty_png

    pixels, clean_png = decode_strip_uint16_png(dirty_png)
    assert np.array_equal(pixels, arr)
    assert _png_chunk_types(clean_png) == [b"IHDR", b"IDAT", b"IEND"]
    assert b"SECRET_PHI" not in clean_png
    assert b"tuberculosis" not in clean_png
    assert b"cavitary" not in clean_png


def test_png_codec_rejects_corrupt_crc_and_bad_payloads():
    arr = np.arange(16, dtype=np.uint16).reshape(4, 4)
    raw = bytearray(encode_uint16_png(arr))
    raw[-1] ^= 0xFF  # corrupt IEND CRC
    with pytest.raises(ValueError, match="CRC"):
        decode_png_uint16(bytes(raw))
    with pytest.raises(ValueError, match="base64"):
        decode_png_b64_uint16("not valid base64!!!")


def test_assert_volume_is_label_free_png_and_npy():
    tok1 = "a" * 32
    tok2 = "b" * 32
    assert_volume_is_label_free([f"{tok1}.png", f"{tok2}.png"], {tok1, tok2}, ext=".png")
    with pytest.raises(RuntimeError, match="non-pixel"):
        assert_volume_is_label_free([f"{tok1}.npy", f"{tok2}.npy"], {tok1, tok2}, ext=".png")
    with pytest.raises(RuntimeError, match="non-pixel"):
        assert_volume_is_label_free([f"{tok1}.png", "labels.json"], {tok1}, ext=".png")
    assert_volume_is_label_free([f"{tok1}.npy"], {tok1}, ext=".npy")


# ── 2. Manifest & descriptor rules for v2 vs v1 ─────────────────────────────


def test_v2_manifest_rejects_max_batch_size_and_descriptor_omits_batch_size():
    raw_002 = json.loads(FIXTURE_002.read_text())
    raw_002["submission_fee"]["recipient"] = "5GYfPfFRQPaLytjCyT78X769ZU9xm5tL43dN11sknTiZx34a"
    built = build_manifest(raw_002)
    assert built.pinned["solution"]["base_class"] == INFERENCE_BASE_CLASS
    assert "max_batch_size" not in built.pinned["harness"]

    bad = {**raw_002, "harness": {**raw_002["harness"], "max_batch_size": 5}}
    with pytest.raises(ManifestError, match="max_batch_size"):
        build_manifest(bad)

    m1 = load_manifest_file(FIXTURE_001).pinned
    m2 = load_manifest_file(FIXTURE_002).pinned
    _, _, _, bs1 = _descriptor_for_submission({"gpu": "T4", "cpus": 4, "memory_mib": 4096, "qualification": {"batch_size": 5}}, m1)
    _, _, _, bs2 = _descriptor_for_submission({"gpu": "T4", "cpus": 4, "memory_mib": 4096, "qualification": {}}, m2)
    assert bs1 == 5
    assert bs2 is None


# ── 3. HTTP /inference server (auth, chunked encoding, 422, /health) ────────


def test_v2_http_server_auth_and_chunked_encoding():
    class DummyModel(ChestXRayClassifierInference):
        labels = ("tuberculosis", "pneumonia")

        def load_model(self, weights_dir: Path, device: str) -> None:
            pass

        def load_model_checkpoint(self, path: Path) -> None:
            pass

        def predict(self, image: np.ndarray):
            return float(image.mean()) / 65535.0

        def map_to_labels(self, raw):
            return {"tuberculosis": raw, "pneumonia": 1.0 - raw}

    model = DummyModel()
    tok = secrets.token_hex(16)
    srv = model.create_http_server(host="127.0.0.1", port=0, decimals=3, auth_token=tok)
    port = int(srv.server_address[1])
    th = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    th.start()
    try:
        # /health requires no auth
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
            assert r.status == 200
            assert json.loads(r.read())["ready"] is True

        # Unauthorized /inference -> 401
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("POST", "/inference", body=b"{}", headers={"Content-Type": "application/json"})
        assert conn.getresponse().status == 401
        conn.close()

        # Chunked Transfer-Encoding request -> 200
        img = np.full((32, 32), 32768, dtype=np.uint16)
        payload = json.dumps({"image_base64": encode_uint16_png_b64(img)}).encode("utf-8")
        part1, part2 = payload[:40], payload[40:]
        chunked = (
            f"{len(part1):x}\r\n".encode("ascii") + part1 + b"\r\n"
            + f"{len(part2):x}\r\n".encode("ascii") + part2 + b"\r\n"
            + b"0\r\n\r\n"
        )
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.putrequest("POST", "/inference")
        conn.putheader("Authorization", f"Bearer {tok}")
        conn.putheader("Content-Type", "application/json")
        conn.putheader("Transfer-Encoding", "chunked")
        conn.endheaders()
        conn.send(chunked)
        resp = conn.getresponse()
        body = json.loads(resp.read())
        conn.close()
        assert resp.status == 200
        assert body["predictions"] == {"pneumonia": 0.5, "tuberculosis": 0.5}
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=2)


# ── 4. Live subprocess qualify + serve + coordinator (honest & adversarial) ─


V2_MODEL_TEMPLATE = '''
import numpy as np
from radiant_sdk.models.v2 import ChestXRayClassifierInference

class TestV2Model(ChestXRayClassifierInference):
    def __init__(self):
        self._count = 0
        self._running_sum = 0.0

    def load_model(self, weights_dir, device):
        {load}

    def load_model_checkpoint(self, path):
        pass

    def predict(self, image):
        {predict}

    def map_to_labels(self, raw):
        {mapping}
'''


def _parse_proto_result(stdout: str, token: str = "") -> dict:
    prefix = f"{token} " if token else ""
    marker = prefix + RESULT_PREFIX
    lines = [ln for ln in stdout.splitlines() if ln.startswith(marker)]
    assert lines, f"no RESULT_PREFIX in stdout:\n{stdout}"
    return json.loads(lines[-1][len(marker) :])


def _make_png_inputs(inputs_dir: Path, count: int = 12) -> dict[str, np.ndarray]:
    inputs_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(123)
    out: dict[str, np.ndarray] = {}
    for i in range(count):
        tok = f"{i + 1:032x}"
        arr = rng.integers(100, 4000, size=(64, 64), dtype=np.uint16)
        (inputs_dir / f"{tok}.png").write_bytes(encode_uint16_png(arr))
        out[tok] = arr
    return out


def test_v2_qualify_and_live_serve_coordinator_end_to_end(tmp_path):
    sol = tmp_path / "solution"
    sol.mkdir()
    (sol / "model.py").write_text(
        V2_MODEL_TEMPLATE.format(
            load="pass",
            predict="return float(image.mean()) / 4095.0",
            mapping="return {l: min(1.0, max(0.0, raw)) for l in self.labels}",
        )
    )

    # 1. Gate g8 qualify passes over HTTP /inference with zero invariance drift
    q_proc = subprocess.run(
        [
            sys.executable, "-m", "radiant_sdk.harness", "qualify",
            "--solution", str(sol), "--weights", str(tmp_path),
            "--base-class", INFERENCE_BASE_CLASS,
            "--labels", "tuberculosis,pneumonia",
            "--load-timeout", "30", "--device", "cpu",
        ],
        cwd=REPO, capture_output=True, text=True, timeout=60,
    )
    assert q_proc.returncode == 0, q_proc.stderr
    q_res = _parse_proto_result(q_proc.stdout)
    assert q_res["status"] == "passed"
    assert q_res["contract"] == "v2"
    assert q_res["invariance_max_diff"] == 0.0
    assert q_res["images"] == 8

    # 2. Live serve + coordinator subprocesses over localhost HTTP with Bearer auth
    inputs_dir = tmp_path / "inputs"
    images = _make_png_inputs(inputs_dir, count=14)
    port = _free_port()
    auth_token = secrets.token_hex(24)
    miner_proto = secrets.token_hex(12)
    coord_proto = secrets.token_hex(12)

    miner_env = {**os.environ, "RADIANT_PROTO_TOKEN": miner_proto, "RADIANT_INFERENCE_TOKEN": auth_token}
    miner_proc = subprocess.Popen(
        [
            sys.executable, "-m", "radiant_sdk.harness", "serve",
            "--solution", str(sol), "--weights", str(tmp_path),
            "--base-class", INFERENCE_BASE_CLASS,
            "--host", "127.0.0.1", "--port", str(port),
            "--labels", "tuberculosis,pneumonia",
            "--decimals", "3", "--load-timeout", "30", "--eval-timeout", "60", "--device", "cpu",
        ],
        cwd=REPO, env=miner_env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    try:
        coord_env = {**os.environ, "RADIANT_PROTO_TOKEN": coord_proto, "RADIANT_INFERENCE_TOKEN": auth_token}
        coord_proc = subprocess.run(
            [
                sys.executable, "-m", "radiant_sdk.coordinator",
                "--target-url", f"http://127.0.0.1:{port}",
                "--inputs", str(inputs_dir),
                "--labels", "tuberculosis,pneumonia",
                "--decimals", "3",
                "--order-seed", "deadbeef1234",
                "--eval-timeout", "60",
                "--health-timeout", "20",
            ],
            cwd=REPO, env=coord_env, capture_output=True, text=True, timeout=60,
        )
        m_out, m_err = miner_proc.communicate(timeout=15)
    finally:
        if miner_proc.poll() is None:
            miner_proc.kill()

    assert coord_proc.returncode == 0, coord_proc.stderr
    assert miner_proc.returncode == 0, m_err
    c_res = _parse_proto_result(coord_proc.stdout, coord_proto)
    m_res = _parse_proto_result(m_out, miner_proto)
    assert c_res["status"] == "completed"
    assert c_res["items"] == 14
    assert c_res["probes"] == 3
    assert c_res["invariance_max_diff"] == 0.0
    assert c_res["failed_items"] == 0
    assert m_res["status"] == "completed" and m_res["requests"] == 17  # 14 real + 3 hidden probes
    for tok, arr in images.items():
        expected = round(min(1.0, float(arr.mean()) / 4095.0), 3)
        assert c_res["predictions"][tok] == {"pneumonia": expected, "tuberculosis": expected}


def test_adversarial_stateful_drift_caught_in_qualify_and_live_coordinator(tmp_path):
    # Exploit 1: Online stateful drift miner caught immediately in g8 qualify
    sol_drift = tmp_path / "sol_drift"
    sol_drift.mkdir()
    (sol_drift / "model.py").write_text(
        V2_MODEL_TEMPLATE.format(
            load="pass",
            predict=(
                "self._count += 1\n"
                "        self._running_sum += float(image.mean()) / 4095.0\n"
                "        return min(1.0, self._running_sum / self._count)"
            ),
            mapping="return {l: raw for l in self.labels}",
        )
    )
    q_proc = subprocess.run(
        [
            sys.executable, "-m", "radiant_sdk.harness", "qualify",
            "--solution", str(sol_drift), "--weights", str(tmp_path),
            "--base-class", INFERENCE_BASE_CLASS,
            "--labels", "tuberculosis,pneumonia",
            "--load-timeout", "30", "--device", "cpu",
        ],
        cwd=REPO, capture_output=True, text=True, timeout=60,
    )
    assert q_proc.returncode != 0
    q_res = _parse_proto_result(q_proc.stdout)
    assert q_res["status"] == "failed" and q_res["reason_code"] == R.BAD_OUTPUT

    # Exploit 2: Mode-oracle miner (behaves statelessly for the first 17 calls to pass g8 qualify,
    # then activates online stateful drift during a live round -> CAUGHT by coordinator hidden probes!)
    sol_oracle = tmp_path / "sol_oracle"
    sol_oracle.mkdir()
    (sol_oracle / "model.py").write_text(
        V2_MODEL_TEMPLATE.format(
            load="pass",
            predict=(
                "self._count += 1\n"
                "        base = min(1.0, float(image.mean()) / 4095.0)\n"
                "        if self._count > 17:\n"
                "            return min(1.0, max(0.0, base + 0.25))\n"
                "        return base"
            ),
            mapping="return {l: raw for l in self.labels}",
        )
    )
    # Passes g8 qualify (8 warmup + 9 invariance = 17 calls!)
    q2 = subprocess.run(
        [
            sys.executable, "-m", "radiant_sdk.harness", "qualify",
            "--solution", str(sol_oracle), "--weights", str(tmp_path),
            "--base-class", INFERENCE_BASE_CLASS,
            "--labels", "tuberculosis,pneumonia",
            "--load-timeout", "30", "--device", "cpu",
        ],
        cwd=REPO, capture_output=True, text=True, timeout=60,
    )
    assert q2.returncode == 0

    # Caught in live round by Coordinator hidden duplicate probes!
    inputs_dir = tmp_path / "inputs_oracle"
    _make_png_inputs(inputs_dir, count=30)
    port = _free_port()
    auth_token = secrets.token_hex(24)
    miner_proc = subprocess.Popen(
        [
            sys.executable, "-m", "radiant_sdk.harness", "serve",
            "--solution", str(sol_oracle), "--weights", str(tmp_path),
            "--base-class", INFERENCE_BASE_CLASS,
            "--host", "127.0.0.1", "--port", str(port),
            "--labels", "tuberculosis,pneumonia",
            "--decimals", "3", "--load-timeout", "30", "--eval-timeout", "60", "--device", "cpu",
        ],
        cwd=REPO, env={**os.environ, "RADIANT_INFERENCE_TOKEN": auth_token},
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    try:
        res = drive_inference_round(
            target_url=f"http://127.0.0.1:{port}",
            inputs_dir=inputs_dir,
            expected_labels=("tuberculosis", "pneumonia"),
            decimals=3,
            order_seed="cafe1234",
            auth_token=auth_token,
            eval_timeout_s=60.0,
            health_timeout_s=20.0,
            invariance_probes=3,
        )
        miner_proc.communicate(timeout=15)
    finally:
        if miner_proc.poll() is None:
            miner_proc.kill()
    assert res["status"] == "failed"
    assert res["reason_code"] == R.BAD_OUTPUT
    assert "in-round invariance check failed" in res["detail"]


def test_per_item_bad_output_and_worker_crash_in_serve_coordinator(tmp_path):
    # Item #3 returns NaN -> HTTP 422 -> failed_items == 1, round continues cleanly.
    sol_nan = tmp_path / "sol_nan"
    sol_nan.mkdir()
    (sol_nan / "model.py").write_text(
        V2_MODEL_TEMPLATE.format(
            load="pass",
            predict="return float('nan') if int(image[0, 0]) % 7 == 0 else 0.5",
            mapping="return {l: raw for l in self.labels}",
        )
    )
    inputs_dir = tmp_path / "inputs_nan"
    inputs_dir.mkdir()
    for i in range(6):
        tok = f"{i + 1:032x}"
        arr = np.full((32, 32), 7 if i == 2 else 10, dtype=np.uint16)
        (inputs_dir / f"{tok}.png").write_bytes(encode_uint16_png(arr))

    port = _free_port()
    tok = secrets.token_hex(16)
    miner_proc = subprocess.Popen(
        [
            sys.executable, "-m", "radiant_sdk.harness", "serve",
            "--solution", str(sol_nan), "--weights", str(tmp_path),
            "--base-class", INFERENCE_BASE_CLASS,
            "--host", "127.0.0.1", "--port", str(port),
            "--labels", "tuberculosis,pneumonia",
            "--decimals", "3", "--load-timeout", "30", "--eval-timeout", "60", "--device", "cpu",
        ],
        cwd=REPO, env={**os.environ, "RADIANT_INFERENCE_TOKEN": tok},
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    try:
        res = drive_inference_round(
            target_url=f"http://127.0.0.1:{port}",
            inputs_dir=inputs_dir,
            expected_labels=("tuberculosis", "pneumonia"),
            decimals=3,
            order_seed="00ff",
            auth_token=tok,
            eval_timeout_s=60.0,
            health_timeout_s=20.0,
        )
        miner_proc.communicate(timeout=15)
    finally:
        if miner_proc.poll() is None:
            miner_proc.kill()
    assert res["status"] == "completed"
    assert res["failed_items"] == 1
    assert res["predictions"][f"{3:032x}"] is None
    assert res["predictions"][f"{1:032x}"] == {"pneumonia": 0.5, "tuberculosis": 0.5}


# ── 5. Modal runner v2 Coordinator + Miner sandbox security invariants ──────


def test_modal_runner_v2_isolates_inputs_to_coordinator_only(monkeypatch):
    manifest = load_manifest_file(FIXTURE_002).pinned
    created_calls: list[tuple[tuple, dict, object]] = []
    terminated: list[str] = []

    class _FakeTunnel:
        def __init__(self, url: str) -> None:
            self.url = url

    class _FakeSandbox:
        def __init__(self, name: str, stdout_lines: list[str], *, returncode: int = 0, tunnel_url: str = "") -> None:
            self.name = name
            self._stdout_lines = stdout_lines
            self.returncode = returncode
            self._tunnel_url = tunnel_url

        @property
        def stdout(self):
            for ln in self._stdout_lines:
                yield ln

        def tunnels(self, timeout: float = 30.0):
            return {DEFAULT_INFERENCE_PORT: _FakeTunnel(self._tunnel_url)}

        def wait(self, raise_on_termination: bool = False):
            return None

        def terminate(self):
            terminated.append(self.name)

    def _fake_create(*cmd, **kwargs):
        env = kwargs.get("env") or {}
        proto = env.get("RADIANT_PROTO_TOKEN", "")
        pfx = f"{proto} " if proto else ""
        if "serve" in cmd:
            sb = _FakeSandbox(
                "miner",
                [
                    pfx + STARTED_MARKER + "\n",
                    pfx + LOADED_MARKER + "\n",
                    pfx + RESULT_PREFIX + json.dumps({"status": "completed", "mode": "serve", "observed_gpu": "Tesla T4"}) + "\n",
                ],
                tunnel_url="https://miner-abc123.modal.host",
            )
        else:
            preds = {f"{1:032x}": {"fibrosis": 0.1, "pneumonia": 0.2, "silicosis": 0.3, "tuberculosis": 0.4}}
            sb = _FakeSandbox(
                "coordinator",
                [
                    pfx + STARTED_MARKER + "\n",
                    pfx + RESULT_PREFIX + json.dumps({
                        "status": "completed", "mode": "coordinator", "failed_items": 0, "predictions": preds,
                    }) + "\n",
                ],
            )
        created_calls.append((cmd, kwargs, sb))
        return sb

    class _FakeImage:
        def pip_install(self, *a, **k):
            return self

        def add_local_python_source(self, *a, **k):
            return self

    class _FakeVol:
        def read_only(self):
            return "RO_VOL"

    fake_modal = SimpleNamespace(
        App=SimpleNamespace(lookup=lambda *a, **k: "APP"),
        Image=SimpleNamespace(from_id=lambda iid: f"IMG:{iid}", debian_slim=lambda **k: _FakeImage()),
        Volume=SimpleNamespace(from_name=lambda *a, **k: _FakeVol()),
        Sandbox=SimpleNamespace(create=_fake_create),
    )
    monkeypatch.setitem(sys.modules, "modal", fake_modal)

    outcome = run_round_entry(
        image_id="im-123",
        volume_name="vol-test",
        gpu="T4",
        cpus=4,
        batch_size=None,
        manifest=manifest,
        total_megapixels=100.0,
        order_seed="abcd1234",
        memory_mib=4096,
        expected_item_count=1,
        submission_id=42,
    )

    assert outcome.status == "scored"
    assert outcome.gpu_observed == "T4"
    assert outcome.predictions[f"{1:032x}"]["tuberculosis"] == 0.4
    assert len(created_calls) == 2

    miner_cmd, miner_kwargs, _ = created_calls[0]
    coord_cmd, coord_kwargs, _ = created_calls[1]

    # Security invariant 1: Miner Sandbox has NO /inputs volume, block_network=True, encrypted_ports=[8000]
    assert "volumes" not in miner_kwargs or not miner_kwargs["volumes"]
    assert miner_kwargs["block_network"] is True
    assert miner_kwargs["encrypted_ports"] == [DEFAULT_INFERENCE_PORT]
    assert miner_kwargs["secrets"] == []
    assert miner_kwargs["include_oidc_identity_token"] is False
    assert "serve" in miner_cmd and "--check-isolation" in miner_cmd

    # Security invariant 2: Coordinator Sandbox is CPU-only, ONLY sandbox with /inputs, strict domain allowlist
    assert coord_kwargs["gpu"] is None
    assert coord_kwargs["volumes"] == {"/inputs": "RO_VOL"}
    assert coord_kwargs["outbound_domain_allowlist"] == ["miner-abc123.modal.host"]
    assert coord_kwargs["secrets"] == []
    assert coord_kwargs["include_oidc_identity_token"] is False
    assert "--target-url" in coord_cmd and "https://miner-abc123.modal.host" in coord_cmd

    # Security invariant 3: Shared 256-bit Bearer token matches between Miner and Coordinator, distinct from proto tokens
    m_tok = miner_kwargs["env"]["RADIANT_INFERENCE_TOKEN"]
    c_tok = coord_kwargs["env"]["RADIANT_INFERENCE_TOKEN"]
    assert len(m_tok) == 64 and m_tok == c_tok
    assert miner_kwargs["env"]["RADIANT_PROTO_TOKEN"] != coord_kwargs["env"]["RADIANT_PROTO_TOKEN"]

    # Both sandboxes terminated
    assert set(terminated) == {"miner", "coordinator"}


def test_modal_runner_v2_load_failure_skips_coordinator_and_invariance_failure_fails_entry(monkeypatch):
    manifest = load_manifest_file(FIXTURE_002).pinned

    # Case A: Miner fails during load_model() -> Coordinator is NEVER started
    created_a: list[str] = []
    terminated_a: list[str] = []

    class _FailLoadSandbox:
        def __init__(self, lines: list[str], name: str) -> None:
            self._lines = lines
            self.name = name
            self.returncode = 1

        @property
        def stdout(self):
            yield from self._lines

        def wait(self, raise_on_termination: bool = False):
            return None

        def terminate(self):
            terminated_a.append(self.name)

    def _create_load_fail(*cmd, **kwargs):
        proto = (kwargs.get("env") or {}).get("RADIANT_PROTO_TOKEN", "")
        pfx = f"{proto} " if proto else ""
        role = "miner" if "serve" in cmd else "coordinator"
        created_a.append(role)
        return _FailLoadSandbox(
            [
                pfx + STARTED_MARKER + "\n",
                pfx + RESULT_PREFIX + json.dumps({"status": "failed", "reason_code": R.LOAD_CRASH, "detail": "boom"}) + "\n",
            ],
            role,
        )

    class _Img:
        def pip_install(self, *a, **k):
            return self

        def add_local_python_source(self, *a, **k):
            return self

    fake_modal_a = SimpleNamespace(
        App=SimpleNamespace(lookup=lambda *a, **k: "APP"),
        Image=SimpleNamespace(from_id=lambda iid: f"IMG:{iid}", debian_slim=lambda **k: _Img()),
        Volume=SimpleNamespace(from_name=lambda *a, **k: SimpleNamespace(read_only=lambda: "RO")),
        Sandbox=SimpleNamespace(create=_create_load_fail),
    )
    monkeypatch.setitem(sys.modules, "modal", fake_modal_a)
    out_a = run_round_entry(
        image_id="im-1", volume_name="vol-1", gpu="T4", cpus=4, batch_size=None,
        manifest=manifest, total_megapixels=50.0, order_seed="11", memory_mib=4096,
    )
    assert out_a.status == "failed" and out_a.reason_code == R.LOAD_CRASH
    assert created_a == ["miner"]
    assert terminated_a == ["miner"]

    # Case B: Coordinator catches hidden duplicate probe drift -> BAD_OUTPUT, both sandboxes terminated
    terminated_b: list[str] = []

    class _Tunnel:
        url = "https://miner-xyz.modal.host"

    class _SbB:
        def __init__(self, name: str, lines: list[str], rc: int = 0) -> None:
            self.name = name
            self._lines = lines
            self.returncode = rc

        @property
        def stdout(self):
            yield from self._lines

        def tunnels(self, timeout: float = 30.0):
            return {DEFAULT_INFERENCE_PORT: _Tunnel()}

        def wait(self, raise_on_termination: bool = False):
            return None

        def terminate(self):
            terminated_b.append(self.name)

    def _create_inv_fail(*cmd, **kwargs):
        proto = (kwargs.get("env") or {}).get("RADIANT_PROTO_TOKEN", "")
        pfx = f"{proto} " if proto else ""
        if "serve" in cmd:
            return _SbB(
                "miner",
                [
                    pfx + STARTED_MARKER + "\n",
                    pfx + LOADED_MARKER + "\n",
                    pfx + RESULT_PREFIX + json.dumps({"status": "completed", "mode": "serve"}) + "\n",
                ],
            )
        return _SbB(
            "coordinator",
            [
                pfx + STARTED_MARKER + "\n",
                pfx + RESULT_PREFIX + json.dumps({
                    "status": "failed",
                    "reason_code": R.BAD_OUTPUT,
                    "detail": "in-round invariance check failed",
                }) + "\n",
            ],
            rc=1,
        )

    fake_modal_b = SimpleNamespace(
        App=SimpleNamespace(lookup=lambda *a, **k: "APP"),
        Image=SimpleNamespace(from_id=lambda iid: f"IMG:{iid}", debian_slim=lambda **k: _Img()),
        Volume=SimpleNamespace(from_name=lambda *a, **k: SimpleNamespace(read_only=lambda: "RO")),
        Sandbox=SimpleNamespace(create=_create_inv_fail),
    )
    monkeypatch.setitem(sys.modules, "modal", fake_modal_b)
    out_b = run_round_entry(
        image_id="im-1", volume_name="vol-1", gpu="T4", cpus=4, batch_size=None,
        manifest=manifest, total_megapixels=50.0, order_seed="22", memory_mib=4096,
    )
    assert out_b.status == "failed" and out_b.reason_code == R.BAD_OUTPUT
    assert set(terminated_b) == {"miner", "coordinator"}
