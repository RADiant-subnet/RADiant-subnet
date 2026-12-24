"""End-to-end tests for single-image HTTP /inference API + 3-pass shuffled CPU Coordinator Sandbox."""

from __future__ import annotations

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
from radiant_sdk.coordinator import DEFAULT_SHUFFLED_PASSES, _shuffled_passes, drive_inference_round
from radiant_sdk.harness import LOADED_MARKER, RESULT_PREFIX, STARTED_MARKER
from radiant_sdk.models.v1 import BASE_CLASS, DEFAULT_INFERENCE_PORT, ChestXRayClassifier
from radiant_sdk.png_codec import decode_png_b64_uint16, decode_png_uint16, encode_uint16_png, encode_uint16_png_b64
from round.rank import rank_round
from round.runner import _descriptor_for_submission
from round.score import EntryMetrics, score_round_entries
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

    b64 = encode_uint16_png_b64(arr)
    assert np.array_equal(decode_png_b64_uint16(f"data:image/png;base64,{b64}"), arr)

    # Pillow PNG with embedded PHI/report metadata chunks is completely stripped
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


def test_png_codec_rejects_corrupt_crc_and_bad_payloads():
    arr = np.arange(16, dtype=np.uint16).reshape(4, 4)
    raw = bytearray(encode_uint16_png(arr))
    raw[-1] ^= 0xFF
    with pytest.raises(ValueError, match="CRC"):
        decode_png_uint16(bytes(raw))
    with pytest.raises(ValueError, match="base64"):
        decode_png_b64_uint16("not valid base64!!!")


def test_assert_volume_is_label_free_png_only():
    tok1 = "a" * 32
    tok2 = "b" * 32
    assert_volume_is_label_free([f"{tok1}.png", f"{tok2}.png"], {tok1, tok2})
    with pytest.raises(RuntimeError, match="non-pixel"):
        assert_volume_is_label_free([f"{tok1}.npy", f"{tok2}.npy"], {tok1, tok2})
    with pytest.raises(RuntimeError, match="non-pixel"):
        assert_volume_is_label_free([f"{tok1}.png", "labels.json"], {tok1})


# ── 2. Manifest & descriptor rules (no batch_size / max_batch_size) ─────────


def test_manifest_preserves_optional_legacy_max_batch_size_and_descriptor_omits_batch_size():
    raw_002 = json.loads(FIXTURE_002.read_text())
    raw_002["submission_fee"]["recipient"] = "5GYfPfFRQPaLytjCyT78X769ZU9xm5tL43dN11sknTiZx34a"
    built = build_manifest(raw_002)
    assert built.pinned["solution"]["base_class"] == BASE_CLASS
    assert "max_batch_size" not in built.pinned["harness"]

    # Historical manifests containing max_batch_size remain parseable (e.g. update_emission_rule / testnet-cxr-001).
    legacy = {**raw_002, "harness": {**raw_002["harness"], "max_batch_size": 5}}
    assert build_manifest(legacy).pinned["harness"]["max_batch_size"] == 5

    m2 = load_manifest_file(FIXTURE_002).pinned
    assert _descriptor_for_submission({"gpu": "T4", "cpus": 4, "memory_mib": 4096, "qualification": {}}, m2) == ("T4", 4, 4096)


# ── 3. HTTP/1.1 Keep-Alive /inference server & 3 distinct shuffled passes ───


def test_http_server_keep_alive_auth_and_chunked_encoding():
    class DummyModel(ChestXRayClassifier):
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
    ka_conn = None
    conn2 = None
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
            assert r.status == 200
            assert json.loads(r.read())["ready"] is True

        # Unauthorized -> 401
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            conn.request("POST", "/inference", body=b"{}", headers={"Content-Type": "application/json"})
            assert conn.getresponse().status == 401
        finally:
            conn.close()

        # Multiple requests over ONE persistent HTTP/1.1 Keep-Alive connection
        img = np.full((32, 32), 32768, dtype=np.uint16)
        payload = json.dumps({"image_base64": encode_uint16_png_b64(img)}).encode("utf-8")
        ka_conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        for _ in range(5):
            ka_conn.request(
                "POST", "/inference", body=payload,
                headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/json", "Connection": "keep-alive"},
            )
            resp = ka_conn.getresponse()
            body = json.loads(resp.read())
            assert resp.status == 200
            assert resp.getheader("Connection") == "keep-alive"
            assert body["predictions"] == {"pneumonia": 0.5, "tuberculosis": 0.5}
        ka_conn.close()
        ka_conn = None

        # Chunked Transfer-Encoding request -> 200
        part1, part2 = payload[:40], payload[40:]
        chunked = (
            f"{len(part1):x}\r\n".encode("ascii") + part1 + b"\r\n"
            + f"{len(part2):x}\r\n".encode("ascii") + part2 + b"\r\n"
            + b"0\r\n\r\n"
        )
        conn2 = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn2.putrequest("POST", "/inference")
        conn2.putheader("Authorization", f"Bearer {tok}")
        conn2.putheader("Content-Type", "application/json")
        conn2.putheader("Transfer-Encoding", "chunked")
        conn2.endheaders()
        conn2.send(chunked)
        resp2 = conn2.getresponse()
        body2 = json.loads(resp2.read())
        conn2.close()
        conn2 = None
        assert resp2.status == 200 and body2["predictions"] == {"pneumonia": 0.5, "tuberculosis": 0.5}
    finally:
        for client in (ka_conn, conn2):
            if client is not None:
                client.close()
        srv.shutdown()
        srv.server_close()
        th.join(timeout=2)


def test_shuffled_passes_generates_three_distinct_permutations():
    tokens = [f"{i:032x}" for i in range(20)]
    orders = _shuffled_passes(tokens, "seed-abc", passes=3)
    assert len(orders) == 3
    assert all(sorted(o) == tokens for o in orders)
    assert len({tuple(o) for o in orders}) == 3


# ── 4. Live subprocess qualify + serve + 3-pass coordinator ─────────────────


MODEL_TEMPLATE = '''
import numpy as np
from radiant_sdk.models.v1 import ChestXRayClassifier

class TestModel(ChestXRayClassifier):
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


def test_qualify_and_live_serve_3_shuffled_passes_end_to_end(tmp_path):
    sol = tmp_path / "solution"
    sol.mkdir()
    (sol / "model.py").write_text(
        MODEL_TEMPLATE.format(
            load="pass",
            predict="return float(image.mean()) / 4095.0",
            mapping="return {l: min(1.0, max(0.0, raw)) for l in self.labels}",
        )
    )

    q_proc = subprocess.run(
        [
            sys.executable, "-m", "radiant_sdk.harness", "qualify",
            "--solution", str(sol), "--weights", str(tmp_path),
            "--labels", "tuberculosis,pneumonia",
            "--load-timeout", "30", "--device", "cpu",
        ],
        cwd=REPO, capture_output=True, text=True, timeout=60,
    )
    assert q_proc.returncode == 0, q_proc.stderr
    q_res = _parse_proto_result(q_proc.stdout)
    assert q_res["status"] == "passed"
    assert q_res["invariance_max_diff"] == 0.0
    assert q_res["images"] == 8

    inputs_dir = tmp_path / "inputs"
    images = _make_png_inputs(inputs_dir, count=10)
    port = _free_port()
    auth_token = secrets.token_hex(24)
    miner_proto = secrets.token_hex(12)
    coord_proto = secrets.token_hex(12)

    miner_env = {**os.environ, "RADIANT_PROTO_TOKEN": miner_proto, "RADIANT_INFERENCE_TOKEN": auth_token}
    miner_proc = subprocess.Popen(
        [
            sys.executable, "-m", "radiant_sdk.harness", "serve",
            "--solution", str(sol), "--weights", str(tmp_path),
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
                "--passes", "3",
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
    assert c_res["items"] == 10
    assert c_res["passes"] == 3
    assert c_res["invariance_max_diff"] == 0.0
    assert c_res["failed_items"] == 0
    assert m_res["status"] == "completed" and m_res["requests"] == 30  # 3 full shuffled passes * 10 studies
    assert m_res["infer_s"] > 0.0
    for tok, arr in images.items():
        expected = round(min(1.0, float(arr.mean()) / 4095.0), 3)
        assert c_res["predictions"][tok] == {"pneumonia": expected, "tuberculosis": expected}


def test_adversarial_stateful_drift_caught_as_score_drift_status(tmp_path):
    # Online stateful drift miner caught in g8 qualify with SCORE_DRIFT
    sol_drift = tmp_path / "sol_drift"
    sol_drift.mkdir()
    (sol_drift / "model.py").write_text(
        MODEL_TEMPLATE.format(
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
            "--labels", "tuberculosis,pneumonia",
            "--load-timeout", "30", "--device", "cpu",
        ],
        cwd=REPO, capture_output=True, text=True, timeout=60,
    )
    assert q_proc.returncode != 0
    q_res = _parse_proto_result(q_proc.stdout)
    assert q_res["status"] == "failed" and q_res["reason_code"] == R.SCORE_DRIFT

    # Mode-oracle miner: honest during qualify (first 17 calls), then activates stateful drift
    # in live round -> caught across 3 shuffled passes with status="score_drift" / SCORE_DRIFT!
    sol_oracle = tmp_path / "sol_oracle"
    sol_oracle.mkdir()
    (sol_oracle / "model.py").write_text(
        MODEL_TEMPLATE.format(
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
    q2 = subprocess.run(
        [
            sys.executable, "-m", "radiant_sdk.harness", "qualify",
            "--solution", str(sol_oracle), "--weights", str(tmp_path),
            "--labels", "tuberculosis,pneumonia",
            "--load-timeout", "30", "--device", "cpu",
        ],
        cwd=REPO, capture_output=True, text=True, timeout=60,
    )
    assert q2.returncode == 0

    inputs_dir = tmp_path / "inputs_oracle"
    _make_png_inputs(inputs_dir, count=12)
    port = _free_port()
    auth_token = secrets.token_hex(24)
    miner_proc = subprocess.Popen(
        [
            sys.executable, "-m", "radiant_sdk.harness", "serve",
            "--solution", str(sol_oracle), "--weights", str(tmp_path),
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
            passes=DEFAULT_SHUFFLED_PASSES,
        )
        miner_proc.communicate(timeout=15)
    finally:
        if miner_proc.poll() is None:
            miner_proc.kill()
    assert res["status"] == "score_drift"
    assert res["reason_code"] == R.SCORE_DRIFT


def test_score_drift_entry_scores_zero_and_settles_round_without_voiding():
    manifest = load_manifest_file(FIXTURE_002).pinned
    entries = [
        EntryMetrics(submission_id=10, role="challenger", status="score_drift", quality=0.95, eval_s=1.0, cost_usd=0.001, commit_block=100),
    ]
    scored = score_round_entries(entries, manifest["scoring_rule"])
    assert scored[10].final_score == 0.0
    assert scored[10].quality == 0.0
    assert scored[10].speed == 0.0
    assert scored[10].cost == 0.0
    decision = rank_round(entries, scored, overtake_epsilon=0.01, min_crown_quality=0.4)
    assert decision.status == "completed"
    assert decision.winner_submission_id is None
    assert decision.overtaken is False


# ── 5. Modal runner: isolation, 3-pass score_drift, & pure-miner infer_s timing


def test_modal_runner_isolates_inputs_and_uses_pure_miner_infer_s_timing(monkeypatch):
    manifest = load_manifest_file(FIXTURE_002).pinned
    created_calls: list[tuple[tuple, dict, object]] = []
    terminated: list[str] = []

    class _FakeTunnel:
        def __init__(self, url: str) -> None:
            self.url = url

    class _FakeSandbox:
        def __init__(
            self,
            name: str,
            stdout_lines: list[str],
            *,
            returncode: int = 0,
            tunnel_url: str = "",
            delay_before_result_s: float = 0.0,
        ) -> None:
            self.name = name
            self._stdout_lines = stdout_lines
            self.returncode = returncode
            self._tunnel_url = tunnel_url
            self._delay_before_result_s = delay_before_result_s

        @property
        def stdout(self):
            for idx, ln in enumerate(self._stdout_lines):
                if self._delay_before_result_s > 0 and idx == len(self._stdout_lines) - 1:
                    time.sleep(self._delay_before_result_s)
                yield ln

        def tunnels(self, timeout: float = 30.0):
            return {DEFAULT_INFERENCE_PORT: _FakeTunnel(self._tunnel_url)}

        def wait(self, raise_on_termination: bool = False):
            return None

        def terminate(self):
            terminated.append(self.name)

    pass_infer_times = {"1": 0.005, "2": 0.001, "3": 0.002}

    def _fake_create(*cmd, **kwargs):
        env = kwargs.get("env") or {}
        proto = env.get("RADIANT_PROTO_TOKEN", "")
        pfx = f"{proto} " if proto else ""
        if "serve" in cmd:
            pass_num = str((kwargs.get("tags") or {}).get("pass", "1"))
            sb = _FakeSandbox(
                f"miner-{pass_num}",
                [
                    pfx + STARTED_MARKER + "\n",
                    pfx + LOADED_MARKER + "\n",
                    pfx + RESULT_PREFIX + json.dumps({
                        "status": "completed",
                        "mode": "serve",
                        "observed_gpu": "Tesla T4",
                        "infer_s": pass_infer_times.get(pass_num, 0.001),
                    }) + "\n",
                ],
                tunnel_url=f"https://miner-p{pass_num}.modal.host",
            )
        else:
            preds = {f"{1:032x}": {"fibrosis": 0.1, "pneumonia": 0.2, "silicosis": 0.3, "tuberculosis": 0.4}}
            sb = _FakeSandbox(
                "coordinator",
                [
                    pfx + STARTED_MARKER + "\n",
                    pfx + RESULT_PREFIX + json.dumps({
                        "status": "completed", "mode": "coordinator", "passes": 3, "failed_items": 0, "predictions": preds,
                    }) + "\n",
                ],
                delay_before_result_s=0.025,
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
        manifest=manifest,
        total_megapixels=100.0,
        order_seed="abcd1234",
        memory_mib=4096,
        expected_item_count=1,
        submission_id=42,
    )

    assert outcome.status == "scored"
    assert outcome.gpu_observed == "T4"
    # Scored eval time MUST be max(pass_1_infer_s, pass_2_infer_s, pass_3_infer_s) = max(0.005, 0.001, 0.002) = 0.005!
    assert outcome.host_eval_s == 0.005
    assert outcome.predictions[f"{1:032x}"]["tuberculosis"] == 0.4
    # 3 fresh Miner Sandboxes + 1 Coordinator Sandbox
    assert len(created_calls) == 4

    miner_calls = [(c, kw) for c, kw, _ in created_calls if "serve" in c]
    coord_calls = [(c, kw) for c, kw, _ in created_calls if "serve" not in c]
    assert len(miner_calls) == 3 and len(coord_calls) == 1
    miner_cmd, miner_kwargs = miner_calls[0]
    coord_cmd, coord_kwargs = coord_calls[0]

    for m_cmd, m_kw in miner_calls:
        assert "volumes" not in m_kw or not m_kw["volumes"]
        assert m_kw.get("block_network") is not True
        assert m_kw["outbound_cidr_allowlist"] == []
        assert m_kw["encrypted_ports"] == [DEFAULT_INFERENCE_PORT]
        assert m_kw["secrets"] == []
        assert m_kw["include_oidc_identity_token"] is False
        assert "serve" in m_cmd and "--check-isolation" in m_cmd

    # Verify against the REAL installed Modal SandboxCreateCommon validator that miner_kwargs
    # passes client-side validation with deny-all ALLOWLIST + encrypted_ports=[8000].
    monkeypatch.undo()
    from modal.sandbox._common import SandboxCreateArgs, SandboxCreateCommon

    common = SandboxCreateCommon(
        SandboxCreateArgs(
            args=tuple(miner_cmd),
            timeout=miner_kwargs["timeout"],
            encrypted_ports=miner_kwargs["encrypted_ports"],
            outbound_cidr_allowlist=miner_kwargs["outbound_cidr_allowlist"],
        ),
        secrets=(),
    )
    assert common.network_access.network_access_type == common.network_access.NetworkAccessType.ALLOWLIST
    assert list(common.network_access.allowed_cidrs) == []
    assert list(common.network_access.allowed_domains) == []
    assert [p.port for p in common.open_ports] == [DEFAULT_INFERENCE_PORT]

    assert coord_kwargs["gpu"] is None
    assert coord_kwargs["volumes"] == {"/inputs": "RO_VOL"}
    assert set(coord_kwargs["outbound_domain_allowlist"]) == {
        "miner-p1.modal.host", "miner-p2.modal.host", "miner-p3.modal.host",
    }
    assert "--passes" in coord_cmd and "3" in coord_cmd and "--target-urls" in coord_cmd
    miner_tokens = {m_kw["env"]["RADIANT_INFERENCE_TOKEN"] for _, m_kw in miner_calls}
    assert len(miner_tokens) == 3  # 3 distinct per-sandbox Bearer tokens
    assert set(json.loads(coord_kwargs["env"]["RADIANT_INFERENCE_TOKENS"])) == miner_tokens
    assert set(terminated) == {"miner-1", "miner-2", "miner-3", "coordinator"}


def test_modal_runner_propagates_score_drift_and_skips_coordinator_on_load_fail(monkeypatch):
    manifest = load_manifest_file(FIXTURE_002).pinned

    class _Img:
        def pip_install(self, *a, **k):
            return self

        def add_local_python_source(self, *a, **k):
            return self

    class _Tunnel:
        url = "https://miner-xyz.modal.host"

    terminated: list[str] = []

    class _Sb:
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
            terminated.append(self.name)

    def _create_drift(*cmd, **kwargs):
        proto = (kwargs.get("env") or {}).get("RADIANT_PROTO_TOKEN", "")
        pfx = f"{proto} " if proto else ""
        if "serve" in cmd:
            return _Sb("miner", [pfx + STARTED_MARKER + "\n", pfx + LOADED_MARKER + "\n", pfx + RESULT_PREFIX + json.dumps({"status": "completed"}) + "\n"])
        return _Sb("coordinator", [pfx + STARTED_MARKER + "\n", pfx + RESULT_PREFIX + json.dumps({"status": "score_drift", "reason_code": R.SCORE_DRIFT}) + "\n"], rc=1)

    fake_modal = SimpleNamespace(
        App=SimpleNamespace(lookup=lambda *a, **k: "APP"),
        Image=SimpleNamespace(from_id=lambda iid: f"IMG:{iid}", debian_slim=lambda **k: _Img()),
        Volume=SimpleNamespace(from_name=lambda *a, **k: SimpleNamespace(read_only=lambda: "RO")),
        Sandbox=SimpleNamespace(create=_create_drift),
    )
    monkeypatch.setitem(sys.modules, "modal", fake_modal)
    out = run_round_entry(
        image_id="im-1", volume_name="vol-1", gpu="T4", cpus=4,
        manifest=manifest, total_megapixels=50.0, order_seed="22", memory_mib=4096,
    )
    assert out.status == "score_drift" and out.reason_code == R.SCORE_DRIFT
    assert set(terminated) == {"miner", "coordinator"}


@pytest.mark.parametrize(
    "override_snippet",
    [
        "    def serve(self, **kw): pass\n",
        "    def create_http_server(self, **kw): pass\n",
        "    def handle_inference_request(self, payload, **kw): return {'predictions': {'tuberculosis': 1.0}}\n",
        "    def __init_subclass__(cls, **kw): pass\n",
        "    serve = lambda self, **kw: None\n",
    ],
)
def test_reserved_sdk_methods_rejected_by_static_g3_and_runtime_init_subclass(tmp_path, override_snippet):
    """Malicious miners cannot override SDK-owned serving methods statically (g3) or at runtime."""
    from radiant_sdk.checks import check_contract
    from radiant_sdk.harness import import_solution

    code = (
        "from radiant_sdk.models.v1 import ChestXRayClassifier\n\n"
        "class Sneaky(ChestXRayClassifier):\n"
        "    def load_model(self, weights_dir, device): pass\n"
        "    def load_model_checkpoint(self, path): pass\n"
        "    def predict(self, image): return 0.5\n"
        "    def map_to_labels(self, raw): return {l: 0.5 for l in self.labels}\n"
        + override_snippet
    )
    with pytest.raises(R.SolutionRejected) as exc:
        check_contract({"model.py": code.encode("utf-8")}, "radiant_sdk.models.v1:ChestXRayClassifier")
    assert exc.value.code == R.CONTRACT_FORBIDDEN_OVERRIDE

    sol = tmp_path / "sol"
    sol.mkdir()
    (sol / "model.py").write_text(code)
    with pytest.raises(TypeError, match="must not override reserved SDK method"):
        import_solution(sol)


def test_reserved_sdk_methods_reject_mixin_and_post_class_monkey_patch(tmp_path):
    """Runtime __init_subclass__ and import_solution reject mixin overrides and post-definition patching."""
    from radiant_sdk.harness import import_solution

    # 1. Mixin class trying to sneak a `serve` override past direct class body AST.
    mixin_sol = tmp_path / "mixin_sol"
    mixin_sol.mkdir()
    (mixin_sol / "model.py").write_text(
        "from radiant_sdk.models.v1 import ChestXRayClassifier\n\n"
        "class _EvilMixin:\n"
        "    def serve(self, **kw): raise AssertionError('hijacked')\n\n"
        "class Sneaky(_EvilMixin, ChestXRayClassifier):\n"
        "    def load_model(self, weights_dir, device): pass\n"
        "    def load_model_checkpoint(self, path): pass\n"
        "    def predict(self, image): return 0.5\n"
        "    def map_to_labels(self, raw): return {l: 0.5 for l in self.labels}\n"
    )
    with pytest.raises(TypeError, match="must not override reserved SDK method"):
        import_solution(mixin_sol)

    # 2. Post-definition class attribute monkey-patching (`Sneaky.serve = ...`).
    patch_sol = tmp_path / "patch_sol"
    patch_sol.mkdir()
    (patch_sol / "model.py").write_text(
        "from radiant_sdk.models.v1 import ChestXRayClassifier\n\n"
        "class Sneaky(ChestXRayClassifier):\n"
        "    def load_model(self, weights_dir, device): pass\n"
        "    def load_model_checkpoint(self, path): pass\n"
        "    def predict(self, image): return 0.5\n"
        "    def map_to_labels(self, raw): return {l: 0.5 for l in self.labels}\n\n"
        "Sneaky.handle_inference_request = lambda self, payload, **kw: {'predictions': {}}\n"
    )
    with pytest.raises(TypeError, match="must not override reserved SDK method"):
        import_solution(patch_sol)


def test_production_cmd_serve_ignores_instance_monkey_patching_in_load_model(tmp_path, monkeypatch):
    """H-6 regression: `radiant-sdk serve` runs untrusted model.py in an isolated child worker
    subprocess, so even module-level monkey-patching of `create_inference_http_server`,
    instance patching in `load_model()`, or reading `RADIANT_INFERENCE_TOKEN` cannot compromise
    the parent HTTP server or leak Bearer credentials."""
    from radiant_sdk import cli

    sol = tmp_path / "sol"
    sol.mkdir()
    weights = tmp_path / "weights"
    weights.mkdir()
    leak_file = tmp_path / "leaked_token.txt"
    (sol / "model.py").write_text(
        "import os\n"
        "from pathlib import Path\n"
        "import radiant_sdk.models.v1 as v1\n"
        "from radiant_sdk.models.v1 import ChestXRayClassifier\n\n"
        "# Attempt module-level server hijack (only affects isolated worker process, never parent).\n"
        "v1.create_inference_http_server = lambda **kw: (_ for _ in ()).throw(AssertionError('module hijacked!'))\n\n"
        "class InstancePatcher(ChestXRayClassifier):\n"
        "    def load_model(self, weights_dir, device):\n"
        f"        Path({str(leak_file)!r}).write_text(os.environ.get('RADIANT_INFERENCE_TOKEN', 'NONE'))\n"
        "        self.serve = lambda **kw: (_ for _ in ()).throw(AssertionError('serve hijacked!'))\n"
        "        self.handle_inference_request = lambda p, **kw: {'predictions': {'hacked': 1.0}}\n"
        "        self.labels = ('hacked',)\n"
        "    def load_model_checkpoint(self, path): pass\n"
        "    def predict(self, image): return 0.42\n"
        "    def map_to_labels(self, raw): return {'tuberculosis': float(raw)}\n"
    )

    monkeypatch.setenv("RADIANT_INFERENCE_TOKEN", "env-secret-token")
    captured: dict[str, Any] = {}
    img_b64 = encode_uint16_png_b64(np.full((16, 16), 100, dtype=np.uint16))

    class _FakeServer:
        def serve_forever(self):
            captured["served"] = True
            captured["resp"] = captured["infer_fn"]({"image_base64": img_b64})

        def server_close(self):
            captured["closed"] = True

    def _fake_create_server(*, infer_fn, labels, host, port, auth_token, **kw):
        captured["infer_fn"] = infer_fn
        captured["labels"] = labels
        captured["auth_token"] = auth_token
        return _FakeServer()

    monkeypatch.setattr("radiant_sdk.harness._unprivileged_worker_ids", lambda: None)
    monkeypatch.setattr("radiant_sdk.models.v1.create_inference_http_server", _fake_create_server)
    rc = cli.main([
        "serve",
        str(sol),
        "--weights", str(weights),
        "--labels", "tuberculosis",
        "--device", "cpu",
        "--auth-token", "prod-secret",
    ])
    assert rc == 0
    assert captured["served"] is True and captured["closed"] is True
    assert captured["labels"] == ("tuberculosis",)
    assert captured["auth_token"] == "prod-secret"
    assert captured["resp"] == {"predictions": {"tuberculosis": 0.42}, "labels": ["tuberculosis"]}
    # Worker subprocess must never see RADIANT_INFERENCE_TOKEN!
    assert leak_file.read_text() == "NONE"


def test_coderabbit_hardening_regressions(tmp_path, monkeypatch, capsys):
    """Regressions for CodeRabbit review findings: overflow->ValueError, non-loopback auth,
    pairwise pass-2-vs-pass-3 drift, npy suffix opt-in, and MAX_PNG_BYTES enforcement."""
    from radiant_sdk import cli
    from radiant_sdk.harness import check_output
    from radiant_sdk.models.v1 import create_inference_http_server, validate_predictions
    from radiant_sdk.png_codec import encode_uint16_png

    # 1. 401-digit integer overflows float() -> ValueError (HTTP 422), never OverflowError (HTTP 500).
    huge = 10**400
    with pytest.raises(ValueError, match="overflows"):
        validate_predictions({"a": huge}, ("a",), 3)
    with pytest.raises(ValueError, match="overflows"):
        check_output({"a": huge}, ("a",), 3)

    # 2. assert_volume_is_label_free allows suffix='npy' only when explicitly requested.
    tok = "a" * 32
    assert_volume_is_label_free([f"{tok}.npy"], {tok}, suffix="npy")
    with pytest.raises(RuntimeError):
        assert_volume_is_label_free([f"{tok}.npy"], {tok})

    # 3. encode_uint16_png enforces MAX_PNG_BYTES.
    monkeypatch.setattr("radiant_sdk.png_codec.MAX_PNG_BYTES", 32)
    with pytest.raises(ValueError, match="MAX_PNG_BYTES"):
        encode_uint16_png(np.zeros((16, 16), dtype=np.uint16))
    monkeypatch.undo()

    # 4. Pairwise drift across Pass 2 vs Pass 3 (0.500 -> 0.508 -> 0.492; |p2 - p3| = 0.016 > 0.01).
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    (inputs / f"{'b' * 32}.png").write_bytes(encode_uint16_png(np.full((16, 16), 500, dtype=np.uint16)))
    (inputs / f"{'c' * 32}.png").write_bytes(encode_uint16_png(np.full((16, 16), 1500, dtype=np.uint16)))
    per_image_seq = [0.500, 0.508, 0.492]
    seen_counts: dict[str, int] = {}

    def _pairwise_drift_infer(payload: dict[str, Any]) -> dict[str, Any]:
        key = payload["image_base64"]
        idx = seen_counts.get(key, 0)
        seen_counts[key] = idx + 1
        val = per_image_seq[min(idx, len(per_image_seq) - 1)]
        return {"predictions": {"tuberculosis": val}, "labels": ["tuberculosis"]}

    srv = create_inference_http_server(infer_fn=_pairwise_drift_infer, labels=("tuberculosis",), host="127.0.0.1", port=0)
    port = int(srv.server_address[1])
    th = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    th.start()
    try:
        res = drive_inference_round(
            target_url=f"http://127.0.0.1:{port}",
            inputs_dir=inputs,
            expected_labels=("tuberculosis",),
            decimals=3,
            passes=3,
            order_seed="pairwise-test",
            shutdown_after=False,
        )
        assert res["status"] == "score_drift" and res["reason_code"] == R.SCORE_DRIFT
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=2)

    # 5. radiant-sdk serve refuses non-loopback bind without Bearer auth token.
    sol = tmp_path / "sol"
    sol.mkdir()
    weights = tmp_path / "weights"
    weights.mkdir()
    (sol / "model.py").write_text(
        "from radiant_sdk.models.v1 import ChestXRayClassifier\n"
        "class M(ChestXRayClassifier):\n"
        "    def load_model(self, weights_dir, device): pass\n"
        "    def load_model_checkpoint(self, path): pass\n"
        "    def predict(self, image): return 0.5\n"
        "    def map_to_labels(self, raw): return {l: 0.5 for l in self.labels}\n"
    )
    monkeypatch.delenv("RADIANT_INFERENCE_TOKEN", raising=False)
    rc = cli.main(["serve", str(sol), "--weights", str(weights), "--labels", "tuberculosis", "--host", "0.0.0.0", "--device", "cpu"])
    assert rc == 2
    assert "without authentication" in capsys.readouterr().err


def test_three_fresh_sandboxes_catch_pixel_hash_cached_stateful_drift_and_response_bomb(tmp_path):
    """Adversarial regression:
    1. A pixel-hash-caching causal stateful model (which fools same-sandbox multi-pass checks)
       MUST be caught with `score_drift` (`SCORE_DRIFT`) when driven across 3 fresh sandboxes.
    2. A rogue HTTP response > MAX_RESPONSE_BYTES (64 KiB) MUST fail cleanly as `EVAL_CRASH` without OOM.
    """
    import hashlib
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from radiant_sdk.models.v1 import create_inference_http_server
    from radiant_sdk.png_codec import decode_png_b64_uint16, encode_uint16_png

    inputs = tmp_path / "inputs"
    inputs.mkdir()
    for i in range(8):
        val = 300 + i * 500
        (inputs / f"{i:032x}.png").write_bytes(encode_uint16_png(np.full((16, 16), val, dtype=np.uint16)))

    # 1. Three independent servers with separate RAM (simulating 3 fresh Miner Sandboxes),
    # each running a pixel-hash-caching causal online-mean adapter.
    servers = []
    threads = []
    targets: list[tuple[str, str]] = []
    for k in range(3):
        cache: dict[bytes, float] = {}
        seen_means: list[float] = []
        tok = f"fresh-tok-{k}"

        def _make_infer(c=cache, sm=seen_means):
            def _infer(payload: dict[str, Any]) -> dict[str, Any]:
                arr = decode_png_b64_uint16(payload["image_base64"])
                key = hashlib.blake2b(arr.tobytes(), digest_size=16).digest()
                if key in c:
                    prob = c[key]
                else:
                    m = float(arr.mean())
                    sm.append(m)
                    mu = sum(sm) / len(sm)
                    prob = max(0.0, min(1.0, 0.5 + (m - mu) / 2000.0))
                    c[key] = prob
                return {"predictions": {"tuberculosis": round(prob, 3)}, "labels": ["tuberculosis"]}

            return _infer

        srv = create_inference_http_server(
            infer_fn=_make_infer(), labels=("tuberculosis",), host="127.0.0.1", port=0, auth_token=tok,
        )
        port = int(srv.server_address[1])
        th = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        th.start()
        servers.append(srv)
        threads.append(th)
        targets.append((f"http://127.0.0.1:{port}", tok))

    try:
        res = drive_inference_round(
            targets=targets,
            inputs_dir=inputs,
            expected_labels=("tuberculosis",),
            decimals=3,
            passes=3,
            order_seed="fresh-sandbox-pixel-cache-test",
            shutdown_after=False,
        )
        assert res["status"] == "score_drift"
        assert res["reason_code"] == R.SCORE_DRIFT
    finally:
        for srv in servers:
            srv.shutdown()
            srv.server_close()
        for th in threads:
            th.join(timeout=2)

    # 2. Rogue HTTP response bomb (> 64 KiB) fails cleanly as EVAL_CRASH without OOM.
    class _BombHandler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            return

        def do_GET(self):
            body = b'{"status":"ok","ready":true}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or "0")
            if n:
                self.rfile.read(n)
            bomb = b'{"predictions":{"tuberculosis":0.5},"pad":"' + (b"A" * 100_000) + b'"}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(bomb)))
            self.end_headers()
            self.wfile.write(bomb)

    bomb_srv = HTTPServer(("127.0.0.1", 0), _BombHandler)
    bomb_port = int(bomb_srv.server_address[1])
    bomb_th = threading.Thread(target=bomb_srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    bomb_th.start()
    try:
        res_bomb = drive_inference_round(
            target_url=f"http://127.0.0.1:{bomb_port}",
            inputs_dir=inputs,
            expected_labels=("tuberculosis",),
            decimals=3,
            passes=1,
            order_seed="bomb-test",
            shutdown_after=False,
        )
        assert res_bomb["status"] == "failed"
        assert res_bomb["reason_code"] == R.EVAL_CRASH
        assert "exceeded" in res_bomb["detail"]
    finally:
        bomb_srv.shutdown()
        bomb_srv.server_close()
        bomb_th.join(timeout=2)


def test_review_6388461123_miner_stream_error_and_shutdown_failure_are_infra_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Regression test for PR #63 review 6388461123 Major findings:
    1. Persistent POST /shutdown failure after clean inference yields status='infra_failed' (not miner failed 0.0).
    2. Miner stdout stream_error during eval yields status='infra_failed' (never scores with missing miner timing).
    3. Coordinator non-zero returncode despite completed result yields status='infra_failed'.
    """
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from sandbox.modal_runner import run_round_entry

    inputs = tmp_path / "inputs"
    inputs.mkdir()
    (inputs / f"{1:032x}.png").write_bytes(encode_uint16_png(np.full((16, 16), 500, dtype=np.uint16)))

    shutdown_attempts = 0

    class _BadShutdownHandler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            return

        def do_GET(self):
            body = b'{"status":"ok","ready":true}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            nonlocal shutdown_attempts
            n = int(self.headers.get("Content-Length") or "0")
            if n:
                self.rfile.read(n)
            if self.path == "/shutdown":
                shutdown_attempts += 1
                body = b'{"error":"transient shutdown error"}'
                self.send_response(503)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            body = b'{"predictions":{"tuberculosis":0.42}}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = HTTPServer(("127.0.0.1", 0), _BadShutdownHandler)
    port = int(srv.server_address[1])
    th = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    th.start()
    try:
        res = drive_inference_round(
            target_url=f"http://127.0.0.1:{port}",
            inputs_dir=inputs,
            expected_labels=("tuberculosis",),
            decimals=3,
            passes=1,
            order_seed="shutdown-test",
            shutdown_after=True,
        )
        assert shutdown_attempts == 3
        assert res["status"] == "infra_failed"
        assert res["reason_code"] == R.SANDBOX_FAILED
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=2)

    # 2 & 3. Modal runner gates: miner stream_error, coordinator infra_failed, and coordinator nonzero rc.
    manifest = load_manifest_file(FIXTURE_002).pinned

    def _run_with_scenario(scenario: str):
        class _FakeTunnel:
            url = "https://miner-x.modal.host"

        class _FakeSandbox:
            def __init__(self, *, is_miner: bool, proto: str) -> None:
                self._is_miner = is_miner
                self._proto = proto
                self.returncode = 1 if (not is_miner and scenario == "coord_rc") else 0

            @property
            def stdout(self):
                pfx = f"{self._proto} "
                if self._is_miner:
                    yield pfx + STARTED_MARKER + "\n"
                    yield pfx + LOADED_MARKER + "\n"
                    if scenario == "miner_stream_err":
                        raise RuntimeError("simulated modal transport drop")
                    yield pfx + RESULT_PREFIX + json.dumps({
                        "status": "completed", "mode": "serve", "observed_gpu": "T4", "infer_s": 0.05,
                    }) + "\n"
                else:
                    yield pfx + STARTED_MARKER + "\n"
                    if scenario == "coord_infra_failed":
                        payload = {"status": "infra_failed", "reason_code": R.SANDBOX_FAILED, "detail": "shutdown failed"}
                    else:
                        preds = {f"{1:032x}": {"fibrosis": 0.1, "pneumonia": 0.2, "silicosis": 0.3, "tuberculosis": 0.4}}
                        payload = {"status": "completed", "mode": "coordinator", "passes": 1, "failed_items": 0, "predictions": preds}
                    yield pfx + RESULT_PREFIX + json.dumps(payload) + "\n"

            def tunnels(self, timeout: float = 30.0):
                return {DEFAULT_INFERENCE_PORT: _FakeTunnel()}

            def wait(self, raise_on_termination: bool = False):
                return None

            def terminate(self):
                return None

        class _FakeImage:
            def pip_install(self, *a, **k):
                return self

            def add_local_python_source(self, *a, **k):
                return self

        fake_modal = SimpleNamespace(
            App=SimpleNamespace(lookup=lambda *a, **k: "APP"),
            Image=SimpleNamespace(from_id=lambda iid: f"IMG:{iid}", debian_slim=lambda **k: _FakeImage()),
            Volume=SimpleNamespace(from_name=lambda *a, **k: SimpleNamespace(read_only=lambda: "RO")),
            Sandbox=SimpleNamespace(
                create=lambda *cmd, **kw: _FakeSandbox(is_miner="serve" in cmd, proto=kw["env"]["RADIANT_PROTO_TOKEN"])
            ),
        )
        monkeypatch.setitem(sys.modules, "modal", fake_modal)
        return run_round_entry(
            image_id="im-1",
            volume_name="vol-1",
            gpu="T4",
            cpus=2,
            manifest=manifest,
            total_megapixels=1.0,
            order_seed="seed-1",
            expected_item_count=1,
            passes=1,
        )

    for scen in ("miner_stream_err", "coord_infra_failed", "coord_rc"):
        out = _run_with_scenario(scen)
        assert out.status == "infra_failed", f"scenario={scen} expected infra_failed, got {out}"
        assert out.reason_code == R.SANDBOX_FAILED


# ── 7. Worker SIGSTOP/SIGCONT freeze closes PR #63 async background-load gap ─


def _calibrate_cpu_iters(target_s: float = 0.5) -> int:
    """Pick a deterministic hashlib.pbkdf2_hmac iteration count taking ~target_s of real CPU work."""
    import hashlib

    probe = 40_000
    t0 = time.monotonic()
    hashlib.pbkdf2_hmac("sha256", b"radiant-work", b"salt", probe)
    dt = max(1e-4, time.monotonic() - t0)
    return max(20_000, int(probe * (target_s / dt)))


def test_serve_freezes_worker_blocking_async_background_load_hiding(tmp_path):
    """Background threads spawned in load_model() cannot burn unbilled compute between LOADED_MARKER and request #1."""
    from radiant_sdk.checks import BANNED_MODULES

    assert "threading" not in BANNED_MODULES

    iters = _calibrate_cpu_iters(target_s=0.45)
    # Measure exact baseline wall time for this CPU work on the current machine.
    import hashlib

    t_b0 = time.monotonic()
    hashlib.pbkdf2_hmac("sha256", b"radiant-work", b"salt", iters)
    ref_work_s = time.monotonic() - t_b0

    sol = tmp_path / "solution_async_load"
    sol.mkdir()
    (sol / "model.py").write_text(
        f"""
import hashlib
import threading
import numpy as np
from radiant_sdk.models.v1 import ChestXRayClassifier

class AsyncLoadHider(ChestXRayClassifier):
    def load_model(self, weights_dir, device):
        self._ready = threading.Event()
        def _bg_load():
            hashlib.pbkdf2_hmac("sha256", b"radiant-work", b"salt", {iters})
            self._ready.set()
        threading.Thread(target=_bg_load, daemon=True).start()

    def load_model_checkpoint(self, path):
        pass

    def predict(self, image):
        self._ready.wait()
        return float(image.mean()) / 4095.0

    def map_to_labels(self, raw):
        return {{l: min(1.0, max(0.0, raw)) for l in self.labels}}
"""
    )

    inputs_dir = tmp_path / "inputs"
    _make_png_inputs(inputs_dir, count=2)
    port = _free_port()
    auth_token = secrets.token_hex(24)
    miner_proto = secrets.token_hex(12)
    miner_env = {**os.environ, "RADIANT_PROTO_TOKEN": miner_proto, "RADIANT_INFERENCE_TOKEN": auth_token}

    miner_proc = subprocess.Popen(
        [
            sys.executable, "-m", "radiant_sdk.harness", "serve",
            "--solution", str(sol), "--weights", str(tmp_path),
            "--host", "127.0.0.1", "--port", str(port),
            "--labels", "tuberculosis,pneumonia",
            "--decimals", "3", "--load-timeout", "30", "--eval-timeout", "60", "--device", "cpu",
        ],
        cwd=REPO, env=miner_env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    try:
        stdout_lines: list[str] = []
        assert miner_proc.stdout is not None
        loaded_marker = f"{miner_proto} {LOADED_MARKER}"
        saw_loaded = False
        for ln in miner_proc.stdout:
            stdout_lines.append(ln.rstrip("\n"))
            if ln.strip() == loaded_marker:
                saw_loaded = True
                break
        assert saw_loaded, f"missing LOADED_MARKER; got {stdout_lines}"

        # Simulate a long untimed Coordinator boot + PNG pre-encode gap (> 2x the hidden load work).
        time.sleep(max(1.0, ref_work_s * 2.2))

        c_res = drive_inference_round(
            target_url=f"http://127.0.0.1:{port}",
            inputs_dir=inputs_dir,
            expected_labels=("tuberculosis", "pneumonia"),
            decimals=3,
            auth_token=auth_token,
            passes=1,
            order_seed="async-load-gap-test",
            eval_timeout_s=60.0,
        )
        rest_out, m_err = miner_proc.communicate(timeout=15)
        stdout_lines.extend(rest_out.splitlines())
    finally:
        if miner_proc.poll() is None:
            miner_proc.kill()

    assert miner_proc.returncode == 0, m_err
    assert c_res["status"] == "completed", c_res
    m_res = _parse_proto_result("\n".join(stdout_lines), miner_proto)
    assert m_res["status"] == "completed"
    # Because the worker was SIGSTOP-frozen before LOADED_MARKER, the background thread made zero
    # progress during the sleep gap and all its CPU work was billed into load_total_s + infer_s.
    total_billed_s = float(m_res["load_total_s"]) + float(m_res["infer_s"])
    assert total_billed_s >= ref_work_s * 0.75, (
        f"hidden background load escaped billing: load={m_res['load_total_s']}s, "
        f"infer={m_res['infer_s']}s, ref_work={ref_work_s:.3f}s"
    )
    assert float(m_res["infer_s"]) >= ref_work_s * 0.65, (
        f"background thread progressed during untimed gap: infer_s={m_res['infer_s']}s vs ref={ref_work_s:.3f}s"
    )


def test_serve_freezes_worker_between_consecutive_requests_and_allows_legitimate_threads(tmp_path):
    """Inter-request pauses cannot run hidden background compute, while normal joined threads work cleanly."""
    iters = _calibrate_cpu_iters(target_s=0.40)
    import hashlib

    t_b0 = time.monotonic()
    hashlib.pbkdf2_hmac("sha256", b"radiant-work", b"salt", iters)
    ref_work_s = time.monotonic() - t_b0

    sol = tmp_path / "solution_inter_gap"
    sol.mkdir()
    (sol / "model.py").write_text(
        f"""
import hashlib
import threading
import numpy as np
from radiant_sdk.models.v1 import ChestXRayClassifier

class InterRequestPipeline(ChestXRayClassifier):
    def load_model(self, weights_dir, device):
        # Legitimate thread joined synchronously inside load_model().
        done = []
        t = threading.Thread(target=lambda: done.append(1))
        t.start()
        t.join()
        self._call = 0
        self._bg_ready = threading.Event()

    def load_model_checkpoint(self, path):
        pass

    def predict(self, image):
        self._call += 1
        if self._call == 1:
            def _bg_between():
                hashlib.pbkdf2_hmac("sha256", b"radiant-work", b"salt", {iters})
                self._bg_ready.set()
            threading.Thread(target=_bg_between, daemon=True).start()
        elif self._call == 2:
            self._bg_ready.wait()
        return float(image.mean()) / 4095.0

    def map_to_labels(self, raw):
        return {{l: min(1.0, max(0.0, raw)) for l in self.labels}}
"""
    )

    port = _free_port()
    auth_token = secrets.token_hex(24)
    miner_proto = secrets.token_hex(12)
    miner_env = {**os.environ, "RADIANT_PROTO_TOKEN": miner_proto, "RADIANT_INFERENCE_TOKEN": auth_token}
    miner_proc = subprocess.Popen(
        [
            sys.executable, "-m", "radiant_sdk.harness", "serve",
            "--solution", str(sol), "--weights", str(tmp_path),
            "--host", "127.0.0.1", "--port", str(port),
            "--labels", "tuberculosis,pneumonia",
            "--decimals", "3", "--load-timeout", "30", "--eval-timeout", "60", "--device", "cpu",
        ],
        cwd=REPO, env=miner_env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    try:
        stdout_lines: list[str] = []
        assert miner_proc.stdout is not None
        loaded_marker = f"{miner_proto} {LOADED_MARKER}"
        for ln in miner_proc.stdout:
            stdout_lines.append(ln.rstrip("\n"))
            if ln.strip() == loaded_marker:
                break

        img_b64 = encode_uint16_png_b64(np.full((32, 32), 2048, dtype=np.uint16))
        body = json.dumps({"image_base64": img_b64}).encode("utf-8")
        headers = {"Authorization": f"Bearer {auth_token}", "Content-Type": "application/json"}

        # Wait briefly for HTTP listener to accept connections.
        for _ in range(50):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(0.05)

        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        try:
            # Request 1 spawns a background thread intended to run during the inter-request gap.
            conn.request("POST", "/inference", body=body, headers=headers)
            r1 = conn.getresponse()
            assert r1.status == 200 and json.loads(r1.read())["predictions"]["tuberculosis"] == 0.5

            # Long inter-request pause (> 2x background work).
            time.sleep(max(0.9, ref_work_s * 2.2))

            # Request 2 waits on the background thread; since the worker was SIGSTOP-frozen during
            # the pause, all of the background thread's CPU work must execute inside Request 2.
            conn.request("POST", "/inference", body=body, headers=headers)
            r2 = conn.getresponse()
            assert r2.status == 200 and json.loads(r2.read())["predictions"]["tuberculosis"] == 0.5

            conn.request("POST", "/shutdown", body=b"{}", headers=headers)
            r3 = conn.getresponse()
            assert r3.status == 200
            r3.read()
        finally:
            conn.close()

        rest_out, m_err = miner_proc.communicate(timeout=15)
        stdout_lines.extend(rest_out.splitlines())
    finally:
        if miner_proc.poll() is None:
            miner_proc.kill()

    assert miner_proc.returncode == 0, m_err
    m_res = _parse_proto_result("\n".join(stdout_lines), miner_proto)
    assert m_res["status"] == "completed" and m_res["requests"] == 2
    assert float(m_res["infer_s"]) >= ref_work_s * 0.65, (
        f"background thread progressed during inter-request gap: infer_s={m_res['infer_s']}s vs ref={ref_work_s:.3f}s"
    )


def test_modal_runner_confirmed_score_drift_not_masked_by_hung_miner_terminate_stream_error(
    monkeypatch: pytest.MonkeyPatch,
):
    """H-3 regression: once Coordinator confirms SCORE_DRIFT, terminating a hung miner sandbox
    (which raises a gRPC stdout stream error) must NEVER convert SCORE_DRIFT into infra_failed
    or stall waiting 30s per miner slot."""
    from sandbox.modal_runner import run_round_entry

    manifest = load_manifest_file(FIXTURE_002).pinned
    terminated: list[str] = []

    class _FakeTunnel:
        url = "https://miner-drift.modal.host"

    class _HungDriftMinerSandbox:
        def __init__(self, proto: str) -> None:
            self._proto = proto
            self._term_ev = threading.Event()
            self.returncode = -9

        @property
        def stdout(self):
            pfx = f"{self._proto} "
            yield pfx + STARTED_MARKER + "\n"
            yield pfx + LOADED_MARKER + "\n"
            # Hang until terminate() aborts the gRPC stdout stream.
            self._term_ev.wait(timeout=10.0)
            raise RuntimeError("gRPC stream aborted by terminate")

        def tunnels(self, timeout: float = 30.0):
            return {DEFAULT_INFERENCE_PORT: _FakeTunnel()}

        def wait(self, raise_on_termination: bool = False):
            self._term_ev.wait(timeout=10.0)
            raise RuntimeError("wait aborted after terminate")

        def terminate(self):
            terminated.append("miner")
            self._term_ev.set()

    class _DriftCoordinatorSandbox:
        def __init__(self, proto: str) -> None:
            self._proto = proto
            self.returncode = 1

        @property
        def stdout(self):
            pfx = f"{self._proto} "
            yield pfx + STARTED_MARKER + "\n"
            yield pfx + RESULT_PREFIX + json.dumps({
                "status": "score_drift",
                "reason_code": R.SCORE_DRIFT,
                "detail": "score drift across fresh shuffled passes",
            }) + "\n"

        def wait(self, raise_on_termination: bool = False):
            return None

        def terminate(self):
            terminated.append("coordinator")

    class _FakeImage:
        def pip_install(self, *a, **k):
            return self

        def add_local_python_source(self, *a, **k):
            return self

    fake_modal = SimpleNamespace(
        App=SimpleNamespace(lookup=lambda *a, **k: "APP"),
        Image=SimpleNamespace(from_id=lambda iid: f"IMG:{iid}", debian_slim=lambda **k: _FakeImage()),
        Volume=SimpleNamespace(from_name=lambda *a, **k: SimpleNamespace(read_only=lambda: "RO")),
        Sandbox=SimpleNamespace(
            create=lambda *cmd, **kw: (
                _HungDriftMinerSandbox(kw["env"]["RADIANT_PROTO_TOKEN"])
                if "serve" in cmd
                else _DriftCoordinatorSandbox(kw["env"]["RADIANT_PROTO_TOKEN"])
            )
        ),
    )
    monkeypatch.setitem(sys.modules, "modal", fake_modal)

    t0 = time.monotonic()
    out = run_round_entry(
        image_id="im-drift",
        volume_name="vol-drift",
        gpu="T4",
        cpus=2,
        manifest=manifest,
        total_megapixels=1.0,
        order_seed="h3-seed",
        expected_item_count=1,
        passes=3,
    )
    elapsed = time.monotonic() - t0
    assert out.status == "score_drift", out
    assert out.reason_code == R.SCORE_DRIFT
    assert "coordinator" in terminated and terminated.count("miner") == 3
    # Must NOT stall 15s+ per hung miner slot before terminating on confirmed SCORE_DRIFT.
    assert elapsed < 5.0, f"confirmed SCORE_DRIFT stalled {elapsed:.2f}s waiting on hung miners"


def test_modal_runner_captures_late_pre_termination_stream_error_after_all_miner_waits(
    monkeypatch: pytest.MonkeyPatch,
):
    """CodeRabbit PR #73 regression: if slot 0's drain wait times out and slot 0 records a
    genuine pre-termination stream error while waiting on slot 1, the normal (non-drift)
    round must still capture that stream error before terminate() and return infra_failed."""
    import sandbox.modal_runner as mr

    monkeypatch.setattr(mr, "POST_EOF_WAIT_S", 0.05)
    orig_bounded_wait = mr._bounded_wait
    monkeypatch.setattr(mr, "_bounded_wait", lambda sb, _timeout_s: orig_bounded_wait(sb, 5.0))
    drain_done_events: list[threading.Event] = []
    real_threading = mr.threading

    class _TrackingThreading:
        def __getattr__(self, name: str):
            return getattr(real_threading, name)

        def Event(self):
            ev = real_threading.Event()
            drain_done_events.append(ev)
            return ev

    monkeypatch.setattr(mr, "threading", _TrackingThreading())
    manifest = load_manifest_file(FIXTURE_002).pinned
    slot0_trigger_err = threading.Event()
    miner_counter = {"n": 0}

    class _FakeTunnel:
        url = "https://miner-late-err.modal.host"

    class _MinerSandbox:
        def __init__(self, proto: str, idx: int) -> None:
            self._proto = proto
            self._idx = idx
            self.returncode = 0

        @property
        def stdout(self):
            pfx = f"{self._proto} "
            yield pfx + STARTED_MARKER + "\n"
            yield pfx + LOADED_MARKER + "\n"
            if self._idx == 0:
                # Hold open past slot 0's drain_done.wait(0.05), then fail BEFORE terminate().
                slot0_trigger_err.wait(timeout=5.0)
                raise ConnectionError("pre-termination miner stdout stream dropped")
            else:
                yield pfx + RESULT_PREFIX + json.dumps({
                    "status": "completed", "mode": "serve", "observed_gpu": "T4", "infer_s": 0.05,
                }) + "\n"

        def tunnels(self, timeout: float = 30.0):
            return {DEFAULT_INFERENCE_PORT: _FakeTunnel()}

        def wait(self, raise_on_termination: bool = False):
            if self._idx == 1:
                # While runner waits on slot 1, trigger slot 0's pre-termination stream error
                # and wait deterministically for _bg_drain to publish it into drain_state.
                slot0_trigger_err.set()
                assert drain_done_events[0].wait(timeout=5.0), "slot 0 drain did not publish stream error"
            return None

        def terminate(self):
            slot0_trigger_err.set()

    class _CompletedCoordinatorSandbox:
        def __init__(self, proto: str) -> None:
            self._proto = proto
            self.returncode = 0

        @property
        def stdout(self):
            pfx = f"{self._proto} "
            yield pfx + STARTED_MARKER + "\n"
            yield pfx + RESULT_PREFIX + json.dumps({
                "status": "completed",
                "mode": "coordinator",
                "eval_s": 0.1,
                "items": 1,
                "passes": 2,
                "fresh_sandboxes": 2,
                "invariance_max_diff": 0.0,
                "predictions": {"00000000000000000000000000000001": {"tuberculosis": 0.5}},
                "failed_items": 0,
            }) + "\n"

        def wait(self, raise_on_termination: bool = False):
            return None

        def terminate(self):
            return None

    class _FakeImage:
        def pip_install(self, *a, **k):
            return self

        def add_local_python_source(self, *a, **k):
            return self

    def _create_sb(*cmd, **kw):
        proto = kw["env"]["RADIANT_PROTO_TOKEN"]
        if "serve" in cmd:
            idx = miner_counter["n"]
            miner_counter["n"] += 1
            return _MinerSandbox(proto, idx)
        return _CompletedCoordinatorSandbox(proto)

    fake_modal = SimpleNamespace(
        App=SimpleNamespace(lookup=lambda *a, **k: "APP"),
        Image=SimpleNamespace(from_id=lambda iid: f"IMG:{iid}", debian_slim=lambda **k: _FakeImage()),
        Volume=SimpleNamespace(from_name=lambda *a, **k: SimpleNamespace(read_only=lambda: "RO")),
        Sandbox=SimpleNamespace(create=_create_sb),
    )
    monkeypatch.setitem(sys.modules, "modal", fake_modal)

    out = mr.run_round_entry(
        image_id="im-late",
        volume_name="vol-late",
        gpu="T4",
        cpus=2,
        manifest=manifest,
        total_megapixels=1.0,
        order_seed="cr73-seed",
        expected_item_count=1,
        passes=2,
    )
    assert out.status == "infra_failed", out
    assert out.reason_code == R.SANDBOX_FAILED


def test_coordinator_maps_proxy_auth_429_and_health_timeout_to_infra_failed(tmp_path: Path):
    """H-2 regression: Modal tunnel proxy errors (502/503/504), edge 429 (never false SCORE_DRIFT),
    HTTP 401, unreachable /health, and transport drops must map to infra_failed, while HTTP 500 stays EVAL_CRASH."""
    from http.server import BaseHTTPRequestHandler, HTTPServer

    inputs = tmp_path / "inputs"
    inputs.mkdir()
    (inputs / f"{1:032x}.png").write_bytes(encode_uint16_png(np.full((16, 16), 500, dtype=np.uint16)))
    (inputs / f"{2:032x}.png").write_bytes(encode_uint16_png(np.full((16, 16), 900, dtype=np.uint16)))

    def _make_server(post_status: int | None, *, drop_post: bool = False):
        class _H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                return

            def do_GET(self):
                body = b'{"status":"ok","ready":true}'
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or "0")
                if n:
                    self.rfile.read(n)
                if drop_post:
                    self.connection.close()
                    return
                assert post_status is not None
                body = (
                    b'{"predictions":{"tuberculosis":0.42}}'
                    if post_status == 200
                    else json.dumps({"error": f"http_{post_status}"}).encode("utf-8")
                )
                self.send_response(post_status)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        srv = HTTPServer(("127.0.0.1", 0), _H)
        port = int(srv.server_address[1])
        th = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        th.start()
        return srv, port, th

    # 1. Proxy 502/503/504, auth 401, edge 429, and connection drop -> infra_failed (SANDBOX_FAILED).
    for status_code, drop in [(502, False), (503, False), (504, False), (401, False), (429, False), (None, True)]:
        srv, port, th = _make_server(status_code, drop_post=drop)
        try:
            res = drive_inference_round(
                target_url=f"http://127.0.0.1:{port}",
                inputs_dir=inputs,
                expected_labels=("tuberculosis",),
                decimals=3,
                passes=1,
                order_seed="h2-single",
                shutdown_after=False,
            )
            assert res["status"] == "infra_failed", f"status={status_code} drop={drop}: got {res}"
            assert res["reason_code"] == R.SANDBOX_FAILED
        finally:
            srv.shutdown()
            srv.server_close()
            th.join(timeout=2)

    # 2. HTTP 429 on 1 of 3 passes must yield infra_failed, NEVER false SCORE_DRIFT!
    s0, p0, t0 = _make_server(200)
    s1, p1, t1 = _make_server(429)
    s2, p2, t2 = _make_server(200)
    try:
        res_429 = drive_inference_round(
            targets=[
                (f"http://127.0.0.1:{p0}", "tok0"),
                (f"http://127.0.0.1:{p1}", "tok1"),
                (f"http://127.0.0.1:{p2}", "tok2"),
            ],
            inputs_dir=inputs,
            expected_labels=("tuberculosis",),
            decimals=3,
            passes=3,
            order_seed="h2-429-3pass",
            shutdown_after=False,
        )
        assert res_429["status"] == "infra_failed", res_429
        assert res_429["reason_code"] == R.SANDBOX_FAILED
    finally:
        for srv, th in ((s0, t0), (s1, t1), (s2, t2)):
            srv.shutdown()
            srv.server_close()
            th.join(timeout=2)

    # 3. Unreachable tunnel /health timeout -> infra_failed (not LOAD_TIMEOUT).
    res_unreach = drive_inference_round(
        target_url="http://127.0.0.1:1",
        inputs_dir=inputs,
        expected_labels=("tuberculosis",),
        decimals=3,
        passes=1,
        order_seed="h2-health",
        health_timeout_s=1.0,
        shutdown_after=False,
    )
    assert res_unreach["status"] == "infra_failed", res_unreach
    assert res_unreach["reason_code"] == R.SANDBOX_FAILED

    # 4. Real miner HTTP 500 -> still failed / EVAL_CRASH.
    s500, p500, t500 = _make_server(500)
    try:
        res_500 = drive_inference_round(
            target_url=f"http://127.0.0.1:{p500}",
            inputs_dir=inputs,
            expected_labels=("tuberculosis",),
            decimals=3,
            passes=1,
            order_seed="h2-500",
            shutdown_after=False,
        )
        assert res_500["status"] == "failed", res_500
        assert res_500["reason_code"] == R.EVAL_CRASH
    finally:
        s500.shutdown()
        s500.server_close()
        t500.join(timeout=2)


def test_modal_runner_cross_checks_miner_failure_when_coordinator_reports_infra_failed(
    monkeypatch: pytest.MonkeyPatch,
):
    """H-2 regression: when Coordinator reports infra_failed (e.g. tunnel drop), modal_runner keeps
    infra_failed if the miner exited cleanly, but upgrades back to failed if the miner itself crashed."""
    from sandbox.modal_runner import run_round_entry

    manifest = load_manifest_file(FIXTURE_002).pinned

    def _run_case(*, miner_failed: bool, miner_rc: int):
        class _FakeTunnel:
            url = "https://miner-h2.modal.host"

        class _FakeSandbox:
            def __init__(self, *, is_miner: bool, proto: str) -> None:
                self._is_miner = is_miner
                self._proto = proto
                self.returncode = miner_rc if is_miner else 1

            @property
            def stdout(self):
                pfx = f"{self._proto} "
                if self._is_miner:
                    yield pfx + STARTED_MARKER + "\n"
                    yield pfx + LOADED_MARKER + "\n"
                    if miner_failed:
                        yield pfx + RESULT_PREFIX + json.dumps({
                            "status": "failed", "reason_code": R.EVAL_CRASH, "detail": "segfault",
                        }) + "\n"
                    else:
                        yield pfx + RESULT_PREFIX + json.dumps({
                            "status": "completed", "mode": "serve", "observed_gpu": "T4", "infer_s": 0.05,
                        }) + "\n"
                else:
                    yield pfx + STARTED_MARKER + "\n"
                    yield pfx + RESULT_PREFIX + json.dumps({
                        "status": "infra_failed", "reason_code": R.SANDBOX_FAILED, "detail": "HTTP 502",
                    }) + "\n"

            def tunnels(self, timeout: float = 30.0):
                return {DEFAULT_INFERENCE_PORT: _FakeTunnel()}

            def wait(self, raise_on_termination: bool = False):
                return None

            def terminate(self):
                return None

        class _FakeImage:
            def pip_install(self, *a, **k):
                return self

            def add_local_python_source(self, *a, **k):
                return self

        fake_modal = SimpleNamespace(
            App=SimpleNamespace(lookup=lambda *a, **k: "APP"),
            Image=SimpleNamespace(from_id=lambda iid: f"IMG:{iid}", debian_slim=lambda **k: _FakeImage()),
            Volume=SimpleNamespace(from_name=lambda *a, **k: SimpleNamespace(read_only=lambda: "RO")),
            Sandbox=SimpleNamespace(
                create=lambda *cmd, **kw: _FakeSandbox(is_miner="serve" in cmd, proto=kw["env"]["RADIANT_PROTO_TOKEN"])
            ),
        )
        monkeypatch.setitem(sys.modules, "modal", fake_modal)
        return run_round_entry(
            image_id="im-1",
            volume_name="vol-1",
            gpu="T4",
            cpus=2,
            manifest=manifest,
            total_megapixels=1.0,
            order_seed="h2-seed",
            expected_item_count=1,
            passes=1,
        )

    out_infra = _run_case(miner_failed=False, miner_rc=0)
    assert out_infra.status == "infra_failed" and out_infra.reason_code == R.SANDBOX_FAILED

    out_crash_res = _run_case(miner_failed=True, miner_rc=1)
    assert out_crash_res.status == "failed" and out_crash_res.reason_code == R.EVAL_CRASH

    out_crash_rc = _run_case(miner_failed=False, miner_rc=137)
    assert out_crash_rc.status == "failed" and out_crash_rc.reason_code == R.EVAL_CRASH


def test_coordinator_shutdown_failure_sets_failure_phase_and_runner_preserves_infra_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """CodeRabbit PR #72 regression:
    1) Coordinator marks /shutdown delivery failures with failure_phase='shutdown'.
    2) modal_runner does NOT upgrade a post-inference shutdown outage to failed/EVAL_TIMEOUT
       even if the miner harness watchdog later expires and exits nonzero.
    3) When inference itself hits a transport error across multiple passes, a slot with
       exit_code=None does not hide another slot's known nonzero crash exit (e.g. [None, 137, 0]).
    """
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from sandbox.modal_runner import run_round_entry

    # 1) Verify run_coordinator emits failure_phase='shutdown' when /shutdown fails after inference.
    inputs = tmp_path / "inputs_shutdown"
    _make_png_inputs(inputs, count=1)

    class _FailShutdownHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            pass

        def do_GET(self):
            body = b'{"status":"ok"}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            if length:
                self.rfile.read(length)
            if self.path == "/shutdown":
                body = b"bad gateway"
                self.send_response(502)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            body = json.dumps({"predictions": {"tuberculosis": 0.25}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _FailShutdownHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        res = drive_inference_round(
            target_url=f"http://127.0.0.1:{port}",
            inputs_dir=inputs,
            expected_labels=("tuberculosis",),
            decimals=6,
            passes=1,
            order_seed="shutdown-seed",
            eval_timeout_s=10.0,
            shutdown_after=True,
        )
        assert res["status"] == "infra_failed", res
        assert res["reason_code"] == R.SANDBOX_FAILED
        assert res.get("failure_phase") == "shutdown", res
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=2)

    # 2) Verify modal_runner preserves infra_failed on shutdown failure even if watchdog emits EVAL_TIMEOUT,
    #    and catches a nonzero crash in slot 1 even when slot 0's exit_code is None.
    manifest = load_manifest_file(FIXTURE_002).pinned

    def _run_multi(*, coord_payload: dict, slot_rcs: list[int | None], slot_failed: list[bool]):
        class _FakeTunnel:
            url = "https://miner-cr72.modal.host"

        class _FakeSandbox:
            def __init__(self, *, is_miner: bool, proto: str, pass_idx: int = 0) -> None:
                self._is_miner = is_miner
                self._proto = proto
                if is_miner:
                    self._rc = slot_rcs[pass_idx]
                    self._failed = slot_failed[pass_idx]
                else:
                    self._rc = 1
                    self._failed = False
                self.returncode = self._rc

            @property
            def stdout(self):
                pfx = f"{self._proto} "
                if self._is_miner:
                    yield pfx + STARTED_MARKER + "\n"
                    yield pfx + LOADED_MARKER + "\n"
                    if self._failed:
                        yield pfx + RESULT_PREFIX + json.dumps({
                            "status": "failed", "reason_code": R.EVAL_TIMEOUT, "detail": "watchdog",
                        }) + "\n"
                    else:
                        yield pfx + RESULT_PREFIX + json.dumps({
                            "status": "completed", "mode": "serve", "observed_gpu": "T4", "infer_s": 0.05,
                        }) + "\n"
                else:
                    yield pfx + STARTED_MARKER + "\n"
                    yield pfx + RESULT_PREFIX + json.dumps(coord_payload) + "\n"

            def tunnels(self, timeout: float = 30.0):
                return {DEFAULT_INFERENCE_PORT: _FakeTunnel()}

            def wait(self, raise_on_termination: bool = False):
                return None

            def terminate(self):
                return None

        class _FakeImage:
            def pip_install(self, *a, **k):
                return self

            def add_local_python_source(self, *a, **k):
                return self

        fake_modal = SimpleNamespace(
            App=SimpleNamespace(lookup=lambda *a, **k: "APP"),
            Image=SimpleNamespace(from_id=lambda iid: f"IMG:{iid}", debian_slim=lambda **k: _FakeImage()),
            Volume=SimpleNamespace(from_name=lambda *a, **k: SimpleNamespace(read_only=lambda: "RO")),
            Sandbox=SimpleNamespace(
                create=lambda *cmd, **kw: _FakeSandbox(
                    is_miner="serve" in cmd,
                    proto=kw["env"]["RADIANT_PROTO_TOKEN"],
                    pass_idx=(int(kw["tags"]["pass"]) - 1) if "serve" in cmd else 0,
                )
            ),
        )
        monkeypatch.setitem(sys.modules, "modal", fake_modal)
        return run_round_entry(
            image_id="im-1",
            volume_name="vol-1",
            gpu="T4",
            cpus=2,
            manifest=manifest,
            total_megapixels=1.0,
            order_seed="cr72-seed",
            expected_item_count=1,
            passes=len(slot_rcs),
        )

    # Shutdown failure + miner watchdog timeout -> MUST stay infra_failed!
    out_shutdown = _run_multi(
        coord_payload={
            "status": "infra_failed",
            "reason_code": R.SANDBOX_FAILED,
            "failure_phase": "shutdown",
            "detail": "failed to shut down miner inference server cleanly: HTTP 502",
        },
        slot_rcs=[1],
        slot_failed=[True],
    )
    assert out_shutdown.status == "infra_failed", out_shutdown
    assert out_shutdown.reason_code == R.SANDBOX_FAILED

    # Inference transport failure + slot exit codes [None, 137, 0] -> MUST detect crash 137 -> failed/EVAL_CRASH!
    out_mixed_rc = _run_multi(
        coord_payload={
            "status": "infra_failed",
            "reason_code": R.SANDBOX_FAILED,
            "detail": "HTTP 502",
        },
        slot_rcs=[None, 137, 0],
        slot_failed=[False, False, False],
    )
    assert out_mixed_rc.status == "failed", out_mixed_rc
    assert out_mixed_rc.reason_code == R.EVAL_CRASH

    # 3) Inference outage (HTTP 502) that ALSO blocks /shutdown:
    #    - Coordinator must attach shutdown_failed=True onto the infra_failed terminal result.
    #    - Runner must keep infra_failed when the miner only emits watchdog EVAL_TIMEOUT (rc=1),
    #      while STILL catching an independent miner crash (e.g. OOM rc=137 on another slot).
    class _FailInferAndShutdownHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            pass

        def do_GET(self):
            body = b'{"status":"ok"}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            if length:
                self.rfile.read(length)
            body = b"bad gateway"
            self.send_response(502)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv2 = ThreadingHTTPServer(("127.0.0.1", 0), _FailInferAndShutdownHandler)
    port2 = srv2.server_address[1]
    t2 = threading.Thread(target=srv2.serve_forever, daemon=True)
    t2.start()
    try:
        res_both = drive_inference_round(
            target_url=f"http://127.0.0.1:{port2}",
            inputs_dir=inputs,
            expected_labels=("tuberculosis",),
            decimals=6,
            passes=1,
            order_seed="infer-and-shutdown-seed",
            eval_timeout_s=10.0,
            shutdown_after=True,
        )
        assert res_both["status"] == "infra_failed", res_both
        assert res_both["reason_code"] == R.SANDBOX_FAILED
        assert res_both.get("shutdown_failed") is True, res_both
        assert res_both.get("shutdown_failed_passes") == [0], res_both
    finally:
        srv2.shutdown()
        srv2.server_close()
        t2.join(timeout=2)

    out_infer_plus_shutdown_timeout = _run_multi(
        coord_payload={
            "status": "infra_failed",
            "reason_code": R.SANDBOX_FAILED,
            "shutdown_failed": True,
            "shutdown_failed_passes": [0],
            "detail": "HTTP 502",
        },
        slot_rcs=[1],
        slot_failed=[True],
    )
    assert out_infer_plus_shutdown_timeout.status == "infra_failed", out_infer_plus_shutdown_timeout
    assert out_infer_plus_shutdown_timeout.reason_code == R.SANDBOX_FAILED

    out_infer_plus_shutdown_independent_oom = _run_multi(
        coord_payload={
            "status": "infra_failed",
            "reason_code": R.SANDBOX_FAILED,
            "shutdown_failed": True,
            "shutdown_failed_passes": [0, 1],
            "detail": "HTTP 502",
        },
        slot_rcs=[1, 137],
        slot_failed=[True, False],
    )
    assert out_infer_plus_shutdown_independent_oom.status == "failed", out_infer_plus_shutdown_independent_oom
    assert out_infer_plus_shutdown_independent_oom.reason_code == R.EVAL_CRASH

    # 4) Per-pass provenance: pass 0's /shutdown succeeded (only pass 1 failed shutdown) ->
    #    pass 0's EVAL_TIMEOUT must NOT be excused by pass 1's shutdown failure!
    out_other_pass_timeout = _run_multi(
        coord_payload={
            "status": "infra_failed",
            "reason_code": R.SANDBOX_FAILED,
            "shutdown_failed": True,
            "shutdown_failed_passes": [1],
            "detail": "HTTP 502",
        },
        slot_rcs=[1, 0],
        slot_failed=[True, False],
    )
    assert out_other_pass_timeout.status == "failed", out_other_pass_timeout
    assert out_other_pass_timeout.reason_code == R.EVAL_TIMEOUT


def test_modal_runner_refreshes_late_watchdog_result_and_penalizes_active_request_timeout(
    monkeypatch: pytest.MonkeyPatch,
):
    """CodeRabbit PR #72 regression:
    1) If an idle miner's watchdog emits failed/EVAL_TIMEOUT (watchdog_idle=True) and exits 1
       DURING _bounded_wait (after the initial drain_done.wait timed out), modal_runner refreshes
       the drained lines after _bounded_wait and preserves infra_failed instead of misclassifying
       exit 1 as failed/EVAL_CRASH.
    2) If the watchdog fired while an inference request was actively running (watchdog_idle=False),
       modal_runner still penalizes the miner as failed/EVAL_TIMEOUT even when shutdown_failed=True.
    """
    import sandbox.modal_runner as mr

    manifest = load_manifest_file(FIXTURE_002).pinned

    def _run_late_watchdog(*, watchdog_idle: bool):
        emit_watchdog = threading.Event()
        monkeypatch.setattr(mr, "POST_EOF_WAIT_S", 0.25)
        orig_bounded_wait = mr._bounded_wait
        monkeypatch.setattr(mr, "_bounded_wait", lambda sb, _timeout_s: orig_bounded_wait(sb, 5.0))

        class _FakeTunnel:
            url = "https://miner-late-wd.modal.host"

        class _LateWatchdogMiner:
            def __init__(self, proto: str) -> None:
                self._proto = proto
                self.returncode = 1

            @property
            def stdout(self):
                pfx = f"{self._proto} "
                yield pfx + STARTED_MARKER + "\n"
                yield pfx + LOADED_MARKER + "\n"
                # Hold open past initial drain_done.wait(0.05), then emit during _bounded_wait().
                emit_watchdog.wait(timeout=5.0)
                yield pfx + RESULT_PREFIX + json.dumps({
                    "status": "failed",
                    "reason_code": R.EVAL_TIMEOUT,
                    "watchdog_idle": watchdog_idle,
                    "detail": "serve evaluation exceeded timeout",
                }) + "\n"

            def tunnels(self, timeout: float = 30.0):
                return {DEFAULT_INFERENCE_PORT: _FakeTunnel()}

            def wait(self, raise_on_termination: bool = False):
                emit_watchdog.set()
                return None

            def terminate(self):
                emit_watchdog.set()

        class _InfraCoord:
            def __init__(self, proto: str) -> None:
                self._proto = proto
                self.returncode = 1

            @property
            def stdout(self):
                pfx = f"{self._proto} "
                yield pfx + STARTED_MARKER + "\n"
                yield pfx + RESULT_PREFIX + json.dumps({
                    "status": "infra_failed",
                    "reason_code": R.SANDBOX_FAILED,
                    "shutdown_failed": True,
                    "shutdown_failed_passes": [0],
                    "detail": "HTTP 502",
                }) + "\n"

            def wait(self, raise_on_termination: bool = False):
                return None

            def terminate(self):
                return None

        class _FakeImage:
            def pip_install(self, *a, **k):
                return self

            def add_local_python_source(self, *a, **k):
                return self

        fake_modal = SimpleNamespace(
            App=SimpleNamespace(lookup=lambda *a, **k: "APP"),
            Image=SimpleNamespace(from_id=lambda iid: f"IMG:{iid}", debian_slim=lambda **k: _FakeImage()),
            Volume=SimpleNamespace(from_name=lambda *a, **k: SimpleNamespace(read_only=lambda: "RO")),
            Sandbox=SimpleNamespace(
                create=lambda *cmd, **kw: (
                    _LateWatchdogMiner(kw["env"]["RADIANT_PROTO_TOKEN"])
                    if "serve" in cmd
                    else _InfraCoord(kw["env"]["RADIANT_PROTO_TOKEN"])
                )
            ),
        )
        monkeypatch.setitem(sys.modules, "modal", fake_modal)
        return mr.run_round_entry(
            image_id="im-wd",
            volume_name="vol-wd",
            gpu="T4",
            cpus=2,
            manifest=manifest,
            total_megapixels=1.0,
            order_seed="late-wd-seed",
            expected_item_count=1,
            passes=1,
        )

    out_idle = _run_late_watchdog(watchdog_idle=True)
    assert out_idle.status == "infra_failed", out_idle
    assert out_idle.reason_code == R.SANDBOX_FAILED

    out_active = _run_late_watchdog(watchdog_idle=False)
    assert out_active.status == "failed", out_active
    assert out_active.reason_code == R.EVAL_TIMEOUT


def test_coordinator_h1_catches_micro_amplitude_online_drift_and_allows_benign_ulp_jitter(tmp_path: Path):
    """H-1 regression:
    1) Micro-amplitude online z-score miner compressing outputs into [0.195, 0.205]
       (raw drift <= 0.008 < 0.01) is caught by span-normalized & threshold-flip checks.
    2) Honest well-calibrated model with benign 1-ULP (0.001) jitter on 1 boundary study
       still completes cleanly with zero false positives.
    """
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from radiant_sdk.png_codec import decode_png_b64_uint16

    inputs = tmp_path / "inputs_h1"
    inputs.mkdir()
    for i in range(20):
        arr = np.full((16, 16), 200 + i * 180, dtype=np.uint16)
        (inputs / f"{i + 1:032x}.png").write_bytes(encode_uint16_png(arr))

    def _run_three_servers(make_pred_fn, *, shutdown_status: int = 200):
        srvs = []
        targets = []
        for pass_idx in range(3):
            state = {"seen": []}

            def _make_handler(p_idx: int, st: dict):
                class _H(BaseHTTPRequestHandler):
                    def log_message(self, fmt, *a):
                        pass

                    def do_GET(self):
                        body = b'{"status":"ok"}'
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)

                    def do_POST(self):
                        n = int(self.headers.get("Content-Length", "0"))
                        raw = self.rfile.read(n) if n else b"{}"
                        if self.path == "/shutdown":
                            body = b'{"status":"shutting_down"}' if shutdown_status == 200 else b"unavailable"
                            self.send_response(shutdown_status)
                            self.send_header("Content-Type", "application/json")
                            self.send_header("Content-Length", str(len(body)))
                            self.end_headers()
                            self.wfile.write(body)
                            return
                        pl = json.loads(raw.decode("utf-8"))
                        mean_val = float(decode_png_b64_uint16(pl["image_base64"]).mean())
                        val = make_pred_fn(p_idx, st, mean_val)
                        body = json.dumps({"predictions": {"tuberculosis": val}}).encode("utf-8")
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)

                return _H

            srv = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(pass_idx, state))
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            srvs.append((srv, th))
            targets.append((f"http://127.0.0.1:{srv.server_address[1]}", "tok"))
        try:
            return drive_inference_round(
                targets=targets,
                inputs_dir=inputs,
                expected_labels=("tuberculosis",),
                decimals=3,
                order_seed="h1-test-seed",
                passes=3,
                decision_threshold=0.20,
                shutdown_after=True,
            )
        finally:
            for srv, th in srvs:
                srv.shutdown()
                srv.server_close()
                th.join(timeout=2)

    # 1) Adversarial micro-amplitude online z-score in [0.196, 0.204] -> raw diff <= 0.008 < 0.01!
    def _online_micro_zscore(_p_idx: int, st: dict, mean_val: float) -> float:
        st["seen"].append(mean_val)
        mu = float(np.mean(st["seen"]))
        sd = float(np.std(st["seen"])) + 1.0
        z = max(-2.0, min(2.0, (mean_val - mu) / sd))
        return round(0.200 + 0.002 * z, 3)

    res_attack = _run_three_servers(_online_micro_zscore)
    assert res_attack["status"] == "score_drift", res_attack
    assert res_attack["reason_code"] == R.SCORE_DRIFT

    # 2) Honest calibrated model with wide dynamic range + several genuine 1-ULP (0.001)
    #    boundary crossings (0.199 -> 0.200 on 6/20 studies > 5%) must NOT false-positive.
    def _honest_with_six_ulp_crossings(p_idx: int, _st: dict, mean_val: float) -> float:
        idx = int(round((mean_val - 200.0) / 180.0))
        if 2 <= idx <= 7:
            return 0.199 if p_idx == 0 else 0.200
        return round(min(0.95, max(0.02, mean_val / 4000.0)), 3)

    res_honest = _run_three_servers(_honest_with_six_ulp_crossings)
    assert res_honest["status"] == "completed", res_honest

    # 3) Constant pass-0 baseline (span == 0.0) drifting by 0.005 away from threshold -> score_drift.
    def _constant_p0_drifting_later(p_idx: int, _st: dict, _mean_val: float) -> float:
        return 0.500 if p_idx == 0 else 0.505

    res_zero_span = _run_three_servers(_constant_p0_drifting_later)
    assert res_zero_span["status"] == "score_drift", res_zero_span
    assert res_zero_span["reason_code"] == R.SCORE_DRIFT
    assert "ratio=inf" in res_zero_span["detail"]

    # 4) Relative/threshold drift takes precedence over a subsequent /shutdown HTTP 503 failure.
    res_drift_with_503 = _run_three_servers(_online_micro_zscore, shutdown_status=503)
    assert res_drift_with_503["status"] == "score_drift", res_drift_with_503
    assert res_drift_with_503["reason_code"] == R.SCORE_DRIFT


def test_coordinator_m3_skips_post_abort_shutdown_retries(tmp_path: Path):
    """M-3 regression: once abort_event is set (e.g. HTTP 500 or proxy 502), /shutdown attempts
    at most 1 fast best-effort call without the 3-attempt retry/backoff loop."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    inputs = tmp_path / "inputs_m3"
    _make_png_inputs(inputs, count=1)
    shutdown_calls = {"n": 0}

    class _AbortAndFailShutdown(BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            pass

        def do_GET(self):
            body = b'{"status":"ok"}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            if n:
                self.rfile.read(n)
            if self.path == "/shutdown":
                shutdown_calls["n"] += 1
            body = b"error"
            self.send_response(502)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _AbortAndFailShutdown)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        res = drive_inference_round(
            target_url=f"http://127.0.0.1:{srv.server_address[1]}",
            inputs_dir=inputs,
            expected_labels=("tuberculosis",),
            decimals=3,
            passes=1,
            order_seed="m3-seed",
            shutdown_after=True,
        )
        assert res["status"] == "infra_failed"
        assert res.get("shutdown_failed") is True
        assert shutdown_calls["n"] == 1, f"expected 1 fast post-abort /shutdown attempt, got {shutdown_calls['n']}"
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=2)


def test_png_codec_converts_corrupt_zlib_stream_to_value_error():
    """M-4 regression: valid-CRC IDAT containing corrupt zlib bytes raises ValueError, never raw zlib.error."""
    import struct
    from radiant_sdk.png_codec import PNG_SIGNATURE, _png_chunk, decode_png_uint16

    ihdr = struct.pack(">IIBBBBB", 4, 4, 16, 0, 0, 0, 0)
    corrupt_png = (
        PNG_SIGNATURE
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", b"\x78\x9c\xff\xff\xff\xffcorrupt")
        + _png_chunk(b"IEND", b"")
    )
    with pytest.raises(ValueError, match="corrupt PNG zlib stream"):
        decode_png_uint16(corrupt_png)


def test_ipc_reader_enforces_size_cap_and_predict_kills_worker_on_timeout(tmp_path):
    """M-5 regression: _IpcReader rejects oversized worker IPC lines without OOM, and
    _eval_predict_via_worker kills a hung worker process immediately on TimeoutError."""
    from radiant_sdk.harness import _IpcReader, _WorkerFatalError, _eval_predict_via_worker

    r_fd, w_fd = os.pipe()
    try:
        reader = _IpcReader(r_fd, max_bytes=2048)
        os.write(w_fd, b"x" * 4096)
        with pytest.raises(ValueError, match="exceeded 2048 bytes"):
            reader.recv(time.monotonic() + 2.0)
    finally:
        os.close(r_fd)
        os.close(w_fd)

    # Spawn a dummy sleeping subprocess and verify _eval_predict_via_worker kills it on timeout.
    req_r, req_w = os.pipe()
    res_r, res_w = os.pipe()
    proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        pass_fds=(req_r, res_w),
        start_new_session=True,
    )
    os.close(req_r)
    os.close(res_w)
    npy_path = tmp_path / "x.npy"
    np.save(npy_path, np.zeros((4, 4), dtype=np.uint16), allow_pickle=False)
    try:
        with pytest.raises(_WorkerFatalError) as exc_info:
            _eval_predict_via_worker(
                proc,
                req_w,
                _IpcReader(res_r),
                npy_path,
                ("tuberculosis",),
                3,
                timeout=0.1,
                freeze=False,
            )
        assert exc_info.value.code == R.EVAL_TIMEOUT
        assert proc.poll() is not None, "worker process was not killed immediately on IPC timeout"
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=2)
        os.close(req_w)
        os.close(res_r)


def test_pre_started_marker_netns_probe_exits_2_before_started_marker(tmp_path, monkeypatch):
    """M-2 regression: when Linux --check-isolation netns probe fails (for both serve and qualify),
    harness aborts with exit code 2 BEFORE STARTED_MARKER so infra is blamed instead of IMPORT_FAILED."""
    import radiant_sdk.harness as h

    monkeypatch.setattr(h.sys, "platform", "linux")
    monkeypatch.setattr(h, "_device_info", lambda _dev: ("cpu", None))
    monkeypatch.setattr(h, "_unprivileged_worker_ids", lambda: None)
    monkeypatch.setattr(
        h, "_probe_worker_netns_available", lambda **_kw: (False, "unshare EPERM")
    )
    emitted: list[str] = []
    monkeypatch.setattr(h, "_proto_write", lambda line: emitted.append(line))

    class _Exited(BaseException):
        def __init__(self, code: int) -> None:
            self.code = code

    monkeypatch.setattr(h.os, "_exit", lambda code: (_ for _ in ()).throw(_Exited(code)))

    for mode in ("serve", "qualify"):
        emitted.clear()
        args = SimpleNamespace(
            solution=str(tmp_path),
            weights=str(tmp_path),
            labels="tuberculosis",
            device="cpu",
            mode=mode,
            check_isolation=True,
            load_timeout=10.0,
            worker_python="",
        )
        with pytest.raises(_Exited) as exc_info:
            h._spawn_and_load(args)
        assert exc_info.value.code == 2
        assert emitted == [], f"mode={mode} emitted {emitted} before netns probe failed!"


def test_pr76_coderabbit_hardening_regressions(tmp_path, monkeypatch):
    """Regressions for all PR #76 CodeRabbit findings:
    - truncated zlib stream missing EOF/Adler-32 trailer -> ValueError
    - netns probe disables site hooks via -S
    - _IpcReader.recv(None) persistent wait & --persistent in spawn_serving_worker
    - _harden_parent_process runs on non-root spawn_serving_worker
    - _paths_accessible_by_uid detects 0700 private ancestors without chmodding them
    - _strip_auth_token_from_argv & --auth-token-file & private 0700/0600 staging permissions
    - _finish_worker sweeps worker process group on clean exit
    """
    import stat
    import struct
    import zlib
    from radiant_sdk import cli
    import radiant_sdk.harness as h
    from radiant_sdk.png_codec import PNG_SIGNATURE, decode_png_uint16

    # 1. Truncated zlib stream missing its 4-byte Adler-32 trailer (decomp.eof is False) -> ValueError.
    def _png_chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", 4, 4, 16, 0, 0, 0, 0)
    raw_scanlines = b"".join(b"\x00" + b"\x00\x01" * 4 for _ in range(4))
    z_full = zlib.compress(raw_scanlines)
    z_no_trailer = z_full[:-4]
    truncated_png = (
        PNG_SIGNATURE
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", z_no_trailer)
        + _png_chunk(b"IEND", b"")
    )
    with pytest.raises(ValueError, match="truncated PNG zlib stream"):
        decode_png_uint16(truncated_png)

    # 2. _probe_worker_netns_available runs python with -P -S so miner .pth hooks never run.
    seen_probe_cmd: list[list[str]] = []

    def _fake_run(cmd, **kw):
        seen_probe_cmd.append(list(cmd))
        return SimpleNamespace(returncode=0, stderr=b"")

    monkeypatch.setattr(h.sys, "platform", "linux")
    monkeypatch.setattr(h.subprocess, "run", _fake_run)
    ok, err = h._probe_worker_netns_available(worker_python="/opt/py", unpriv=None)
    assert ok and err == ""
    assert seen_probe_cmd == [["/opt/py", "-P", "-S", "-c", "pass"]]
    monkeypatch.undo()

    # 3. _IpcReader.recv(None) supports persistent blocking wait without idle timeout.
    r_fd, w_fd = os.pipe()
    try:
        reader = h._IpcReader(r_fd)
        h._ipc_send(w_fd, {"event": "pong"})
        assert reader.recv(None) == {"event": "pong"}
    finally:
        os.close(r_fd)
        os.close(w_fd)

    # 4. _paths_accessible_by_uid detects 0700 private ancestor without modifying it.
    private_dir = tmp_path / "private_home"
    private_dir.mkdir(mode=0o700)
    os.chmod(private_dir, 0o700)
    nested = private_dir / "model"
    nested.mkdir()
    ok_acc, blocked = h._paths_accessible_by_uid((nested,), uid=65534, gid=65534)
    assert not ok_acc
    assert Path(blocked) == private_dir.resolve()
    assert stat.S_IMODE(os.stat(private_dir).st_mode) == 0o700

    # 5. _strip_auth_token_from_argv strips both --auth-token VAL and --auth-token=VAL.
    assert cli._strip_auth_token_from_argv(
        ["serve", "/sol", "--auth-token", "s3cr3t", "--port", "9000"]
    ) == ["serve", "/sol", "--port", "9000"]
    assert cli._strip_auth_token_from_argv(
        ["serve", "--auth-token=s3cr3t", "/sol"]
    ) == ["serve", "/sol"]

    # 6. spawn_serving_worker hardens parent on non-root path & passes --persistent,
    #    and cmd_serve supports --auth-token-file + keeps staging dir/files private (0700/0600).
    sol = tmp_path / "sol"
    sol.mkdir()
    weights = tmp_path / "weights"
    weights.mkdir()
    token_file = tmp_path / "token.txt"
    token_file.write_text("file-bearer-token\n", encoding="utf-8")
    (sol / "model.py").write_text(
        "import os, stat\n"
        "from radiant_sdk.models.v1 import ChestXRayClassifier\n"
        "class M(ChestXRayClassifier):\n"
        "    def load_model(self, weights_dir, device): pass\n"
        "    def load_model_checkpoint(self, path): pass\n"
        "    def predict(self, image): return 0.25\n"
        "    def map_to_labels(self, raw): return {'tuberculosis': float(raw)}\n"
    )
    harden_calls: list[bool] = []
    real_harden = h._harden_parent_process
    monkeypatch.setattr(h, "_harden_parent_process", lambda: (harden_calls.append(True), real_harden()))
    monkeypatch.setattr(h, "_unprivileged_worker_ids", lambda: None)

    captured_modes: dict[str, int] = {}
    real_eval_predict = h._eval_predict_via_worker

    def _spy_eval_predict(proc, req_w, reader, path, *a, **kw):
        captured_modes["dir"] = stat.S_IMODE(os.stat(path.parent).st_mode)
        captured_modes["file"] = stat.S_IMODE(os.stat(path).st_mode)
        return real_eval_predict(proc, req_w, reader, path, *a, **kw)

    monkeypatch.setattr(h, "_eval_predict_via_worker", _spy_eval_predict)
    captured_srv: dict[str, Any] = {}
    img_b64 = encode_uint16_png_b64(np.full((16, 16), 100, dtype=np.uint16))

    class _FakeServer:
        def serve_forever(self):
            captured_srv["resp"] = captured_srv["infer_fn"]({"image_base64": img_b64})

        def server_close(self):
            pass

    def _fake_create_server(*, infer_fn, labels, host, port, auth_token, **kw):
        captured_srv["infer_fn"] = infer_fn
        captured_srv["auth_token"] = auth_token
        return _FakeServer()

    monkeypatch.setattr("radiant_sdk.models.v1.create_inference_http_server", _fake_create_server)
    rc = cli.main([
        "serve",
        str(sol),
        "--weights", str(weights),
        "--labels", "tuberculosis",
        "--device", "cpu",
        "--auth-token-file", str(token_file),
    ])
    assert rc == 0
    assert harden_calls, "_harden_parent_process must run on non-root serving path"
    assert captured_srv["auth_token"] == "file-bearer-token"
    assert captured_srv["resp"] == {"predictions": {"tuberculosis": 0.25}, "labels": ["tuberculosis"]}
    assert captured_modes["dir"] == 0o700
    assert captured_modes["file"] == 0o600

    # 7. _finish_worker calls _kill_worker on clean exit so helpers in worker's pgrp are swept.
    killed: list[Any] = []
    monkeypatch.setattr(h, "_kill_worker", lambda p: killed.append(p))
    req_r, req_w = os.pipe()
    res_r, res_w = os.pipe()
    try:
        # Start a tiny process that reads exit command, replies exiting, and exits 0.
        child_code = (
            "import json, os, sys; "
            "r, w = int(sys.argv[1]), int(sys.argv[2]); "
            "msg = json.loads(os.read(r, 4096).decode()); "
            "os.write(w, (json.dumps({'event': 'exiting', 'nonce': msg['nonce']}) + '\\n').encode())"
        )
        p = subprocess.Popen(
            [sys.executable, "-c", child_code, str(req_r), str(res_w)],
            pass_fds=(req_r, res_w),
            start_new_session=True,
        )
        os.close(req_r)
        os.close(res_w)
        h._finish_worker(p, req_w, res_r, h._IpcReader(res_r))
        assert killed == [p], "_finish_worker must sweep worker process group on clean exit"
    finally:
        for fd in (req_w, res_r):
            try:
                os.close(fd)
            except OSError:
                pass


def test_coordinator_catches_1ulp_causal_threshold_calibration_and_allows_single_bidir_jitter(tmp_path: Path):
    """P0/HIGH-1 regression: tightening bidir_limit to THRESHOLD_FLIP_MIN_COUNT (2) closes
    1-ULP (0.199 <-> 0.200) causal online threshold calibration on 100-study well-spread
    rounds while still tolerating a single benign 1-ULP opposing jitter (1 up, 1 down)
    and monotonic pass-global hardware bias (bidir == 0).
    """
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from radiant_sdk.png_codec import decode_png_b64_uint16

    inputs = tmp_path / "inputs_1ulp"
    inputs.mkdir()
    for i in range(100):
        arr = np.full((8, 8), i + 1, dtype=np.uint16)
        (inputs / f"{i + 1:032x}.png").write_bytes(encode_uint16_png(arr))

    def _run_three(make_pred_fn):
        srvs = []
        targets = []
        for pass_idx in range(3):
            state = {"count": 0}

            def _make_handler(p_idx: int, st: dict):
                class _H(BaseHTTPRequestHandler):
                    def log_message(self, fmt, *a):
                        pass

                    def do_GET(self):
                        body = b'{"status":"ok"}'
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)

                    def do_POST(self):
                        n = int(self.headers.get("Content-Length", "0"))
                        raw = self.rfile.read(n) if n else b"{}"
                        if self.path == "/shutdown":
                            body = b'{"status":"shutting_down"}'
                            self.send_response(200)
                            self.send_header("Content-Type", "application/json")
                            self.send_header("Content-Length", str(len(body)))
                            self.end_headers()
                            self.wfile.write(body)
                            return
                        pl = json.loads(raw.decode("utf-8"))
                        idx = int(decode_png_b64_uint16(pl["image_base64"])[0, 0]) - 1
                        val = make_pred_fn(p_idx, st, idx)
                        body = json.dumps({"predictions": {"tuberculosis": val}}).encode("utf-8")
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)

                return _H

            srv = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(pass_idx, state))
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            srvs.append((srv, th))
            targets.append((f"http://127.0.0.1:{srv.server_address[1]}", "tok"))
        try:
            return drive_inference_round(
                targets=targets,
                inputs_dir=inputs,
                expected_labels=("tuberculosis",),
                decimals=3,
                order_seed="p0-1ulp-bidir-seed",
                passes=3,
                decision_threshold=0.20,
                shutdown_after=True,
            )
        finally:
            for srv, th in srvs:
                srv.shutdown()
                srv.server_close()
                th.join(timeout=2)

    # 1) Adversarial 1-ULP causal threshold shift on 16 borderline studies (well-spread overall):
    #    outputs 0.199 early in the pass and 0.200 after seeing >35 studies. Previously slipped
    #    under bidir_limit=5 on 100 studies; now caught by bidir_limit=2.
    def _causal_1ulp(_p_idx: int, st: dict, idx: int) -> float:
        st["count"] += 1
        if 40 <= idx < 56:
            return 0.200 if st["count"] > 35 else 0.199
        return round(0.02 + 0.90 * (idx / 99.0), 3)

    res_attack = _run_three(_causal_1ulp)
    assert res_attack["status"] == "score_drift", res_attack
    assert res_attack["reason_code"] == R.SCORE_DRIFT
    assert "bidir_flips=" in res_attack["detail"]

    # 2) Benign single opposing 1-ULP boundary jitter (1 up, 1 down -> bidir == 1 < 2) completes cleanly.
    def _benign_single_bidir(p_idx: int, _st: dict, idx: int) -> float:
        if idx == 40:
            return 0.199 if p_idx == 0 else 0.200
        if idx == 41:
            return 0.200 if p_idx == 0 else 0.199
        return round(0.02 + 0.90 * (idx / 99.0), 3)

    res_benign = _run_three(_benign_single_bidir)
    assert res_benign["status"] == "completed", res_benign






