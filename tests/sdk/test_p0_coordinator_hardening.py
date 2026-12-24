"""Regression tests for P0 Coordinator anti-drift, slowloris, fault attribution, and image pinning."""

from __future__ import annotations

import http.server
import json
import socket
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import sandbox.modal_runner as mr
from campaign.manifest import load_manifest_file
from radiant_sdk import coordinator as coord, reasons as R
from radiant_sdk.harness import LOADED_MARKER, RESULT_PREFIX, STARTED_MARKER
from radiant_sdk.models.v1 import DEFAULT_INFERENCE_PORT
from radiant_sdk.png_codec import encode_uint16_png

FIXTURE_002 = Path(__file__).resolve().parents[2] / "campaign" / "fixtures" / "testnet-cxr-002.json"


def _write_png_inputs(tmp_path: Path, n: int) -> list[str]:
    """Create ``n`` distinct 16-bit grayscale <32hex>.png studies whose pixel [0,0] encodes index."""
    inputs = tmp_path / "inputs"
    inputs.mkdir(exist_ok=True)
    tokens: list[str] = []
    for i in range(n):
        tok = f"{i:032x}"
        arr = np.full((8, 8), i + 1, dtype=np.uint16)
        (inputs / f"{tok}.png").write_bytes(encode_uint16_png(arr))
        tokens.append(tok)
    return tokens


def _serve_custom_passes(pass_fn_list):
    """Spin up local HTTP /health + /inference + /shutdown servers (one per pass) and return (targets, close_fn)."""
    servers = []
    threads = []
    targets: list[tuple[str, str]] = []

    for pass_idx, fn in enumerate(pass_fn_list):
        seen_count = {"n": 0}

        class _Handler(http.server.BaseHTTPRequestHandler):
            _fn = staticmethod(fn)
            _pidx = pass_idx
            _cnt = seen_count

            def log_message(self, *_a):
                pass

            def do_GET(self):
                if self.path == "/health":
                    body = b'{"status":"ok"}'
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                if self.path == "/shutdown":
                    body = b'{"status":"shutting_down"}'
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if self.path == "/inference":
                    payload = json.loads(raw.decode("utf-8"))
                    import base64
                    from radiant_sdk.png_codec import decode_png_b64_uint16

                    pix = decode_png_b64_uint16(payload["image_base64"])
                    study_idx = int(pix[0, 0]) - 1
                    pos = self._cnt["n"]
                    self._cnt["n"] += 1
                    pred = self._fn(self._pidx, study_idx, pos)
                    body = json.dumps({"predictions": pred}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        th.start()
        servers.append(srv)
        threads.append(th)
        targets.append((f"http://127.0.0.1:{port}", ""))

    def _close():
        for srv in servers:
            srv.shutdown()
            srv.server_close()

    return targets, _close


def test_p0_3_catches_anchored_1ulp_threshold_flip_bypass(tmp_path: Path) -> None:
    """Bypass 1: 2 extreme anchors (0.0, 1.0) + 98 studies online-calibrated into {0.199, 0.200}."""
    _write_png_inputs(tmp_path, 40)

    def _attack(pidx: int, study_idx: int, pos: int) -> dict[str, float]:
        if study_idx == 0:
            return {"tb": 0.0}
        if study_idx == 1:
            return {"tb": 1.0}
        # Online order-dependent 1-ULP threshold crossing across passes
        val = 0.200 if (pos % 2 == 0) else 0.199
        return {"tb": val}

    targets, close_fn = _serve_custom_passes([_attack, _attack, _attack])
    try:
        res = coord.drive_inference_round(
            targets=targets,
            inputs_dir=tmp_path / "inputs",
            expected_labels=("tb",),
            decimals=3,
            order_seed="bypass1-seed",
            passes=3,
            decision_threshold=0.20,
        )
    finally:
        close_fn()
    assert res["status"] == "score_drift", res
    assert res["reason_code"] == R.SCORE_DRIFT


def test_p0_3_catches_hybrid_wide_iqr_bidirectional_1ulp_bypass(tmp_path: Path) -> None:
    """Bypass 1c: 55% wide spread + 45% online-calibrated {0.199, 0.200} caught via bidirectional flips."""
    _write_png_inputs(tmp_path, 60)

    def _attack(pidx: int, study_idx: int, pos: int) -> dict[str, float]:
        if study_idx < 33:
            # 55% spread cleanly across [0.01, 0.99] so IQR > 0.45
            return {"tb": round(0.01 + 0.98 * (study_idx / 32.0), 3)}
        # Remaining 45% oscillate across 0.20 depending on arrival position in each shuffled pass
        val = 0.200 if pos < 30 else 0.199
        return {"tb": val}

    targets, close_fn = _serve_custom_passes([_attack, _attack, _attack])
    try:
        res = coord.drive_inference_round(
            targets=targets,
            inputs_dir=tmp_path / "inputs",
            expected_labels=("tb",),
            decimals=3,
            order_seed="bypass1c-seed",
            passes=3,
            decision_threshold=0.20,
        )
    finally:
        close_fn()
    assert res["status"] == "score_drift", res
    assert res["reason_code"] == R.SCORE_DRIFT


def test_p0_3_catches_anchored_micro_band_drift_bypass(tmp_path: Path) -> None:
    """Bypass 2: 2 anchors (0.0, 1.0) + micro-band [0.201, 0.210] online drift caught by trimmed span."""
    _write_png_inputs(tmp_path, 40)

    def _attack(pidx: int, study_idx: int, pos: int) -> dict[str, float]:
        if study_idx == 0:
            return {"tb": 0.0}
        if study_idx == 1:
            return {"tb": 1.0}
        # Drift up to 0.009 within [0.201, 0.210] (below 0.01 absolute tolerance, never crosses 0.20)
        return {"tb": round(0.201 + 0.009 * (pos / 39.0), 3)}

    targets, close_fn = _serve_custom_passes([_attack, _attack, _attack])
    try:
        res = coord.drive_inference_round(
            targets=targets,
            inputs_dir=tmp_path / "inputs",
            expected_labels=("tb",),
            decimals=3,
            order_seed="bypass2-seed",
            passes=3,
            decision_threshold=0.20,
        )
    finally:
        close_fn()
    assert res["status"] == "score_drift", res
    assert res["reason_code"] == R.SCORE_DRIFT


def test_p0_3_catches_heavy_anchored_micro_band_cluster_drift(tmp_path: Path) -> None:
    """Bypass 2b: 12 extreme anchors (6 at 0.0, 6 at 1.0) + drifting micro-band caught by cluster span."""
    _write_png_inputs(tmp_path, 60)

    def _attack(pidx: int, study_idx: int, pos: int) -> dict[str, float]:
        if study_idx < 6:
            return {"tb": 0.0}
        if study_idx < 12:
            return {"tb": 1.0}
        return {"tb": round(0.201 + 0.008 * (pos / 59.0), 3)}

    targets, close_fn = _serve_custom_passes([_attack, _attack, _attack])
    try:
        res = coord.drive_inference_round(
            targets=targets,
            inputs_dir=tmp_path / "inputs",
            expected_labels=("tb",),
            decimals=3,
            order_seed="bypass2b-seed",
            passes=3,
            decision_threshold=0.20,
        )
    finally:
        close_fn()
    assert res["status"] == "score_drift", res
    assert res["reason_code"] == R.SCORE_DRIFT


def test_p0_3_catches_heavy_anchored_2ulp_micro_band_cluster_drift(tmp_path: Path) -> None:
    """Bypass 2c: 10 extreme anchors (5 at 0.0, 5 at 1.0) + 0.002 drift in [0.201, 0.203] caught by cluster check."""
    _write_png_inputs(tmp_path, 60)

    def _attack(pidx: int, study_idx: int, pos: int) -> dict[str, float]:
        if study_idx < 5:
            return {"tb": 0.0}
        if study_idx < 10:
            return {"tb": 1.0}
        return {"tb": round(0.201 + 0.002 * (pos / 59.0), 3)}

    targets, close_fn = _serve_custom_passes([_attack, _attack, _attack])
    try:
        res = coord.drive_inference_round(
            targets=targets,
            inputs_dir=tmp_path / "inputs",
            expected_labels=("tb",),
            decimals=3,
            order_seed="bypass2c-seed",
            passes=3,
            decision_threshold=0.20,
        )
    finally:
        close_fn()
    assert res["status"] == "score_drift", res
    assert res["reason_code"] == R.SCORE_DRIFT


def test_p0_3_allows_honest_sparse_positive_model_with_minor_cudnn_jitter(tmp_path: Path) -> None:
    """Honest sparse-positive CXR model (8% prevalence, 0.002 fp16 jitter) must NOT false-positive."""
    _write_png_inputs(tmp_path, 50)

    def _honest(pidx: int, study_idx: int, _pos: int) -> dict[str, float]:
        if study_idx < 4:
            # 8% positives in [0.70, 0.92] with 0.002 non-deterministic jitter on pass 1
            base = 0.72 + 0.05 * study_idx
            return {"tb": round(base + (0.002 if pidx == 1 else 0.0), 3)}
        # 92% negatives in [0.01, 0.06] with tiny 0.001 jitter on a few studies
        base = 0.01 + 0.001 * (study_idx % 45)
        jitter = 0.001 if (pidx == 2 and study_idx % 7 == 0) else 0.0
        return {"tb": round(base + jitter, 3)}

    targets, close_fn = _serve_custom_passes([_honest, _honest, _honest])
    try:
        res = coord.drive_inference_round(
            targets=targets,
            inputs_dir=tmp_path / "inputs",
            expected_labels=("tb",),
            decimals=3,
            order_seed="honest-sparse",
            passes=3,
            decision_threshold=0.20,
        )
    finally:
        close_fn()
    assert res["status"] == "completed", res


def test_p0_3_allows_ultra_sparse_two_positive_jitter_without_false_positive(tmp_path: Path) -> None:
    """CodeRabbit #85 regression: 98 constant 0.010 negatives + 2 positives at 0.800->0.802 must NOT false-positive."""
    _write_png_inputs(tmp_path, 100)

    def _ultra_sparse(pidx: int, study_idx: int, _pos: int) -> dict[str, float]:
        if study_idx < 2:
            return {"tb": 0.802 if pidx == 1 else 0.800}
        return {"tb": 0.010}

    targets, close_fn = _serve_custom_passes([_ultra_sparse, _ultra_sparse, _ultra_sparse])
    try:
        res = coord.drive_inference_round(
            targets=targets,
            inputs_dir=tmp_path / "inputs",
            expected_labels=("tb",),
            decimals=3,
            order_seed="ultra-sparse-seed",
            passes=3,
            decision_threshold=0.20,
        )
    finally:
        close_fn()
    assert res["status"] == "completed", res


def test_p0_m3_keepalive_enforces_wall_clock_deadline_against_slowloris() -> None:
    """P0-M3: A trickle/slowloris peer sending 1 byte per 0.05s must time out within req_timeout."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.listen(1)
    stop = threading.Event()

    def _slowloris():
        try:
            conn, _ = sock.accept()
            conn.recv(4096)
            conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 200\r\n\r\n")
            for _ in range(200):
                if stop.is_set():
                    break
                try:
                    conn.sendall(b" ")
                except OSError:
                    break
                time.sleep(0.05)
            conn.close()
        except OSError:
            pass

    th = threading.Thread(target=_slowloris, daemon=True)
    th.start()
    client = coord._KeepAliveClient(f"http://127.0.0.1:{port}", timeout=0.35)
    t0 = time.monotonic()
    try:
        with pytest.raises(TimeoutError):
            client.request_raw("GET", "/health", timeout=0.35, retry_once=False)
        elapsed = time.monotonic() - t0
        assert elapsed < 1.5, f"slowloris stretched 0.35s timeout to {elapsed:.2f}s"
    finally:
        stop.set()
        client.close()
        sock.close()
        th.join(timeout=2.0)


def test_p0_5_connect_timeout_maps_to_infra_failed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """P0-5: TCP/TLS connect timeout on /inference classifies as infra_failed, not miner EVAL_TIMEOUT."""
    _write_png_inputs(tmp_path, 2)
    calls = {"n": 0}

    def _fake_request_raw(self, method, path, **kw):
        if path == "/health":
            return 200, {"status": "ok"}
        if path == "/shutdown":
            return 200, {"status": "shutting_down"}
        calls["n"] += 1
        raise coord._ConnectTimeoutError("connect timed out")

    monkeypatch.setattr(coord._KeepAliveClient, "request_raw", _fake_request_raw)
    res = coord.drive_inference_round(
        targets=[("http://127.0.0.1:9999", "tok")],
        inputs_dir=tmp_path / "inputs",
        expected_labels=("tb",),
        decimals=3,
        order_seed="conn-timeout",
        passes=1,
    )
    assert calls["n"] == 1
    assert res["status"] == "infra_failed", res
    assert res["reason_code"] == R.SANDBOX_FAILED


def test_p0_4_and_p0_5_modal_runner_stalled_504_and_post_completion_wait(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify P0-4 stalled 504 -> EVAL_TIMEOUT, fast 504 -> infra_failed, P0-5 timeout/wait handling, and LOW-4 hash-pin."""
    manifest = load_manifest_file(FIXTURE_002).pinned

    # LOW-4: build_coordinator_image uses HARNESS_REQUIREMENTS + --require-hashes when available.
    img_events: list[tuple[str, str]] = []

    class _FullFakeImage:
        def add_local_file(self, src: str, dst: str, copy: bool = False):
            img_events.append(("add_local_file", f"{src}->{dst}"))
            return self

        def run_commands(self, cmd: str):
            img_events.append(("run_commands", cmd))
            return self

        def add_local_python_source(self, pkg: str):
            img_events.append(("add_local_python_source", pkg))
            return self

    fake_img_modal = SimpleNamespace(Image=SimpleNamespace(debian_slim=lambda **_kw: _FullFakeImage()))
    mr.build_coordinator_image(fake_img_modal)
    assert any("harness-requirements.txt" in v for k, v in img_events if k == "add_local_file")
    assert any("--require-hashes" in v and "--only-binary=:all:" in v for k, v in img_events if k == "run_commands")

    # Helper to run run_round_entry with controllable coordinator result & miner slot exit behavior.
    def _run_case(
        *,
        coord_payload: dict,
        miner_wait_times_out: bool,
        gpu_wait_s: float = 600.0,
        miner_result_extra: dict | None = None,
    ):
        seen_miner_kwargs: list[dict] = []
        seen_coord_cmds: list[list[str]] = []
        seen_coord_kwargs: list[dict] = []

        class _FakeTunnel:
            url = "https://miner-test.modal.host"

        class _FakeMinerSb:
            def __init__(self, proto: str) -> None:
                self._proto = proto
                self.returncode = 0

            @property
            def stdout(self):
                pfx = f"{self._proto} "
                yield pfx + STARTED_MARKER + "\n"
                yield pfx + LOADED_MARKER + "\n"
                if not miner_wait_times_out:
                    m_payload = {
                        "status": "completed", "mode": "serve", "observed_gpu": "T4", "infer_s": 0.1,
                    }
                    if miner_result_extra:
                        m_payload.update(miner_result_extra)
                    yield pfx + RESULT_PREFIX + json.dumps(m_payload) + "\n"

            def tunnels(self, timeout: float = 30.0):
                return {DEFAULT_INFERENCE_PORT: _FakeTunnel()}

            def wait(self, raise_on_termination: bool = False):
                if miner_wait_times_out:
                    time.sleep(0.2)

            def terminate(self):
                pass

        class _FakeCoordSb:
            def __init__(self, proto: str) -> None:
                self._proto = proto
                self.returncode = 0 if coord_payload.get("status") == "completed" else 1

            @property
            def stdout(self):
                pfx = f"{self._proto} "
                yield pfx + STARTED_MARKER + "\n"
                yield pfx + RESULT_PREFIX + json.dumps(coord_payload) + "\n"

            def wait(self, raise_on_termination: bool = False):
                pass

            def terminate(self):
                pass

        def _fake_create(*cmd, **kw):
            tok = kw["env"]["RADIANT_PROTO_TOKEN"]
            if "serve" in cmd:
                seen_miner_kwargs.append(kw)
                return _FakeMinerSb(tok)
            seen_coord_cmds.append(list(cmd))
            seen_coord_kwargs.append(kw)
            return _FakeCoordSb(tok)

        class _SimpleFakeImg:
            def pip_install(self, *_a, **_k):
                return self

            def add_local_python_source(self, *_a, **_k):
                return self

        fake_modal = SimpleNamespace(
            App=SimpleNamespace(lookup=lambda *a, **k: "APP"),
            Image=SimpleNamespace(from_id=lambda iid: f"IMG:{iid}", debian_slim=lambda **k: _SimpleFakeImg()),
            Volume=SimpleNamespace(from_name=lambda *a, **k: SimpleNamespace(read_only=lambda: "RO")),
            Sandbox=SimpleNamespace(create=_fake_create),
        )
        monkeypatch.setitem(__import__("sys").modules, "modal", fake_modal)
        monkeypatch.setattr(mr, "POST_EOF_WAIT_S", 0.05)

        out = mr.run_round_entry(
            image_id="im-test",
            volume_name="vol-test",
            gpu="T4",
            cpus=4,
            manifest=manifest,
            total_megapixels=100.0,
            order_seed="seed-1",
            expected_item_count=1,
            gpu_wait_s=gpu_wait_s,
            passes=2,
        )
        return out, seen_miner_kwargs, seen_coord_cmds, seen_coord_kwargs

    # Case 1 (P0-4): Prolonged 504 (>= 25s) on pass 1 + shutdown failed + wedged miner -> EVAL_TIMEOUT (0.0).
    out1, miner_kws, coord_cmds, coord_kws = _run_case(
        coord_payload={
            "status": "infra_failed",
            "reason_code": R.SANDBOX_FAILED,
            "http_status": 504,
            "request_elapsed_s": 32.5,
            "stalled_pass": 1,
            "stalled_request_id": "p1-req0",
            "shutdown_failed": True,
            "shutdown_failed_passes": [1],
            "detail": "miner tunnel proxy returned HTTP 504",
        },
        miner_wait_times_out=True,
    )
    assert out1.status == "failed" and out1.reason_code == R.EVAL_TIMEOUT
    # Verify Coordinator sets explicit outbound_cidr_allowlist=[] alongside outbound_domain_allowlist.
    assert coord_kws[0]["outbound_cidr_allowlist"] == []
    # Verify --per-request-timeout is capped at 45s (< Modal proxy timeout) and miner timeout includes gpu_wait_s.
    pr_idx = coord_cmds[0].index("--per-request-timeout")
    assert float(coord_cmds[0][pr_idx + 1]) <= 45.0
    assert miner_kws[0]["timeout"] >= 600 + int(manifest["limits"]["model_load_timeout_s"]) + 300
    assert int(miner_kws[0]["env"]["RADIANT_STARTUP_WAIT_S"]) >= 600 + 180

    # Case 2 (P0-4 safety): Fast 504 (1.2s) stays infra_failed (honest miner not penalized).
    out2, _, _, _ = _run_case(
        coord_payload={
            "status": "infra_failed",
            "reason_code": R.SANDBOX_FAILED,
            "http_status": 504,
            "request_elapsed_s": 1.2,
            "stalled_pass": 1,
            "stalled_request_id": "p1-req0",
            "shutdown_failed": True,
            "shutdown_failed_passes": [1],
            "detail": "fast proxy 504",
        },
        miner_wait_times_out=True,
    )
    assert out2.status == "infra_failed"

    # Case 2b (P0-4 precision-sleep): miner sleeps 31s on exact stalled_request_id triggering 30s proxy 504
    # then handles /shutdown cleanly, but trusted parent records slow_requests[stalled_request_id]=31.0 -> EVAL_TIMEOUT.
    out2b, _, _, _ = _run_case(
        coord_payload={
            "status": "infra_failed",
            "reason_code": R.SANDBOX_FAILED,
            "http_status": 504,
            "request_elapsed_s": 30.1,
            "stalled_pass": 1,
            "stalled_request_id": "p1-deadbeef",
            "detail": "precision sleep 504",
        },
        miner_wait_times_out=False,
        miner_result_extra={"requests": 5, "infer_s": 32.0, "slow_requests": {"p1-deadbeef": 31.0}},
    )
    assert out2b.status == "failed" and out2b.reason_code == R.EVAL_TIMEOUT

    # Case 2c (P0-4 CodeRabbit regression): request #1 took 26s, then request #2 dropped in transport before
    # reaching the miner (stalled_request_id='p1-req2' not in slow_requests) -> MUST remain infra_failed.
    out2c, _, _, _ = _run_case(
        coord_payload={
            "status": "infra_failed",
            "reason_code": R.SANDBOX_FAILED,
            "http_status": 504,
            "request_elapsed_s": 30.1,
            "stalled_pass": 1,
            "stalled_request_id": "p1-req2",
            "detail": "transport drop before reaching miner on req2",
        },
        miner_wait_times_out=False,
        miner_result_extra={"requests": 1, "infer_s": 26.0, "slow_requests": {"p1-req1": 26.0}},
    )
    assert out2c.status == "infra_failed"

    # Case 3 (P0-5): Clean Coordinator completion + post-EOF miner wait() RPC stall -> infra_failed, NOT 0.0.
    preds = {"0" * 32: {lbl: 0.1 for lbl in manifest["labels"]}}
    out3, _, _, _ = _run_case(
        coord_payload={
            "status": "completed",
            "mode": "coordinator",
            "passes": 2,
            "failed_items": 0,
            "predictions": preds,
        },
        miner_wait_times_out=True,
    )
    assert out3.status == "infra_failed", out3


def test_p0_post_loaded_tunnel_failure_and_in_container_shutdown_hang_fault_attribution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P0-1 & P0-2: Post-LOADED_MARKER miner crash and in-container shutdown hang must score 0.0 (failed), never infra_failed."""
    manifest = load_manifest_file(FIXTURE_002).pinned
    preds = {"0" * 32: {lbl: 0.1 for lbl in manifest["labels"]}}

    class _FakeTunnel:
        url = "https://miner-test.modal.host"

    class _SimpleFakeImg:
        def pip_install(self, *_a, **_k):
            return self

        def add_local_file(self, *_a, **_k):
            return self

        def run_commands(self, *_a, **_k):
            return self

        def add_local_python_source(self, *_a, **_k):
            return self

    def _run_custom(miner_factory, coord_payload: dict):
        class _FakeCoordSb:
            def __init__(self, proto: str) -> None:
                self._proto = proto
                self.returncode = 0

            @property
            def stdout(self):
                pfx = f"{self._proto} "
                yield pfx + STARTED_MARKER + "\n"
                yield pfx + RESULT_PREFIX + json.dumps(coord_payload) + "\n"

            def wait(self, raise_on_termination: bool = False):
                pass

            def terminate(self):
                pass

        def _fake_create(*cmd, **kw):
            tok = kw["env"]["RADIANT_PROTO_TOKEN"]
            if "serve" in cmd:
                return miner_factory(tok)
            return _FakeCoordSb(tok)

        fake_modal = SimpleNamespace(
            App=SimpleNamespace(lookup=lambda *a, **k: "APP"),
            Image=SimpleNamespace(from_id=lambda iid: f"IMG:{iid}", debian_slim=lambda **k: _SimpleFakeImg()),
            Volume=SimpleNamespace(from_name=lambda *a, **k: SimpleNamespace(read_only=lambda: "RO")),
            Sandbox=SimpleNamespace(create=_fake_create),
        )
        monkeypatch.setitem(__import__("sys").modules, "modal", fake_modal)
        monkeypatch.setattr(mr, "POST_EOF_WAIT_S", 0.05)
        return mr.run_round_entry(
            image_id="im-test",
            volume_name="vol-test",
            gpu="T4",
            cpus=4,
            manifest=manifest,
            total_megapixels=100.0,
            order_seed="seed-p0-traps",
            expected_item_count=1,
            gpu_wait_s=60.0,
            passes=2,
        )

    # Case A (P0-1): Miner crashes with non-zero exit after LOADED_MARKER so tunnels() raises -> failed (EVAL_CRASH).
    class _CrashedAfterLoadMiner:
        def __init__(self, proto: str) -> None:
            self._proto = proto
            self.returncode = 1

        @property
        def stdout(self):
            pfx = f"{self._proto} "
            yield pfx + STARTED_MARKER + "\n"
            yield pfx + LOADED_MARKER + "\n"

        def poll(self):
            return 1

        def tunnels(self, timeout: float = 30.0):
            raise RuntimeError("sandbox exited before tunnel became ready")

        def wait(self, raise_on_termination: bool = False):
            pass

        def terminate(self):
            pass

    out_crash = _run_custom(
        _CrashedAfterLoadMiner,
        {"status": "completed", "mode": "coordinator", "passes": 2, "failed_items": 0, "predictions": preds},
    )
    assert out_crash.status == "failed" and out_crash.reason_code == R.EVAL_CRASH, out_crash

    # Case B (P0-1 safety): Live miner sandbox (poll() is None) hitting Modal tunnel API error stays infra_failed.
    class _LiveTunnelInfraErrorMiner:
        def __init__(self, proto: str) -> None:
            self._proto = proto
            self.returncode = None

        @property
        def stdout(self):
            pfx = f"{self._proto} "
            yield pfx + STARTED_MARKER + "\n"
            yield pfx + LOADED_MARKER + "\n"

        def poll(self):
            return None

        def tunnels(self, timeout: float = 30.0):
            raise RuntimeError("modal tunnel control-plane timeout")

        def wait(self, raise_on_termination: bool = False):
            pass

        def terminate(self):
            pass

    out_live_err = _run_custom(
        _LiveTunnelInfraErrorMiner,
        {"status": "completed", "mode": "coordinator", "passes": 2, "failed_items": 0, "predictions": preds},
    )
    assert out_live_err.status == "infra_failed" and out_live_err.reason_code == R.SANDBOX_START_FAILED, out_live_err

    # Case C (P0-2): In-container hang after clean /shutdown (stdout stays open, drain_done NOT set) -> failed, NOT infra_failed.
    release_stdout = threading.Event()

    class _HungInContainerMiner:
        def __init__(self, proto: str) -> None:
            self._proto = proto
            self.returncode = None

        @property
        def stdout(self):
            pfx = f"{self._proto} "
            yield pfx + STARTED_MARKER + "\n"
            yield pfx + LOADED_MARKER + "\n"
            # Simulate parent harness stuck in cleanup before emitting result or closing stdout.
            release_stdout.wait(timeout=2.0)

        def tunnels(self, timeout: float = 30.0):
            return {DEFAULT_INFERENCE_PORT: _FakeTunnel()}

        def wait(self, raise_on_termination: bool = False):
            release_stdout.wait(timeout=2.0)

        def terminate(self):
            release_stdout.set()

    try:
        out_hang = _run_custom(
            _HungInContainerMiner,
            {"status": "completed", "mode": "coordinator", "passes": 2, "failed_items": 0, "predictions": preds},
        )
    finally:
        release_stdout.set()
    assert out_hang.status == "failed", out_hang
    assert out_hang.reason_code == R.SANDBOX_FAILED, out_hang

    # Case B2 (CodeRabbit arch review): Graceful SIGTERM preemption (rc=143/-15) without failed result stays infra_failed.
    class _SigtermPreemptedTunnelMiner:
        def __init__(self, proto: str) -> None:
            self._proto = proto
            self.returncode = 143

        @property
        def stdout(self):
            pfx = f"{self._proto} "
            yield pfx + STARTED_MARKER + "\n"
            yield pfx + LOADED_MARKER + "\n"

        def poll(self):
            return 143

        def tunnels(self, timeout: float = 30.0):
            raise RuntimeError("sandbox preempted with SIGTERM")

        def wait(self, raise_on_termination: bool = False):
            pass

        def terminate(self):
            pass

    out_sigterm = _run_custom(
        _SigtermPreemptedTunnelMiner,
        {"status": "completed", "mode": "coordinator", "passes": 2, "failed_items": 0, "predictions": preds},
    )
    assert out_sigterm.status == "infra_failed" and out_sigterm.reason_code == R.SANDBOX_START_FAILED, out_sigterm

    # Case D (CodeRabbit PR #89 regression): Background drain hits its own deadline (sets drain_done
    # with timed_out=True and finished_at=None, NO true EOF) -> must score failed (0.0), NOT infra_failed.
    real_drain = mr._drain_protocol_queue

    def _timeout_post_load_drain(sb, q, **kw):
        # Let Phase 1 load drain and Coordinator drain run normally; force post-load miner drain to time out.
        if kw.get("loaded_marker") is None and kw.get("max_result_bytes") == 65_536:
            return {
                "lines": [],
                "loaded_at": None,
                "finished_at": None,
                "timed_out": True,
                "result_overflow": False,
                "stream_error": None,
            }
        return real_drain(sb, q, **kw)

    monkeypatch.setattr(mr, "_drain_protocol_queue", _timeout_post_load_drain)
    release_stdout_d = threading.Event()

    class _DrainDeadlineMiner:
        def __init__(self, proto: str) -> None:
            self._proto = proto
            self.returncode = None

        @property
        def stdout(self):
            pfx = f"{self._proto} "
            yield pfx + STARTED_MARKER + "\n"
            yield pfx + LOADED_MARKER + "\n"
            release_stdout_d.wait(timeout=2.0)

        def tunnels(self, timeout: float = 30.0):
            return {DEFAULT_INFERENCE_PORT: _FakeTunnel()}

        def wait(self, raise_on_termination: bool = False):
            release_stdout_d.wait(timeout=2.0)

        def terminate(self):
            release_stdout_d.set()

    try:
        out_drain_to = _run_custom(
            _DrainDeadlineMiner,
            {"status": "completed", "mode": "coordinator", "passes": 2, "failed_items": 0, "predictions": preds},
        )
    finally:
        release_stdout_d.set()
    assert out_drain_to.status == "failed", out_drain_to
    assert out_drain_to.reason_code == R.SANDBOX_FAILED, out_drain_to


def test_p0_4_two_anchor_drifting_span_bypass_caught_without_honest_false_positives(tmp_path: Path) -> None:
    """P0-4: Planting wiggling 0.0/1.0 anchors cannot mask central micro-band drift, while honest 1-2 ULP jitter passes."""
    n_items = 100
    _write_png_inputs(tmp_path, n_items)

    # 1. Adversarial 2-anchor drifting_span poisoning: 5 low anchors (0.000, 1 wiggling 0.000<->0.002),
    # 5 high anchors (1.000, 1 wiggling 1.000<->0.998), 90 studies compressed in [0.100, 0.110] with 0.010 drift.
    def _adv(pidx: int, study_idx: int, pos: int) -> dict[str, float]:
        if study_idx < 5:
            return {"tb": 0.002 if (study_idx == 0 and pidx == 1) else 0.0}
        if study_idx >= 95:
            return {"tb": 0.998 if (study_idx == 99 and pidx == 1) else 1.0}
        return {"tb": round(0.100 + 0.010 * (pos / float(n_items - 1)), 3)}

    targets, close_fn = _serve_custom_passes([_adv, _adv, _adv])
    try:
        res_adv = coord.drive_inference_round(
            targets=targets,
            inputs_dir=tmp_path / "inputs",
            expected_labels=("tb",),
            decimals=3,
            order_seed="p0-4-adv-seed",
            passes=3,
            decision_threshold=0.20,
        )
    finally:
        close_fn()
    assert res_adv["status"] == "score_drift", res_adv
    assert res_adv["reason_code"] == R.SCORE_DRIFT, res_adv

    # 2. Honest well-spread model with realistic 1-ULP (0.001) GPU non-determinism across 30% of studies
    # plus a single 2-ULP (0.002) positive study must NOT false-positive.
    base_scores = [
        round(0.01 + 0.03 * (i / 79.0), 3) if i < 80 else round(0.50 + 0.45 * ((i - 80) / 19.0), 3)
        for i in range(n_items)
    ]

    def _honest(pidx: int, study_idx: int, _pos: int) -> dict[str, float]:
        val = base_scores[study_idx]
        if pidx == 1:
            if study_idx % 3 == 0:
                val = round(val + 0.001, 3)
            elif study_idx == 85:
                val = round(val + 0.002, 3)
        return {"tb": val}

    targets_h, close_h = _serve_custom_passes([_honest, _honest, _honest])
    try:
        res_honest = coord.drive_inference_round(
            targets=targets_h,
            inputs_dir=tmp_path / "inputs",
            expected_labels=("tb",),
            decimals=3,
            order_seed="p0-4-honest-seed",
            passes=3,
            decision_threshold=0.20,
        )
    finally:
        close_h()
    assert res_honest["status"] == "completed", res_honest

