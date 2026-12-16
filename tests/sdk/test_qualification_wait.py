"""run_qualification against a fake Modal: capacity waits vs a normal run."""

import json
import threading

import pytest

from radiant_sdk import reasons as R
from radiant_sdk.harness import LOADED_MARKER, RESULT_PREFIX, STARTED_MARKER
from radiant_sdk.validate import parse_result, run_qualification


class FakeStream:
    def __init__(self, chunks, block=None):
        self.chunks, self.block = chunks, block

    def __iter__(self):
        if self.block is not None:
            self.block.wait()  # a sandbox still queued for a GPU produces nothing
        yield from self.chunks

    def read(self):
        return ""


class FakeSandbox:
    def __init__(self, chunks, block=None):
        self.stdout, self.stderr = FakeStream(chunks, block), FakeStream([])
        self.terminated = False
        self._block = block

    def wait(self, raise_on_termination=False):
        pass

    def terminate(self):
        self.terminated = True
        if self._block is not None:
            self._block.set()


class FakeModal:
    def __init__(self, sb):
        self.sb = sb
        self.Sandbox = self
        self.last_cmd = None
        self.last_kwargs = None

    def create(self, *a, **kw):
        assert kw["block_network"] is True and kw["secrets"] == []
        self.last_cmd = a
        self.last_kwargs = kw
        return self.sb


DESCRIPTOR = {"gpu": "L4", "cpus": 4, "memory_mib": 4096, "batch_size": 8}
PASSED = {"status": "passed", "load_total_s": 3.0, "single_s": 0.01, "batch_s": 0.1, "images": 8}


def test_no_gpu_within_the_wait_is_infra_not_a_rejection(manifest):
    sb = FakeSandbox([], block=threading.Event())
    with pytest.raises(R.InfraUnavailable) as e:
        run_qualification(FakeModal(sb), None, None, DESCRIPTOR, manifest, gpu_wait_s=0.5)
    assert e.value.code == R.GPU_UNAVAILABLE and sb.terminated


def test_started_marker_then_result(manifest):
    out = f"{STARTED_MARKER}\nminer says hi\n{RESULT_PREFIX}{json.dumps(PASSED)}\n"
    r = run_qualification(FakeModal(FakeSandbox([out])), None, None, DESCRIPTOR, manifest, gpu_wait_s=5)
    assert r["status"] == "passed" and "gpu_wait_s" in r


def test_harness_failure_is_a_rejection(manifest):
    bad = {"status": "failed", "reason_code": "LOAD_CRASH", "detail": "boom"}
    sb = FakeSandbox([f"{STARTED_MARKER}\n", f"{RESULT_PREFIX}{json.dumps(bad)}\n"])
    with pytest.raises(R.SolutionRejected) as e:
        run_qualification(FakeModal(sb), None, None, DESCRIPTOR, manifest, gpu_wait_s=5)
    assert e.value.code == "LOAD_CRASH"


class SequenceModal:
    """Each create() returns the next sandbox; a 'block' entry makes create() hang (as Modal's can)."""

    def __init__(self, items):
        self.items, self.created = list(items), []
        self.Sandbox = self

    def create(self, *a, **kw):
        item = self.items.pop(0)
        if item == "block":
            threading.Event().wait(5)
            item = FakeSandbox([], block=threading.Event())
        self.created.append(item)
        return item


def test_a_stuck_sandbox_is_replaced_by_a_fresh_request(manifest):
    out = f"{STARTED_MARKER}\n{RESULT_PREFIX}{json.dumps(PASSED)}\n"
    stuck, good = FakeSandbox([], block=threading.Event()), FakeSandbox([out])
    m = SequenceModal([stuck, good])
    r = run_qualification(m, None, None, DESCRIPTOR, manifest, gpu_wait_s=10, restart_after_s=0.3)
    assert r["status"] == "passed" and stuck.terminated and len(m.created) == 2


def test_a_blocking_create_is_abandoned_and_retried(manifest):
    out = f"{STARTED_MARKER}\n{RESULT_PREFIX}{json.dumps(PASSED)}\n"
    m = SequenceModal(["block", FakeSandbox([out])])
    r = run_qualification(m, None, None, DESCRIPTOR, manifest, gpu_wait_s=10, restart_after_s=0.3)
    assert r["status"] == "passed"


def test_parse_result_rejects_malformed_json():
    with pytest.raises(R.SolutionRejected) as e:
        parse_result(f"{RESULT_PREFIX}{{not json\n")
    assert e.value.code == R.SANDBOX_FAILED


def test_token_protocol_blocks_forged_result_and_missing_loaded_marker(manifest):
    tok = "tok999"
    # Forged un-prefixed result cannot pass when a token is required.
    forged = f"{tok} {STARTED_MARKER}\n{RESULT_PREFIX}{json.dumps(PASSED)}\n"
    sink: list[str] = []
    with pytest.raises(R.SolutionRejected) as e:
        run_qualification(FakeModal(FakeSandbox([forged])), None, None, DESCRIPTOR, manifest,
                          gpu_wait_s=5, sink=sink, echo=False, token=tok)
    assert e.value.code == R.SANDBOX_FAILED
    assert all(tok not in line for line in sink)

    # Skipping LOADED_MARKER (e.g. early exit) is rejected when token protocol is active.
    skipped_load = f"{tok} {STARTED_MARKER}\n{tok} {RESULT_PREFIX}{json.dumps(PASSED)}\n"
    with pytest.raises(R.SolutionRejected) as e:
        run_qualification(FakeModal(FakeSandbox([skipped_load])), None, None, DESCRIPTOR, manifest,
                          gpu_wait_s=5, echo=False, token=tok)
    assert e.value.code == R.SANDBOX_FAILED

    # Valid tokenized flow passes and records host_load_s.
    valid = f"{tok} {STARTED_MARKER}\n{tok} {LOADED_MARKER}\n{tok} {RESULT_PREFIX}{json.dumps(PASSED)}\n"
    r = run_qualification(FakeModal(FakeSandbox([valid])), None, None, DESCRIPTOR, manifest,
                          gpu_wait_s=5, echo=False, token=tok)
    assert r["status"] == "passed" and "host_load_s" in r


def test_host_enforces_load_timeout_even_if_sandbox_lies(manifest):
    import time as _time

    tight = {**manifest, "limits": {**manifest["limits"], "model_load_timeout_s": 0.2}}

    class SlowLoadStream(FakeStream):
        def __iter__(self):
            yield f"{STARTED_MARKER}\n"
            _time.sleep(0.35)
            yield f"{LOADED_MARKER}\n"
            yield f"{RESULT_PREFIX}{json.dumps({**PASSED, 'load_total_s': 0.01})}\n"

    sb = FakeSandbox([])
    sb.stdout = SlowLoadStream([])
    with pytest.raises(R.SolutionRejected) as e:
        run_qualification(FakeModal(sb), None, None, DESCRIPTOR, tight, gpu_wait_s=5, echo=False)
    assert e.value.code == R.LOAD_TIMEOUT


def test_sandbox_exit_before_start_marker_is_infra_not_rejection(manifest):
    sb = FakeSandbox([])  # immediate EOF, never emits STARTED_MARKER
    with pytest.raises(R.InfraUnavailable) as e:
        run_qualification(FakeModal(sb), None, None, DESCRIPTOR, manifest, gpu_wait_s=5, echo=False)
    assert e.value.code == R.SANDBOX_START_FAILED and sb.terminated


def test_resource_exhausted_retries_and_becomes_gpu_unavailable(manifest):
    class ResourceExhaustedError(Exception):
        pass

    class ExhaustedThenOkModal:
        def __init__(self, fail_times: int):
            self.fail_times = fail_times
            self.calls = 0
            self.Sandbox = self

        def create(self, *a, **kw):
            self.calls += 1
            if self.calls <= self.fail_times:
                raise ResourceExhaustedError("Insufficient capacity")
            return FakeSandbox([f"{STARTED_MARKER}\n{LOADED_MARKER}\n{RESULT_PREFIX}{json.dumps(PASSED)}\n"])

    # Recovers on retry
    m = ExhaustedThenOkModal(fail_times=1)
    r = run_qualification(m, None, None, DESCRIPTOR, manifest, gpu_wait_s=5, echo=False)
    assert r["status"] == "passed" and m.calls == 2

    # Exhausts wait_s -> GPU_UNAVAILABLE
    m2 = ExhaustedThenOkModal(fail_times=100)
    with pytest.raises(R.InfraUnavailable) as e:
        run_qualification(m2, None, None, DESCRIPTOR, manifest, gpu_wait_s=0.2, echo=False)
    assert e.value.code == R.GPU_UNAVAILABLE


def test_fetch_campaign_blocks_insecure_redirects(monkeypatch):
    import requests

    from radiant_sdk.validate import fetch_campaign, manifest_hash

    m = {"limits": {"model_load_timeout_s": 120}}
    valid_body = {"campaign_id": "c1", "manifest": m, "manifest_hash": manifest_hash(m)}

    class FakeResp:
        def __init__(self, status_code, headers=None, body=None):
            self.status_code = status_code
            self.headers = headers or {}
            self._body = body
            self.is_redirect = status_code in (301, 302, 303, 307, 308)
            self.is_permanent_redirect = status_code in (301, 308)

        def raise_for_status(self):
            assert self.status_code < 400

        def json(self):
            return self._body

    # HTTPS -> remote HTTP redirect must be rejected before following.
    calls: list[str] = []

    def fake_get_downgrade(url, timeout=20, allow_redirects=True):
        assert allow_redirects is False
        calls.append(url)
        return FakeResp(302, {"location": "http://evil.example/v1/campaigns/c1"})

    monkeypatch.setattr(requests, "get", fake_get_downgrade)
    with pytest.raises(ValueError, match="https"):
        fetch_campaign("c1", api_url="https://api.example.org")
    assert len(calls) == 1

    # HTTPS -> loopback HTTP downgrade must also be rejected.
    def fake_get_loopback_downgrade(url, timeout=20, allow_redirects=True):
        return FakeResp(302, {"location": "http://127.0.0.1:8080/v1/campaigns/c1"})

    monkeypatch.setattr(requests, "get", fake_get_loopback_downgrade)
    with pytest.raises(ValueError, match="non-https"):
        fetch_campaign("c1", api_url="https://api.example.org")

    # Direct loopback HTTP and HTTPS -> HTTPS redirect both succeed.
    def fake_get_ok(url, timeout=20, allow_redirects=True):
        assert allow_redirects is False
        if url == "https://api.example.org/v1/campaigns/c1":
            return FakeResp(302, {"location": "https://cdn.example.org/v1/campaigns/c1"})
        return FakeResp(200, body=valid_body)

    monkeypatch.setattr(requests, "get", fake_get_ok)
    assert fetch_campaign("c1", api_url="https://api.example.org")["campaign_id"] == "c1"
    assert fetch_campaign("c1", api_url="http://localhost:8080")["campaign_id"] == "c1"


def test_fetch_weights_rejects_extra_or_missing_files_in_revision_dir(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import huggingface_hub

    from radiant_sdk.validate import fetch_weights

    rev = "a" * 40
    env = {"HF_REPO_ID": "owner/model", "HF_REVISION": rev, "HF_TOKEN": ""}
    siblings = [SimpleNamespace(rfilename="model.safetensors", size=10, lfs=None)]
    monkeypatch.setattr(huggingface_hub.HfApi, "model_info",
                        lambda self, repo, revision=None, files_metadata=True, token=False:
                            SimpleNamespace(sha=rev, siblings=siblings))

    # Extra unrelated regular file left in target directory -> rejected.
    target = tmp_path / "owner--model" / rev
    target.mkdir(parents=True)
    (target / "model.safetensors").write_bytes(b"0123456789")
    (target / "stale.txt").write_text("leftover")
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **kw: str(target))
    with pytest.raises(R.SolutionRejected) as e:
        fetch_weights(env, max_weights_mb=10, cache=tmp_path)
    assert e.value.code == R.HF_WEIGHTS_FORMAT and "unexpected" in e.value.detail

    # Removing extra file passes.
    (target / "stale.txt").unlink()
    out_dir, meta = fetch_weights(env, max_weights_mb=10, cache=tmp_path)
    assert out_dir == target and meta["files"] == 1

    # Missing expected file -> rejected.
    (target / "model.safetensors").unlink()
    with pytest.raises(R.SolutionRejected) as e:
        fetch_weights(env, max_weights_mb=10, cache=tmp_path)
    assert e.value.code == R.HF_WEIGHTS_FORMAT and "missing" in e.value.detail


def test_build_with_deadline_kills_subprocess_before_raising(tmp_path, monkeypatch):
    import os
    import subprocess
    import sys

    from radiant_sdk import validate as val_mod

    pid_file = tmp_path / "child.pid"
    real_popen = subprocess.Popen

    def slow_popen(cmd, **kw):
        # Launch a tiny sleeping child in a new session that writes its PID then sleeps.
        script = f"import os, time; open({str(pid_file)!r}, 'w').write(str(os.getpid())); time.sleep(60)"
        return real_popen([sys.executable, "-c", script], **kw)

    monkeypatch.setattr(subprocess, "Popen", slow_popen)
    with pytest.raises(R.SolutionRejected) as e:
        val_mod._build_with_deadline(tmp_path, tmp_path, app_name="test", environment=None, seconds=0.3)
    assert e.value.code == R.BUILD_TIMEOUT
    if pid_file.exists():
        pid = int(pid_file.read_text())
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)


def test_load_timeout_allows_small_marker_skew_but_rejects_overruns_and_lies(manifest, monkeypatch):
    from radiant_sdk import validate as val_mod

    # Simulate a 120s limit with fake monotonic timestamps (instant test, no real sleeps).
    lim = {**manifest, "limits": {**manifest["limits"], "model_load_timeout_s": 120}}

    def run_with_span(reported_load_s: float, host_span_s: float):
        now = [1000.0]

        class StepQueue:
            def __init__(self, items):
                self._items = list(items)

            def get(self, timeout=None):
                item = self._items.pop(0)
                if item and LOADED_MARKER in item:
                    now[0] = 1000.0 + host_span_s
                elif item is None:
                    now[0] += 0.1
                return item

        payload = {**PASSED, "load_total_s": reported_load_s}
        sb = FakeSandbox([])
        q = StepQueue([f"{LOADED_MARKER}\n", f"{RESULT_PREFIX}{json.dumps(payload)}\n", None])
        monkeypatch.setattr(val_mod, "start_sandbox", lambda *a, **kw: (sb, q, 1000.0))
        monkeypatch.setattr(val_mod.time, "monotonic", lambda: now[0])
        return run_qualification(FakeModal(sb), None, None, DESCRIPTOR, lim, gpu_wait_s=5, echo=False)

    # 1. In-budget 119s model with 1.5s marker skew (host_load_s=120.5 <= 122.0, skew=1.5 <= 2.0) -> PASS.
    res = run_with_span(reported_load_s=119.0, host_span_s=120.5)
    assert res["status"] == "passed" and res["host_load_s"] == 120.5

    # 2. Reported overrun (120.1 > 120.0) -> REJECT.
    with pytest.raises(R.SolutionRejected) as e:
        run_with_span(reported_load_s=120.1, host_span_s=120.5)
    assert e.value.code == R.LOAD_TIMEOUT

    # 3. Host overrun beyond 2s grace (122.5 > 122.0) -> REJECT.
    with pytest.raises(R.SolutionRejected) as e:
        run_with_span(reported_load_s=119.0, host_span_s=122.5)
    assert e.value.code == R.LOAD_TIMEOUT

    # 4. Lying sandbox (reported 0.01s, host 121.0s -> skew 120.99s > 2.0s) -> REJECT.
    with pytest.raises(R.SolutionRejected) as e:
        run_with_span(reported_load_s=0.01, host_span_s=121.0)
    assert e.value.code == R.LOAD_TIMEOUT


def test_run_qualification_records_host_descriptor_cpus_memory_and_batch_size(manifest):
    from sandbox.pricing import compute_cost_usd

    desc = {"gpu": "L40S", "cpus": 7, "memory_mib": 8192, "batch_size": 3}
    # Even if sandbox omits cpus/memory_mib and tries to report a bogus batch_size, host descriptor wins.
    payload = {**PASSED, "batch_size": 999}
    out = f"tok1 {STARTED_MARKER}\ntok1 {LOADED_MARKER}\ntok1 {RESULT_PREFIX}{json.dumps(payload)}\n"
    fm = FakeModal(FakeSandbox([out]))
    res = run_qualification(fm, None, None, desc, manifest,
                            gpu_wait_s=5, echo=False, token="tok1")
    assert res["status"] == "passed"
    assert res["cpus"] == 7
    assert res["memory_mib"] == 8192
    assert res["batch_size"] == 3
    assert fm.last_kwargs is not None
    assert fm.last_kwargs["cpu"] == (7.0, 7.0)
    assert fm.last_kwargs["memory"] == (8192, 8192)
    assert fm.last_cmd is not None and "--device" not in fm.last_cmd
    # approx_cost_usd must match sandbox.pricing (GPU + 3x Sandbox CPU + 3x Sandbox RAM)
    assert res["approx_cost_usd"] == pytest.approx(
        compute_cost_usd("L40S", res["sandbox_wall_s"], cpus=7, memory_mib=8192),
        abs=1e-4,
    )


def test_run_qualification_supports_null_gpu_cpu_only(manifest):
    from sandbox.pricing import compute_cost_usd

    desc = {"gpu": None, "cpus": 2, "memory_mib": 2048, "batch_size": 4}
    payload = {**PASSED, "device": "cpu"}
    out = f"tokcpu {STARTED_MARKER}\ntokcpu {LOADED_MARKER}\ntokcpu {RESULT_PREFIX}{json.dumps(payload)}\n"
    fm = FakeModal(FakeSandbox([out]))
    res = run_qualification(fm, None, None, desc, manifest, gpu_wait_s=5, echo=False, token="tokcpu")
    assert res["status"] == "passed"
    assert fm.last_kwargs is not None
    assert fm.last_kwargs["gpu"] is None
    assert fm.last_kwargs["cpu"] == (2.0, 2.0)
    assert fm.last_kwargs["memory"] == (2048, 2048)
    assert fm.last_cmd is not None and list(fm.last_cmd)[-2:] == ["--device", "cpu"]
    assert res["approx_cost_usd"] == pytest.approx(
        compute_cost_usd(None, res["sandbox_wall_s"], cpus=2, memory_mib=2048),
        abs=1e-4,
    )

    # Start timeout for CPU-only uses SANDBOX_START_FAILED rather than GPU_UNAVAILABLE.
    stuck = FakeModal(FakeSandbox([]))
    with pytest.raises(R.InfraUnavailable) as exc:
        run_qualification(stuck, None, None, desc, manifest, gpu_wait_s=0.05, restart_after_s=0.02, echo=False, token="tokcpu")
    assert exc.value.code == R.SANDBOX_START_FAILED


def test_run_qualification_reassembles_chunk_split_markers_and_result(manifest):
    tok = "toksplit"
    payload = json.dumps(PASSED)
    full = f"noise before start\n{tok} {STARTED_MARKER}\nlog line 1\n{tok} {LOADED_MARKER}\n{tok} {RESULT_PREFIX}{payload}\n"
    # Slice into tiny 7-char chunks so every marker and the JSON result line are split mid-token.
    chunks = [full[i : i + 7] for i in range(0, len(full), 7)]
    sink: list[str] = []
    res = run_qualification(FakeModal(FakeSandbox(chunks)), None, None, DESCRIPTOR, manifest,
                            gpu_wait_s=5, sink=sink, echo=False, token=tok)
    assert res["status"] == "passed"
    assert res["cpus"] == DESCRIPTOR["cpus"]
    assert res["batch_size"] == DESCRIPTOR["batch_size"]
    assert "log line 1" in sink
    assert all(tok not in line for line in sink)


def test_run_qualification_stdout_stream_error_is_infra_not_rejection(manifest):
    tok = "tokerr"

    class MidRunDropStream(FakeStream):
        def __iter__(self):
            yield f"{tok} {STARTED_MARKER}\n"
            yield f"{tok} {LOADED_MARKER}\n"
            raise ConnectionError("modal grpc stream reset")

    sb = FakeSandbox([])
    sb.stdout = MidRunDropStream([])
    with pytest.raises(R.InfraUnavailable) as exc:
        run_qualification(FakeModal(sb), None, None, DESCRIPTOR, manifest, gpu_wait_s=5, echo=False, token=tok)
    assert exc.value.code == R.SANDBOX_START_FAILED
    assert sb.terminated

    class PreStartDropStream(FakeStream):
        def __iter__(self):
            raise ConnectionError("modal grpc stream dropped before start")
            yield ""  # pragma: no cover

    sb2 = FakeSandbox([])
    sb2.stdout = PreStartDropStream([])
    with pytest.raises(R.InfraUnavailable) as exc2:
        run_qualification(FakeModal(sb2), None, None, DESCRIPTOR, manifest, gpu_wait_s=5, echo=False, token=tok)
    assert exc2.value.code == R.SANDBOX_START_FAILED
    assert sb2.terminated


def test_run_qualification_untokened_result_spam_does_not_exhaust_result_cap(manifest):
    tok = "tokcap"
    spam = "".join(f"{RESULT_PREFIX}{{\"fake\": {i}}}\n" for i in range(30))
    out = f"{tok} {STARTED_MARKER}\n{tok} {LOADED_MARKER}\n{spam}{tok} {RESULT_PREFIX}{json.dumps(PASSED)}\n"
    res = run_qualification(FakeModal(FakeSandbox([out])), None, None, DESCRIPTOR, manifest,
                            gpu_wait_s=5, echo=False, token=tok)
    assert res["status"] == "passed"


def test_run_qualification_reports_oom_kill_and_exit_code_in_detail_and_sink(manifest):
    tok = "tokoom"
    low_mem_desc = {"gpu": None, "cpus": 1, "memory_mib": 512, "batch_size": 5}

    # 1. SIGKILL (137) after LOADED_MARKER reports likely OOM with memory_mib and populates sink.
    sb_oom = FakeSandbox([f"{tok} {STARTED_MARKER}\n{tok} {LOADED_MARKER}\n"])
    sb_oom.returncode = 137
    sink_oom: list[str] = []
    with pytest.raises(R.SolutionRejected) as exc:
        run_qualification(FakeModal(sb_oom), None, None, low_mem_desc, manifest,
                          gpu_wait_s=5, sink=sink_oom, echo=False, token=tok)
    assert exc.value.code == R.SANDBOX_FAILED
    assert "137" in exc.value.detail
    assert "memory_mib=512" in exc.value.detail
    assert "after load_model" in exc.value.detail
    assert any("137" in line and "memory_mib=512" in line for line in sink_oom)
    assert all(tok not in line for line in sink_oom)

    # 2. SIGKILL (137) before LOADED_MARKER reports during import/load_model.
    sb_oom_load = FakeSandbox([f"{tok} {STARTED_MARKER}\n"])
    sb_oom_load.returncode = 137
    sink_load: list[str] = []
    with pytest.raises(R.SolutionRejected) as exc2:
        run_qualification(FakeModal(sb_oom_load), None, None, low_mem_desc, manifest,
                          gpu_wait_s=5, sink=sink_load, echo=False, token=tok)
    assert exc2.value.code == R.SANDBOX_FAILED
    assert "during import/load_model" in exc2.value.detail
    assert any("during import/load_model" in line for line in sink_load)

    # 3. Other non-zero exit code (e.g. 139 SIGSEGV) includes exit code in detail and sink.
    sb_segv = FakeSandbox([f"{tok} {STARTED_MARKER}\n{tok} {LOADED_MARKER}\n"])
    sb_segv.returncode = 139
    sink_segv: list[str] = []
    with pytest.raises(R.SolutionRejected) as exc3:
        run_qualification(FakeModal(sb_segv), None, None, low_mem_desc, manifest,
                          gpu_wait_s=5, sink=sink_segv, echo=False, token=tok)
    assert exc3.value.code == R.SANDBOX_FAILED
    assert "status 139" in exc3.value.detail
    assert any("status 139" in line for line in sink_segv)

    # 4. Structured failure with empty stdout/stderr still records a diagnostic line in sink.
    bad = {"status": "failed", "reason_code": "LOAD_CRASH", "detail": "RuntimeError: missing weight"}
    sb_fail = FakeSandbox([f"{tok} {STARTED_MARKER}\n{tok} {RESULT_PREFIX}{json.dumps(bad)}\n"])
    sink_fail: list[str] = []
    with pytest.raises(R.SolutionRejected) as exc4:
        run_qualification(FakeModal(sb_fail), None, None, DESCRIPTOR, manifest,
                          gpu_wait_s=5, sink=sink_fail, echo=False, token=tok)
    assert exc4.value.code == R.LOAD_CRASH
    assert any("LOAD_CRASH" in line and "missing weight" in line for line in sink_fail)
