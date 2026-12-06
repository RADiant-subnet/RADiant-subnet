import argparse
import json
import sys
import types
import urllib.error

import pytest

from scripts.r0 import modal_sandbox
from scripts.r0.modal_sandbox import REMOTE_PROBE, gpu_gates, parse_remote
from scripts.r0.report import GateStatus

GOOD = {
    "direct_ip_blocked": "OSError", "dns_blocked": "gaierror", "https_blocked": "URLError",
    "network_blocked": True, "credentials_absent": True,
    "nvidia_smi": "NVIDIA L40S, 46068 MiB, 550.54", "torch_gpu": "NVIDIA L40S",
    "cuda": True, "load_model_s": 2.1, "single_s": 0.004, "batch64_s": 0.05, "output_shape": [64, 18],
    "labels": ["Atelectasis"] * 18,
}


def test_parse_remote_takes_last_result_line():
    out = "noise\nR0RESULT {\"a\": 1}\nmore\nR0RESULT " + json.dumps({"a": 2}) + "\nstderr tail"
    assert parse_remote(out) == {"a": 2}
    with pytest.raises(ValueError):
        parse_remote("nothing")


def test_all_gates_pass_on_good_output():
    res = gpu_gates("L40S", GOOD, 30.0, 120)
    assert [r.gate for r in res] == ["modal_l40s_offline", "modal_l40s_gpu_observed", "modal_l40s_model_load"]
    assert all(r.status is GateStatus.PASSED for r in res)
    assert res[0].details["approx_cost_usd"] > 0


def test_l4_request_is_not_satisfied_by_l40s():
    res = {r.gate: r for r in gpu_gates("L4", GOOD, 30.0, 120)}
    assert res["modal_l4_gpu_observed"].status is GateStatus.FAILED


def test_network_leak_or_slow_load_fails():
    leaky = {**GOOD, "network_blocked": False}
    assert gpu_gates("L40S", leaky, 1, 120)[0].status is GateStatus.FAILED
    slow = {**GOOD, "load_model_s": 200.0}
    assert gpu_gates("L40S", slow, 1, 120)[2].status is GateStatus.FAILED


def test_remote_probe_treats_http_error_as_reachable():
    # Extract and execute the `blocked` helper from REMOTE_PROBE
    ns: dict = {}
    prefix = REMOTE_PROBE.split('out["direct_ip_blocked"]')[0]
    exec(prefix, ns)
    blocked = ns["blocked"]

    def http_403():
        raise urllib.error.HTTPError("https://huggingface.co", 403, "Forbidden", {}, None)

    def conn_err():
        raise urllib.error.URLError("blocked")

    assert blocked(http_403) is False
    assert blocked(conn_err) == "URLError"


def test_empty_gpus_selection_is_rejected():
    p = argparse.ArgumentParser()
    modal_sandbox.add_arguments(p)
    with pytest.raises(SystemExit):
        p.parse_args(["--gpus", ","])

    args = argparse.Namespace(gpus=" , ", app_name="a", environment=None,
                              model_load_timeout=120.0, sandbox_timeout=240, skip_timeout_check=True)
    with pytest.raises(ValueError, match="--gpus"):
        modal_sandbox.run(args)


def test_modal_setup_failure_returns_failed_gate_results(monkeypatch):
    monkeypatch.setenv("MODAL_TOKEN_ID", "ak-test1234567890")
    fake_modal = types.ModuleType("modal")
    fake_modal.App = types.SimpleNamespace(lookup=lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("expired token")))
    monkeypatch.setitem(sys.modules, "modal", fake_modal)

    args = argparse.Namespace(gpus="L4", app_name="a", environment=None,
                              model_load_timeout=120.0, sandbox_timeout=240, skip_timeout_check=False)
    res = {r.gate: r for r in modal_sandbox.run(args)}
    assert set(res) == {"modal_l4_offline", "modal_l4_gpu_observed", "modal_l4_model_load", "modal_timeout_enforced"}
    assert all(r.status is GateStatus.FAILED for r in res.values())


def test_timeout_gate_requires_explicit_sandbox_timeout(monkeypatch):
    class SandboxTimeoutError(Exception):
        pass

    class SandboxTerminatedError(Exception):
        pass

    monkeypatch.setenv("MODAL_TOKEN_ID", "ak-test1234567890")
    wait_calls = []

    def make_fake_modal(behavior: str):
        class FakeSandbox:
            def __init__(self):
                self.returncode = 1 if behavior == "early_exit" else None
                self.stdout = types.SimpleNamespace(read=lambda: "")
                self.stderr = types.SimpleNamespace(read=lambda: "")

            def wait(self, raise_on_termination=True):
                wait_calls.append(raise_on_termination)
                if behavior == "timeout":
                    raise SandboxTimeoutError()
                if behavior == "terminated":
                    if raise_on_termination:
                        raise SandboxTerminatedError()

            def terminate(self):
                pass

        class FakeImage:
            @staticmethod
            def debian_slim(python_version="3.12"):
                return FakeImage()

            def pip_install(self, *a):
                return self

            def run_commands(self, *a):
                return self

            def build(self, app):
                return self

        m = types.ModuleType("modal")
        m.exception = types.SimpleNamespace(SandboxTimeoutError=SandboxTimeoutError,
                                            SandboxTerminatedError=SandboxTerminatedError)
        m.App = types.SimpleNamespace(lookup=lambda *a, **kw: object())
        m.Image = FakeImage
        m.Sandbox = types.SimpleNamespace(create=lambda *a, **kw: FakeSandbox())
        return m

    # Run with GPU probe mocked out to isolate the timeout gate
    monkeypatch.setattr(modal_sandbox, "gpu_gates", lambda *a, **kw: [])
    monkeypatch.setattr(modal_sandbox, "parse_remote", lambda out: {})
    args = argparse.Namespace(gpus="L4", app_name="a", environment=None,
                              model_load_timeout=120.0, sandbox_timeout=240, skip_timeout_check=False)

    # 1. Early nonzero exit must FAIL
    monkeypatch.setitem(sys.modules, "modal", make_fake_modal("early_exit"))
    res_early = {r.gate: r for r in modal_sandbox.run(args)}
    assert res_early["modal_timeout_enforced"].status is GateStatus.FAILED
    assert all(wait_calls)

    # 2. External termination must FAIL
    monkeypatch.setitem(sys.modules, "modal", make_fake_modal("terminated"))
    res_term = {r.gate: r for r in modal_sandbox.run(args)}
    assert res_term["modal_timeout_enforced"].status is GateStatus.FAILED

    # 3. Explicit SandboxTimeoutError must PASS
    monkeypatch.setitem(sys.modules, "modal", make_fake_modal("timeout"))
    res_ok = {r.gate: r for r in modal_sandbox.run(args)}
    assert res_ok["modal_timeout_enforced"].status is GateStatus.PASSED
