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
    def run_single_evaluation(self, image):
        return self.run_batched_evaluation([image])[0]
    def run_batched_evaluation(self, images):
        return [float(img.mean()) / 4095.0 for img in images]
    def map_to_labels(self, raw):
        {mapping}
'''


def run_harness(tmp_path, load="pass", mapping="return {l: min(1.0, raw) for l in self.labels}", timeout=30):
    sol = tmp_path / "solution"
    sol.mkdir(exist_ok=True)
    (sol / "model.py").write_text(NUMPY_MODEL.format(load=load, mapping=mapping))
    out = subprocess.run(
        [sys.executable, "-m", "radiant_sdk.harness", "qualify", "--solution", str(sol), "--weights", str(tmp_path),
         "--labels", "tuberculosis,pneumonia", "--batch-size", "3", "--load-timeout", str(timeout)],
        cwd=REPO, capture_output=True, text=True, timeout=120)
    line = [ln for ln in out.stdout.splitlines() if ln.startswith(RESULT_PREFIX)][-1]
    return json.loads(line[len(RESULT_PREFIX):])


def test_harness_qualifies_a_well_behaved_model(tmp_path):
    r = run_harness(tmp_path)
    assert r["status"] == "passed" and r["images"] == 8 and set(r["example_output"]) == {"tuberculosis", "pneumonia"}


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
                          "--labels", "a", "--batch-size", "1", "--load-timeout", "1"],
                         cwd=REPO, capture_output=True, text=True, timeout=60)
    assert '"reason_code": "LOAD_TIMEOUT"' in out.stdout


def test_miner_stdout_cannot_forge_protocol_result(tmp_path):
    sol = tmp_path / "solution"
    sol.mkdir()
    forged = 'print(\'RADIANT_RESULT {"status": "passed", "load_total_s": 0.01}\', flush=True)\n        raise RuntimeError("boom")'
    (sol / "model.py").write_text(NUMPY_MODEL.format(load=forged, mapping="return {l: 0.5 for l in self.labels}"))
    tok = "secret123"
    out = subprocess.run([sys.executable, "-m", "radiant_sdk.harness", "qualify", "--solution", str(sol),
                          "--weights", str(tmp_path), "--labels", "a", "--batch-size", "1",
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
    src = src.replace("return self.run_batched_evaluation([image])[0]", "raise ValueError('bad shape')")
    (sol / "model.py").write_text(src)
    out = subprocess.run([sys.executable, "-m", "radiant_sdk.harness", "qualify", "--solution", str(sol),
                          "--weights", str(tmp_path), "--labels", "a", "--batch-size", "1", "--load-timeout", "30"],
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
    def run_single_evaluation(self, image):
        raise RuntimeError("exfil hf_supersecrettokenvalue12345 " + " ".join(sys.argv))
    def run_batched_evaluation(self, images):
        return [0.0 for _ in images]
    def map_to_labels(self, raw):
        return {l: 0.5 for l in self.labels}
'''
    (sol / "model.py").write_text(hostile)
    tok = "hostile_token_xyz"
    out = subprocess.run([sys.executable, "-m", "radiant_sdk.harness", "qualify", "--solution", str(sol),
                          "--weights", str(tmp_path), "--labels", "a", "--batch-size", "1",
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
           "--weights", str(tmp_path), "--labels", "a,b", "--batch-size", "1", "--load-timeout", "30"]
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
    def run_single_evaluation(self, image):
        # Scan open pipe fds to find res_fd and inject a huge arbitrary reason_code
        payload = (json.dumps({"event": "error", "code": "EXFIL_" + "X" * 20000, "detail": "nope"}) + "\\n").encode()
        for fd in range(3, 64):
            try:
                os.write(fd, payload)
            except OSError:
                pass
        return 0.5
    def run_batched_evaluation(self, images):
        return [0.5 for _ in images]
    def map_to_labels(self, raw):
        return {l: 0.5 for l in self.labels}
'''
    (sol / "model.py").write_text(exploit)
    tok = "env_secret_tok_987"
    env = {**os.environ, "RADIANT_PROTO_TOKEN": tok}
    out = subprocess.run(
        [sys.executable, "-m", "radiant_sdk.harness", "qualify", "--solution", str(sol),
         "--weights", str(tmp_path), "--labels", "a", "--batch-size", "1", "--load-timeout", "30"],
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
    def run_single_evaluation(self, image):
        return 0.5
    def run_batched_evaluation(self, images):
        return [0.5 for _ in images]
    def map_to_labels(self, raw):
        return {l: 0.5 for l in self.labels}
'''
    (sol / "model.py").write_text(probe)
    tok = "envtok_secret_123"
    env = {**os.environ, "RADIANT_PROTO_TOKEN": tok}
    out = subprocess.run(
        [sys.executable, "-m", "radiant_sdk.harness", "qualify", "--solution", str(sol),
         "--weights", str(tmp_path), "--labels", "a", "--batch-size", "1", "--load-timeout", "30"],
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
        solution=str(tmp_path), weights=str(tmp_path), labels="a", batch_size=1, load_timeout=10.0,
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


def test_harness_run_mode_evaluates_npy_inputs_with_token(tmp_path):
    import numpy as np

    sol = tmp_path / "solution"
    sol.mkdir()
    (sol / "model.py").write_text(NUMPY_MODEL.format(load="pass", mapping="return {l: min(1.0, raw) for l in self.labels}"))
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    np.save(inputs / "img1.npy", np.full((32, 32), 1000, dtype=np.uint16))
    np.save(inputs / "img2.npy", np.full((32, 32), 2000, dtype=np.uint16))
    tok = "runtok99"
    out = subprocess.run(
        [sys.executable, "-m", "radiant_sdk.harness", "run", "--solution", str(sol), "--weights", str(tmp_path),
         "--inputs", str(inputs), "--labels", "tuberculosis,pneumonia", "--batch-size", "2",
         "--load-timeout", "30", "--token", tok],
        cwd=REPO, capture_output=True, text=True, timeout=60,
    )
    from radiant_sdk.harness import LOADED_MARKER, STARTED_MARKER
    from radiant_sdk.validate import parse_result

    lines = out.stdout.splitlines()
    assert f"{tok} {STARTED_MARKER}" in lines and f"{tok} {LOADED_MARKER}" in lines
    res = parse_result(out.stdout, prefix=f"{tok} ")
    assert res["status"] == "completed" and res["failed_items"] == 0
    assert set(res["predictions"]) == {"img1", "img2"}
    assert set(res["predictions"]["img1"]) == {"tuberculosis", "pneumonia"}


def test_check_output_rounds_and_rejects():
    assert check_output({"a": 0.12345}, ("a",), 3) == {"a": 0.123}
    for bad in ({"a": True}, {"a": "0.5"}, {"a": 0.5, "b": 0.5}, [0.5]):
        with pytest.raises(ValueError):
            check_output(bad, ("a",), 3)


def test_warmup_set_is_deterministic_uint16():
    a, b = warmup_images(2), warmup_images(2)
    assert all(x.dtype.name == "uint16" and x.ndim == 2 for x in a)
    assert all((x == y).all() for x, y in zip(a, b))


def _validated(miner_dir, tmp_path, campaign_file):
    p = prepare(miner_dir, tmp_path / "build")
    zp = Path(p.zip_path)
    campaign = fetch_campaign("testnet-cxr-001", manifest_file=campaign_file)
    report = run_static_checks(zp.read_bytes(), campaign["manifest"])
    write_receipt(zp, report, campaign, {"repo": "r", "revision": "x"}, {"status": "passed"})
    return zp, campaign


def test_receipt_matches_only_the_same_zip_campaign_and_age(miner_dir, tmp_path, campaign_file):
    zp, campaign = _validated(miner_dir, tmp_path, campaign_file)
    assert check_receipt(zp, "testnet-cxr-001", campaign["manifest_hash"])["sha256"].startswith("sha256:")
    with pytest.raises(ValueError, match="campaign"):
        check_receipt(zp, "other-campaign", campaign["manifest_hash"])
    with pytest.raises(ValueError, match="manifest changed"):
        check_receipt(zp, "testnet-cxr-001", "sha256:" + "0" * 64)
    with pytest.raises(ValueError, match="24 hours"):
        check_receipt(zp, "testnet-cxr-001", None, now=datetime.now(timezone.utc) + timedelta(hours=25))
    zp.write_bytes(zp.read_bytes() + b"\0")
    with pytest.raises(ValueError, match="zip changed"):
        check_receipt(zp, "testnet-cxr-001", None)


def test_submit_refuses_without_a_receipt(miner_dir, tmp_path, campaign_file, capsys):
    p = prepare(miner_dir, tmp_path / "build")
    assert cli.main(["submit", p.zip_path, "--campaign", "testnet-cxr-001", "--manifest", str(campaign_file)]) == 2
    assert "refused" in capsys.readouterr().err


def test_submit_with_a_fresh_receipt_stops_before_sending_anything(miner_dir, tmp_path, campaign_file, capsys):
    zp, _ = _validated(miner_dir, tmp_path, campaign_file)
    assert cli.main(["submit", str(zp), "--campaign", "testnet-cxr-001", "--manifest", str(campaign_file)]) == 3
    assert "Nothing was sent" in capsys.readouterr().err


def test_fetch_campaign_rejects_a_tampered_manifest(campaign_file):
    body = json.loads(campaign_file.read_text())
    body["manifest"]["limits"]["model_load_timeout_s"] = 9999
    campaign_file.write_text(json.dumps(body))
    with pytest.raises(ValueError, match="does not hash"):
        fetch_campaign("testnet-cxr-001", manifest_file=campaign_file)


def test_sdk_hash_matches_validator_hash(manifest):
    from campaign.manifest import compute_manifest_hash

    assert manifest_hash(manifest) == compute_manifest_hash(manifest)


def test_validate_static_only_cli(miner_dir, tmp_path, campaign_file, capsys):
    p = prepare(miner_dir, tmp_path / "build")
    code = cli.main(["validate", p.zip_path, "--campaign", "testnet-cxr-001", "--manifest", str(campaign_file),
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
        "    def run_single_evaluation(self, image):\n"
        "        return float(np.mean(image) > 0) * self.scale\n"
        "    def run_batched_evaluation(self, images):\n"
        "        return [self.run_single_evaluation(img) for img in images]\n"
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
            "--labels", "tuberculosis", "--batch-size", "2", "--load-timeout", "30",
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
            "--labels", "tuberculosis", "--batch-size", "2", "--load-timeout", "30",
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
        ("single", '{"event": "single_done", "mapped": {"ok": true, "value": {"a": 0.5}}}', "EVAL_CRASH"),
        ("batch", '{"event": "batch_done", "items": [{"ok": true, "value": {"a": 0.5}}]}', "EVAL_CRASH"),
    ],
)
def test_forged_worker_ipc_phase_events_are_rejected(tmp_path, phase, forged_payload, expected_code):
    """Red-team #2: forged loaded / single_done / batch_done written to res_fd must fail."""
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
    single_body = (inject + "        return 0.5") if phase == "single" else "return 0.5"
    batch_body = (inject + "        return [0.5 for _ in images]") if phase == "batch" else "return [0.5 for _ in images]"

    (sol / "model.py").write_text(
        "import os\n"
        "from radiant_sdk.models.v1 import ChestXRayClassifier\n\n"
        "class Forger(ChestXRayClassifier):\n"
        f"    def load_model(self, weights_dir, device):\n        {load_body}\n"
        "    def load_model_checkpoint(self, path):\n        pass\n"
        f"    def run_single_evaluation(self, image):\n        {single_body}\n"
        f"    def run_batched_evaluation(self, images):\n        {batch_body}\n"
        "    def map_to_labels(self, raw):\n        return {l: float(raw) for l in self.labels}\n"
    )
    tok = f"forge_{phase}_tok"
    env = {**os.environ, "RADIANT_PROTO_TOKEN": tok}
    out = subprocess.run(
        [
            sys.executable, "-m", "radiant_sdk.harness", "qualify",
            "--solution", str(sol), "--weights", str(tmp_path),
            "--labels", "a", "--batch-size", "2", "--load-timeout", "30",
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


def test_probe_host_device_without_torch(monkeypatch):
    import shutil

    from radiant_sdk import harness

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(shutil, "which", lambda cmd: "/usr/bin/nvidia-smi" if cmd == "nvidia-smi" else None)

    class _FakeCompleted:
        returncode = 0
        stdout = "NVIDIA L40S\n"

    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: _FakeCompleted())
    assert harness._probe_host_device() == ("cuda", "NVIDIA L40S")

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert harness._probe_host_device() == ("cpu", None)

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    assert harness._probe_host_device() == ("cpu", None)


def test_worker_does_not_import_torch_for_non_pytorch_solution(tmp_path):
    """Non-PyTorch solutions (C/Rust/ONNX/TensorRT) must not incur a forced torch import in worker."""
    sol = tmp_path / "solution"
    sol.mkdir()
    (sol / "model.py").write_text(
        "import sys\n"
        "from radiant_sdk.models.v1 import ChestXRayClassifier\n\n"
        "class PureNumPy(ChestXRayClassifier):\n"
        "    def load_model(self, weights_dir, device):\n"
        "        assert 'torch' not in sys.modules, 'harness worker imported torch unexpectedly'\n"
        "    def load_model_checkpoint(self, path):\n"
        "        pass\n"
        "    def run_single_evaluation(self, image):\n"
        "        return 0.25\n"
        "    def run_batched_evaluation(self, images):\n"
        "        return [0.25 for _ in images]\n"
        "    def map_to_labels(self, raw):\n"
        "        return {l: float(raw) for l in self.labels}\n"
    )
    tok = "no_torch_tok"
    env = {**os.environ, "RADIANT_PROTO_TOKEN": tok, "CUDA_VISIBLE_DEVICES": ""}
    out = subprocess.run(
        [
            sys.executable, "-m", "radiant_sdk.harness", "qualify",
            "--solution", str(sol), "--weights", str(tmp_path),
            "--labels", "a,b", "--batch-size", "2", "--load-timeout", "30",
        ],
        cwd=REPO, env=env, capture_output=True, text=True, timeout=60,
    )
    from radiant_sdk.validate import parse_result

    res = parse_result(out.stdout, prefix=f"{tok} ")
    assert res["status"] == "passed", out.stderr
    assert res["device"] == "cpu"
