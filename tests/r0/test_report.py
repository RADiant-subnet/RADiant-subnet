import json

import pytest

from scripts.r0 import __main__ as cli
from scripts.r0.report import GateResult, GateStatus, exit_gate_met, write_results


def test_exit_gate_needs_every_gate_passed_or_accepted():
    ok = GateResult("a", GateStatus.PASSED, "")
    acc = GateResult("b", GateStatus.ACCEPTED, "")
    pend = GateResult("c", GateStatus.PENDING, "")
    assert exit_gate_met([ok, acc])
    assert not exit_gate_met([ok, pend])
    assert not exit_gate_met([GateResult("d", GateStatus.BLOCKED, "")])
    assert not exit_gate_met([])


def test_secrets_are_redacted_in_summary_and_details(tmp_path, monkeypatch, capsys):
    r = GateResult(
        "g",
        GateStatus.FAILED,
        "provider echoed hf_abcdefghijklmnopqrstuvwxyz and x-api-key=supersecret123",
        {
            "hf_token": "hf_abcdefghijklmnopqrstuvwxyz",
            "token_present": True,
            "url": "https://x/b/k?X-Amz-Credential=AKIA/2026&X-Amz-Signature=deadbeef",
            "nested": [{"api_key": "abc"}, "uses hf_abcdefghijklmnopqrstuvwxyz0 here"],
        },
    )
    path = write_results("t", [r], out_dir=tmp_path)
    text = path.read_text()
    assert "hf_abcdefghijklmnopqrstuvwxyz" not in text
    assert "supersecret123" not in text
    assert "deadbeef" not in text and "AKIA" not in text
    doc = json.loads(text)
    assert "[REDACTED]" in doc["gates"][0]["summary"]
    d = doc["gates"][0]["details"]
    assert d["hf_token"] == "[REDACTED]"
    assert d["token_present"] is True
    assert d["nested"][0]["api_key"] == "[REDACTED]"
    assert doc["exit_gate_met"] is False

    # CLI console output applies the same redaction policy to summary
    class FakeProbe:
        __doc__ = "fake"

        @staticmethod
        def add_arguments(p):
            pass

        @staticmethod
        def run(args):
            return [r]

    monkeypatch.setattr(cli, "PROBES", {"fake": "fake.mod"})
    monkeypatch.setattr(cli.importlib, "import_module", lambda name: FakeProbe)
    code = cli.main(["--no-write", "fake"])
    assert code == 1
    out = capsys.readouterr().out
    assert "hf_abcdefghijklmnopqrstuvwxyz" not in out
    assert "supersecret123" not in out
    assert "[REDACTED]" in out


def test_merge_keeps_gates_a_partial_rerun_did_not_produce(tmp_path):
    from scripts.r0.report import merge_previous

    write_results("m", [GateResult("a", GateStatus.PASSED, "old a"), GateResult("b", GateStatus.FAILED, "old b")],
                  out_dir=tmp_path)
    merged = merge_previous("m", [GateResult("b", GateStatus.PASSED, "new b")], out_dir=tmp_path)
    assert [(r.gate, r.summary) for r in merged] == [("a", "old a"), ("b", "new b")]


def test_cli_merge_uses_merged_results_for_exit_status(tmp_path, monkeypatch):
    write_results("m", [GateResult("l4", GateStatus.FAILED, "l4 failed")], out_dir=tmp_path)

    class FakeProbe:
        __doc__ = "fake"

        @staticmethod
        def add_arguments(p):
            pass

        @staticmethod
        def run(args):
            return [GateResult("l40s", GateStatus.PASSED, "l40s passed")]

    monkeypatch.setattr(cli, "PROBES", {"m": "fake.m"})
    monkeypatch.setattr(cli.importlib, "import_module", lambda name: FakeProbe)
    monkeypatch.setattr(cli, "merge_previous", lambda probe, res: __import__(
        "scripts.r0.report", fromlist=["merge_previous"]).merge_previous(probe, res, out_dir=tmp_path))
    monkeypatch.setattr(cli, "write_results", lambda probe, res: write_results(probe, res, out_dir=tmp_path))

    rc = cli.main(["--merge", "m"])
    assert rc == 1
    doc = json.loads((tmp_path / "m.json").read_text())
    assert doc["exit_gate_met"] is False
    assert [g["gate"] for g in doc["gates"]] == ["l4", "l40s"]


def test_malformed_datahive_env_does_not_block_other_probes(monkeypatch):
    monkeypatch.setenv("MAX_ROUNDS_PER_24H", "not-an-int")
    monkeypatch.delenv("HF_MINER_REPO", raising=False)
    monkeypatch.delenv("HF_MINER_TOKEN", raising=False)
    monkeypatch.delenv("HF_PIN_ORG", raising=False)
    monkeypatch.delenv("HF_PIN_TOKEN", raising=False)
    # Should parse and run the hf probe without crashing on MAX_ROUNDS_PER_24H
    rc = cli.main(["--no-write", "hf"])
    assert rc == 1


def test_write_results_is_atomic_and_preserves_prior_file_on_error(tmp_path, monkeypatch):
    path = write_results("atomic", [GateResult("a", GateStatus.PASSED, "v1")], out_dir=tmp_path)
    original = path.read_text()

    def boom(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr("scripts.r0.report.os.replace", boom)
    with pytest.raises(OSError, match="disk full"):
        write_results("atomic", [GateResult("a", GateStatus.FAILED, "v2")], out_dir=tmp_path)
    assert path.read_text() == original
    assert list(tmp_path.glob("*.tmp")) == []


def test_s3_error_bodies_lose_access_keys(tmp_path):
    body = ("<Error><Code>SignatureDoesNotMatch</Code><AWSAccessKeyId>hip_abcdefghij1234</AWSAccessKeyId>"
            "<StringToSign>AWS4-HMAC-SHA256\n20261127T000000Z</StringToSign></Error>")
    text = write_results("e", [GateResult("g", GateStatus.FAILED, "s", {"missing_header_body": body})],
                         out_dir=tmp_path).read_text()
    assert "hip_abcdefghij1234" not in text and "AWS4-HMAC-SHA256\\n2026" not in text
    assert "SignatureDoesNotMatch" in text
