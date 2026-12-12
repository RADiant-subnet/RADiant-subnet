"""Unit tests for R4.5 scripts (Hippius Compute API client and Neon check helper)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from scripts import check_neon, hippius_vm


def test_hippius_extractors_and_attestation():
    vm = {"vm_id": "vm-123", "status": "RUNNING", "network": {"public_ip": "203.0.113.10"}}
    assert hippius_vm.extract_vm_id(vm) == "vm-123"
    assert hippius_vm.extract_vm_ip(vm) == "203.0.113.10"
    assert hippius_vm.extract_vm_status(vm) == "running"

    ok, detail = hippius_vm.is_attested({"verdict": "attested", "attestation_state": "attested-live"})
    assert ok and "attested" in detail

    ok2, detail2 = hippius_vm.is_attested({"verdict": "unknown", "attestation_state": "unproven"})
    assert not ok2 and "unknown" in detail2


def test_hippius_ssh_key_fallback(monkeypatch):
    calls: list[str] = []

    def fake_request(self, method, path, payload=None):
        calls.append(path)
        if path == "/ssh-keys/":
            raise hippius_vm.HippiusAPIError(404, path, "not found")
        return {"results": [{"id": 7, "name": "dev"}]}

    monkeypatch.setattr(hippius_vm.HippiusClient, "request", fake_request)
    c = hippius_vm.HippiusClient("tok")
    assert c.ssh_keys() == [{"id": 7, "name": "dev"}]
    assert calls == ["/ssh-keys/", "/compute/account-ssh-keys/"]


def test_neon_redact_url_and_export_env(tmp_path: Path):
    redacted = check_neon.redact_url(
        "postgresql://radiant_api:supersecret123@ep-cool-pooler.us-east-2.aws.neon.tech/neondb?sslmode=require"
    )
    assert "supersecret123" not in redacted
    assert "radiant_api:***@" in redacted
    assert "ep-cool-pooler" in redacted

    out = tmp_path / "urls.env"
    check_neon.write_exported_env(out, {"NEON_API_DATABASE_URL": "postgresql://u:p@h/d?sslmode=require"})
    mode = os.stat(out).st_mode & 0o777
    assert mode == 0o600
    assert "NEON_API_DATABASE_URL=" in out.read_text()


def test_neon_with_credentials():
    base = "postgresql://neondb_owner:oldpass@ep-cool-pooler.eu-west-2.aws.neon.tech/neondb?channel_binding=require&sslmode=require"
    rewritten = check_neon.with_credentials(base, "radiant_api", "p@ss/123")
    assert rewritten.startswith("postgresql://radiant_api:p%40ss%2F123@ep-cool-pooler.eu-west-2.aws.neon.tech/neondb?")
    assert "channel_binding=require&sslmode=require" in rewritten


def test_neon_enforce_verify_full_and_connection_uri(monkeypatch):
    upgraded = check_neon.enforce_verify_full(
        "postgresql://neondb_owner:pw@ep-cool.us-east-2.aws.neon.tech/neondb?channel_binding=require&sslmode=require"
    )
    assert "channel_binding=require" in upgraded
    assert "sslmode=verify-full" in upgraded
    assert "sslrootcert=system" in upgraded
    assert "sslmode=require" not in upgraded

    added = check_neon.enforce_verify_full("postgresql://neondb_owner:pw@ep-cool.us-east-2.aws.neon.tech/neondb")
    assert added.endswith("?sslmode=verify-full&sslrootcert=system")

    # Preserves PostgreSQL URI percent-encoding (%20) and literal '+' in other params.
    preserved = check_neon.enforce_verify_full(
        "postgresql://neondb_owner:pw@ep-cool.us-east-2.aws.neon.tech/neondb"
        "?sslrootcert=/etc/ssl/custom%20ca+1.pem&sslmode=require"
    )
    assert "sslrootcert=/etc/ssl/custom%20ca+1.pem" in preserved
    assert "sslrootcert=system" not in preserved
    assert "custom+ca" not in preserved
    assert "sslmode=verify-full" in preserved

    def fake_request(self, method, path, payload=None):
        return {
            "uri": "postgresql://neondb_owner:pw@ep-cool.us-east-2.aws.neon.tech/neondb?sslmode=require&channel_binding=require"
        }

    monkeypatch.setattr(check_neon.NeonClient, "request", fake_request)
    cli = check_neon.NeonClient("neon-key")
    uri = cli.connection_uri("proj-1", branch_id="br-1", database_name="neondb", role_name="neondb_owner", pooled=False)
    assert "sslmode=verify-full" in uri
    assert "sslrootcert=system" in uri
    assert "channel_binding=require" in uri
