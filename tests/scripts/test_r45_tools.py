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


def test_neon_client_ensure_roles_idempotent(monkeypatch):
    posted: list[str] = []

    def fake_request(self, method, path, payload=None):
        if method == "GET" and path.endswith("/roles"):
            return {"roles": [{"name": "neondb_owner"}, {"name": "radiant_api"}]}
        if method == "POST" and path.endswith("/roles"):
            posted.append(payload["role"]["name"])
            return {"role": {"name": payload["role"]["name"]}}
        raise AssertionError(f"unexpected {method} {path}")

    monkeypatch.setattr(check_neon.NeonClient, "request", fake_request)
    client = check_neon.NeonClient("key")
    created = client.ensure_roles("proj-1", "br-1", check_neon.SERVICE_ROLES)
    assert created == ["radiant_watcher", "radiant_worker", "radiant_readonly"]
    assert posted == ["radiant_watcher", "radiant_worker", "radiant_readonly"]
