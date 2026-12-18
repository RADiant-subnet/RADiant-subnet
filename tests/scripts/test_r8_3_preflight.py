"""Unit tests for R8.3 mainnet cutover preflight guards, Neon checks, UAC pacing, operator reconciliation, and manifest."""

from __future__ import annotations

import json
import os
import subprocess
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from campaign.manifest import load_manifest_file
from data import usage_audit
from scripts import campaign_draw_uac, preflight

REPO_ROOT = Path(__file__).resolve().parents[2]
MAINNET_MANIFEST = REPO_ROOT / "campaign" / "fixtures" / "mainnet-cxr-001.json"
MAINNET_MANIFEST_HASH = "sha256:9e7c5ea7899814a1e315420f29cc5ae518eb915e233228b9e81724c73bc15a8a"


def test_check_swap_disabled(tmp_path: Path) -> None:
    swaps = tmp_path / "swaps"
    swaps.write_text("Filename\t\t\t\tType\t\tSize\t\tUsed\t\tPriority\n", encoding="utf-8")
    assert preflight.check_swap_disabled(proc_swaps_path=swaps).ok is True

    swaps.write_text(
        "Filename\t\t\t\tType\t\tSize\t\tUsed\t\tPriority\n"
        "/swap.img                               file\t\t4194300\t\t0\t\t-2\n",
        encoding="utf-8",
    )
    res = preflight.check_swap_disabled(proc_swaps_path=swaps)
    assert res.ok is False
    assert "/swap.img" in res.detail

    missing = preflight.check_swap_disabled(proc_swaps_path=tmp_path / "does-not-exist")
    assert missing.ok is False


def test_check_weights_wallet_hotkey_only(tmp_path: Path, monkeypatch) -> None:
    wallets = tmp_path / "wallets"
    hotkeys = wallets / "val_main" / "hotkeys"
    hotkeys.mkdir(parents=True)
    (wallets / "val_main" / "coldkeypub.txt").write_text('{"ss58Address":"5Pub"}', encoding="utf-8")
    (hotkeys / "val_hk").write_text('{"secretPhrase":"..."}', encoding="utf-8")

    env = {"RADIANT_VALIDATOR_WALLET": "val_main", "RADIANT_VALIDATOR_HOTKEY": "val_hk"}
    assert preflight.check_weights_wallet_hotkey_only(env, wallets_dir=wallets).ok is True

    # Missing hotkey fails
    assert (
        preflight.check_weights_wallet_hotkey_only(
            {"RADIANT_VALIDATOR_WALLET": "val_main", "RADIANT_VALIDATOR_HOTKEY": "other_hk"},
            wallets_dir=wallets,
        ).ok
        is False
    )

    # Path traversal rejected
    assert (
        preflight.check_weights_wallet_hotkey_only(
            {"RADIANT_VALIDATOR_WALLET": "../escape", "RADIANT_VALIDATOR_HOTKEY": "val_hk"},
            wallets_dir=wallets,
        ).ok
        is False
    )

    # Private coldkey anywhere under wallets_dir fails hard
    private_ck = wallets / "val_main" / "coldkey"
    private_ck.write_text("SECRET", encoding="utf-8")
    bad = preflight.check_weights_wallet_hotkey_only(env, wallets_dir=wallets)
    assert bad.ok is False
    assert "coldkey" in bad.detail

    # Private coldkey backup file also rejected
    private_ck.unlink()
    backup_ck = wallets / "val_main" / "coldkey.bak"
    backup_ck.write_text("SECRET", encoding="utf-8")
    assert preflight.check_weights_wallet_hotkey_only(env, wallets_dir=wallets).ok is False
    backup_ck.unlink()

    # Directory symlink pointing to a folder containing a private coldkey must fail
    external_dir = tmp_path / "external_wallet"
    (external_dir / "hotkeys").mkdir(parents=True)
    (external_dir / "coldkey").write_text("SECRET", encoding="utf-8")
    (external_dir / "hotkeys" / "val_hk").write_text('{"secretPhrase":"..."}', encoding="utf-8")
    sym_wallets = tmp_path / "sym_wallets"
    sym_wallets.mkdir()
    (sym_wallets / "val_main").symlink_to(external_dir)
    sym_res = preflight.check_weights_wallet_hotkey_only(env, wallets_dir=sym_wallets)
    assert sym_res.ok is False
    assert "symlink" in sym_res.detail

    # Symlinked wallets_dir root itself must fail
    root_link = tmp_path / "wallets_link"
    root_link.symlink_to(wallets)
    assert preflight.check_weights_wallet_hotkey_only(env, wallets_dir=root_link).ok is False

    # Unreadable subdirectory during os.walk must fail (not silently skip)
    real_walk = os.walk

    def _walk_with_err(top, **kwargs):
        onerror = kwargs.get("onerror")
        if onerror is not None:
            onerror(PermissionError(13, "Permission denied", str(wallets / "other_wallet")))
        yield from real_walk(top, **kwargs)

    monkeypatch.setattr(preflight.os, "walk", _walk_with_err)
    unreadable_res = preflight.check_weights_wallet_hotkey_only(env, wallets_dir=wallets)
    assert unreadable_res.ok is False
    assert "other_wallet" in unreadable_res.detail


def test_check_mainnet_launch_readiness() -> None:
    owner_coldkey = "5F4F8jJ4SXSe7s3Yt1gybFPJm49xAX3zHr2xk4iz7RVZnxnR"
    trusted = {"finney": frozenset({owner_coldkey})}

    good_env = {
        "RADIANT_NETWORK": "finney",
        "RADIANT_NETUID": "42",
        "RADIANT_FEE_RECIPIENT": owner_coldkey,
        "DATAHIVE_API_BASE": "https://api.datahive.ai/api",
        "DATAHIVE_API_KEY": "prod-key",
        "DATAHIVE_MAX_RPM": "55",
    }
    good = preflight.check_mainnet_launch_readiness(good_env, trusted_recipients=trusted)
    assert all(r.ok for r in good), good

    # Wrong network, unpinned recipient, staging DataHive URL, empty key, uncapped RPM
    bad_env = {
        "RADIANT_NETWORK": "test",
        "RADIANT_NETUID": "706",
        "RADIANT_FEE_RECIPIENT": "5UnpinnedColdkey",
        "DATAHIVE_API_BASE": "https://api-stg.datahive.ai/api",
        "DATAHIVE_API_KEY": "",
        "DATAHIVE_MAX_RPM": "0",
    }
    by_name = {r.name: r for r in preflight.check_mainnet_launch_readiness(bad_env, trusted_recipients=trusted)}
    assert by_name["mainnet_network"].ok is False
    assert by_name["mainnet_fee_recipient"].ok is False
    assert by_name["mainnet_datahive_url"].ok is False
    assert by_name["mainnet_datahive_key"].ok is False
    assert by_name["mainnet_datahive_rpm"].ok is False

    # Plain HTTP URL rejected even if hostname looks like production
    http_env = dict(good_env, DATAHIVE_API_BASE="http://api.datahive.ai/api")
    http_by_name = {r.name: r for r in preflight.check_mainnet_launch_readiness(http_env, trusted_recipients=trusted)}
    assert http_by_name["mainnet_datahive_url"].ok is False


class _FakeNeonClient:
    def __init__(
        self,
        *,
        retention_s: int = 86400,
        branches: list[dict[str, Any]] | None = None,
        endpoints: dict[str, list[dict[str, Any]]] | None = None,
    ) -> None:
        self._retention_s = retention_s
        self._branches = branches or [
            {"id": "br-prod-1", "name": "production", "current_state": "ready"},
            {"id": "br-stg-1", "name": "r8-staging", "current_state": "ready"},
        ]
        self._endpoints = endpoints or {
            "br-prod-1": [{"id": "ep-prod-1", "host": "ep-prod-abc.us-east-2.aws.neon.tech"}],
            "br-stg-1": [{"id": "ep-stg-1", "host": "ep-stg-xyz.us-east-2.aws.neon.tech"}],
        }

    def get_project(self, project_id: str) -> dict[str, Any]:
        return {"id": project_id, "history_retention_seconds": self._retention_s}

    def list_branches(self, project_id: str) -> list[dict[str, Any]]:
        return list(self._branches)

    def list_branch_endpoints(self, project_id: str, branch_id: str) -> list[dict[str, Any]]:
        return list(self._endpoints.get(branch_id, []))


def test_check_neon_production(tmp_path: Path) -> None:
    cli = _FakeNeonClient(retention_s=7 * 86400)

    # Direct host on production branch passes
    ok_direct = preflight.check_neon_production(
        {
            "NEON_PROJECT_ID": "proj-1",
            "RADIANT_DATABASE_URL": "postgresql://owner:pw@ep-prod-abc.us-east-2.aws.neon.tech/neondb?sslmode=require",
        },
        expected_branch="production",
        min_pitr_seconds=86400,
        client=cli,
    )
    assert all(r.ok for r in ok_direct), ok_direct

    # Pooled twin (-pooler) on production branch also passes
    ok_pooled = preflight.check_neon_production(
        {
            "NEON_PROJECT_ID": "proj-1",
            "RADIANT_DATABASE_URL": "postgresql://radiant_api:pw@ep-prod-abc-pooler.us-east-2.aws.neon.tech/neondb?sslmode=require",
        },
        expected_branch="production",
        min_pitr_seconds=86400,
        client=cli,
    )
    assert all(r.ok for r in ok_pooled), ok_pooled

    # Multi-file daemon env validation catches a staging pooled URL even when admin.env targets production
    api_env = tmp_path / "api.env"
    api_env.write_text(
        "RADIANT_DATABASE_URL='postgresql://radiant_api:pw@ep-stg-xyz-pooler.us-east-2.aws.neon.tech/neondb?sslmode=require'\n",
        encoding="utf-8",
    )
    worker_env = tmp_path / "worker.env"
    worker_env.write_text(
        "RADIANT_DATABASE_URL='postgresql://radiant_worker:pw@ep-prod-abc-pooler.us-east-2.aws.neon.tech/neondb?sslmode=require'\n",
        encoding="utf-8",
    )
    multi = {
        r.name: r
        for r in preflight.check_neon_production(
            {
                "NEON_PROJECT_ID": "proj-1",
                "RADIANT_DATABASE_URL": "postgresql://owner:pw@ep-prod-abc.us-east-2.aws.neon.tech/neondb?sslmode=require",
            },
            expected_branch="production",
            min_pitr_seconds=86400,
            db_env_files=[api_env, worker_env],
            client=cli,
        )
    }
    assert multi["neon_db_target"].ok is True
    assert multi["neon_db_target:worker.env"].ok is True
    assert multi["neon_db_target:api.env"].ok is False

    # Pointing RADIANT_DATABASE_URL at staging endpoint fails neon_db_target
    wrong_host = {
        r.name: r
        for r in preflight.check_neon_production(
            {
                "NEON_PROJECT_ID": "proj-1",
                "RADIANT_DATABASE_URL": "postgresql://owner:pw@ep-stg-xyz.us-east-2.aws.neon.tech/neondb?sslmode=require",
            },
            expected_branch="production",
            min_pitr_seconds=86400,
            client=cli,
        )
    }
    assert wrong_host["neon_pitr"].ok is True
    assert wrong_host["neon_branch"].ok is True
    assert wrong_host["neon_db_target"].ok is False

    # libpq destination overrides (?host=, ?hostaddr=, ?service=, multi-host) must fail
    for override_url in (
        "postgresql://owner:pw@ep-prod-abc.us-east-2.aws.neon.tech/neondb?host=ep-stg-xyz.us-east-2.aws.neon.tech",
        "postgresql://owner:pw@ep-prod-abc.us-east-2.aws.neon.tech/neondb?hostaddr=198.51.100.1",
        "postgresql://owner:pw@ep-prod-abc.us-east-2.aws.neon.tech/neondb?service=staging",
        "postgresql://owner:pw@ep-prod-abc.us-east-2.aws.neon.tech,ep-stg-xyz.us-east-2.aws.neon.tech/neondb",
    ):
        res = {
            r.name: r
            for r in preflight.check_neon_production(
                {"NEON_PROJECT_ID": "proj-1", "RADIANT_DATABASE_URL": override_url},
                expected_branch="production",
                min_pitr_seconds=86400,
                client=cli,
            )
        }
        assert res["neon_db_target"].ok is False, override_url

    # Disabled / insufficient PITR fails neon_pitr
    low_pitr = {
        r.name: r
        for r in preflight.check_neon_production(
            {"NEON_PROJECT_ID": "proj-1"},
            expected_branch="production",
            min_pitr_seconds=86400,
            client=_FakeNeonClient(retention_s=3600),
        )
    }
    assert low_pitr["neon_pitr"].ok is False


def test_preflight_skip_systemd_timers(monkeypatch) -> None:
    checked: list[str] = []

    def _fake_check(units=preflight.DEFAULT_SYSTEMD_UNITS, **_kw):
        checked.extend(units)
        return [preflight.CheckResult(f"systemd:{u}", True, "active") for u in units]

    monkeypatch.setattr(preflight, "check_systemd_units", _fake_check)
    preflight.run_preflight(
        env={"RADIANT_NETWORK": "test", "RADIANT_NETUID": "706"},
        check_systemd=True,
        skip_systemd_timers=True,
    )
    assert tuple(checked) == preflight.DEFAULT_SYSTEMD_DAEMONS
    assert "radiant-usage-audit.timer" not in checked
    assert "radiant-db-backup.timer" not in checked


def test_campaign_draw_uac_forwards_max_rpm_and_records_attempts(tmp_path: Path, monkeypatch) -> None:
    captured: dict[str, Any] = {}

    class _FakeClient:
        def __init__(self, base, api_key, *, mode="spec", timeout_s=60.0, max_rpm=0):
            captured["base"] = base
            captured["max_rpm"] = max_rpm
            self.base_url = base
            self.last_list_pages = 3
            self.last_list_http_attempts = 4

        def list_all_files(self, *, date=None, page_size=1000):
            return []

    monkeypatch.setattr(campaign_draw_uac, "DataHiveClient", _FakeClient)
    monkeypatch.setenv("DATAHIVE_API_KEY", "test-key")
    monkeypatch.setenv("RADIANT_FEE_RECIPIENT", "5F4F8jJ4SXSe7s3Yt1gybFPJm49xAX3zHr2xk4iz7RVZnxnR")
    out_json = tmp_path / "uac.json"
    campaign_draw_uac.main(
        [
            "--manifest",
            str(MAINNET_MANIFEST),
            "--base",
            "https://api.datahive.example/api",
            "--max-rpm",
            "55",
            "--json-out",
            str(out_json),
        ]
    )
    assert captured["max_rpm"] == 55
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["list_pages"] == 3
    assert report["list_http_attempts"] == 4


def test_usage_audit_operator_reconciliation_extract_and_idempotency(tmp_path: Path) -> None:
    uat_path = tmp_path / "datahive-uat.json"
    uat_path.write_text(
        json.dumps(
            {
                "base_url": "https://api.datahive.example/api",
                "ran_at": "2026-12-15T20:00:00Z",
                "results": [
                    {"step_id": "1.1", "section": "1. Access", "title": "GET /dates without x-api-key", "http_status": 401},
                    {"step_id": "2.1", "section": "2. Listing", "title": "GET /files (page=1)", "http_status": 200},
                    {"step_id": "2.4", "section": "2. Listing", "title": "GET /files?condition=covid", "http_status": 400},
                    {
                        "step_id": "2.8",
                        "section": "2. Listing",
                        "title": "GET /metadata/study-1.png",
                        "http_status": 200,
                        "output": {"image_file": "study-1.png", "findings": []},
                    },
                    # Non-read-only serve step must NEVER be reconciled
                    {"step_id": "3.1", "section": "3. Download", "title": "GET /files/study-1.png/url", "http_status": 200},
                ],
            }
        ),
        encoding="utf-8",
    )
    uac_path = tmp_path / "campaign-draw-uac.json"
    uac_path.write_text(
        json.dumps({"ran_at": "2026-12-15T20:01:00Z", "list_pages": 2, "list_http_attempts": 3}),
        encoding="utf-8",
    )

    uat_events, _ = usage_audit.extract_operator_read_only_events(json.loads(uat_path.read_text()))
    assert uat_events == [("listed", None), ("listed", None), ("metadata_read", "study-1.png")]
    uac_events, _ = usage_audit.extract_operator_read_only_events(json.loads(uac_path.read_text()))
    assert uac_events == [("listed", None), ("listed", None), ("listed", None)]

    # Verify idempotent DB recording via lightweight fake connection
    stored: list[dict[str, Any]] = []

    class _FakeCursor:
        def __init__(self, row: Any = None) -> None:
            self._row = row

        def fetchone(self) -> Any:
            return self._row

    class _FakeConn:
        def transaction(self):
            return nullcontext()

        def execute(self, sql: str, params: tuple[Any, ...] = ()):
            if "WHERE detail->>'report_sha256'" in sql:
                digest = params[0]
                match = next((r for r in stored if r["detail"]["report_sha256"] == digest), None)
                return _FakeCursor({"exists": 1} if match else None)
            if "INSERT INTO datahive_fetch_log" in sql:
                at, ev_type, fname, detail_jsonb = params
                stored.append(
                    {"at": at, "event_type": ev_type, "filename": fname, "detail": detail_jsonb.obj}
                )
            return _FakeCursor()

    conn = _FakeConn()
    first = usage_audit.record_operator_reports(conn, [uat_path, uac_path])
    assert first == 6
    # Second call with same reports must be a no-op (deduplicated by report_sha256)
    second = usage_audit.record_operator_reports(conn, [uat_path, uac_path])
    assert second == 0

    # Reconciling matching remote events produces 0 findings, while an unrelated download still triggers a breach
    remote_ok = [
        {"type": "listed", "ip": "203.0.113.10", "status": 200} for _ in range(5)
    ] + [{"type": "metadata_read", "filename": "study-1.png", "ip": "203.0.113.10", "status": 200}]
    assert usage_audit.reconcile_usage_events(remote_ok, stored, expected_ip="203.0.113.10") == []

    remote_breach = remote_ok + [{"type": "downloaded", "filename": "study-1.png", "ip": "203.0.113.10"}]
    findings = usage_audit.reconcile_usage_events(remote_breach, stored, expected_ip="203.0.113.10")
    assert len(findings) == 1
    assert findings[0].code == "UNEXPECTED_DOWNLOAD"


def test_mainnet_manifest_fixture_valid_and_pinned(monkeypatch) -> None:
    monkeypatch.setenv("RADIANT_FEE_RECIPIENT", "5F4F8jJ4SXSe7s3Yt1gybFPJm49xAX3zHr2xk4iz7RVZnxnR")
    manifest = load_manifest_file(MAINNET_MANIFEST)
    assert manifest.campaign_id == "mainnet-cxr-001"
    assert manifest.manifest_hash == MAINNET_MANIFEST_HASH
    assert manifest.warnings == []
    assert manifest.pinned["scoring_rule"]["name"] == "weighted_quality_speed_cost_v2"
    assert manifest.pinned["scoring_rule"]["min_crown_quality"] == 0.25
    assert manifest.pinned["scoring_rule"]["pricing_version"] == "modal-sandbox-v2"
    assert manifest.pinned["emission_rule"]["decay_blocks"] == 28800
    assert manifest.pinned["rounds"]["round_sample_size"] == 100
    assert manifest.pinned["hardware"]["allowed_gpus"] == ["L40S", "T4"]


def test_r8_3_exit_gate_script_syntax() -> None:
    script = REPO_ROOT / "scripts" / "r8_3_exit_gate.sh"
    assert script.is_file()
    proc = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
