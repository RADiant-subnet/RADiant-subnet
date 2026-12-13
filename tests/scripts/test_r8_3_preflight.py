"""Unit tests for R8.3 mainnet cutover preflight guards, Neon checks, and mainnet manifest."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

from campaign.manifest import load_manifest_file
from scripts import preflight

REPO_ROOT = Path(__file__).resolve().parents[2]
MAINNET_MANIFEST = REPO_ROOT / "campaign" / "fixtures" / "mainnet-cxr-001.json"
MAINNET_MANIFEST_HASH = "sha256:13f01c4d06ad42f2cf2cc38330692cb64e3e7b28fe07cf85fed11926eeb3be4d"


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


def test_check_weights_wallet_hotkey_only(tmp_path: Path) -> None:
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


def test_check_neon_production() -> None:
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


def test_mainnet_manifest_fixture_valid_and_pinned(monkeypatch) -> None:
    monkeypatch.setenv("RADIANT_FEE_RECIPIENT", "5F4F8jJ4SXSe7s3Yt1gybFPJm49xAX3zHr2xk4iz7RVZnxnR")
    manifest = load_manifest_file(MAINNET_MANIFEST)
    assert manifest.campaign_id == "mainnet-cxr-001"
    assert manifest.manifest_hash == MAINNET_MANIFEST_HASH
    assert manifest.warnings == []
    assert manifest.pinned["scoring_rule"]["pricing_version"] == "modal-sandbox-v2"
    assert manifest.pinned["rounds"]["round_sample_size"] == 100
    assert manifest.pinned["hardware"]["allowed_gpus"] == ["L40S", "T4"]


def test_r8_3_exit_gate_script_syntax() -> None:
    script = REPO_ROOT / "scripts" / "r8_3_exit_gate.sh"
    assert script.is_file()
    proc = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
