"""Unit tests for scripts/bootstrap_systemd_env.py and R8.2 scripts/preflight.py additions."""

from __future__ import annotations

import os
import stat
import subprocess
from pathlib import Path

import pytest

from db.connection import is_pooled_url
from scripts import bootstrap_systemd_env, preflight


def _sample_env() -> dict[str, str]:
    return {
        "RADIANT_NETWORK": "test",
        "RADIANT_NETUID": "706",
        "RADIANT_DB_READONLY_PASSWORD": "pw_ro",
        "RADIANT_DB_API_PASSWORD": "pw_api",
        "RADIANT_DB_WATCHER_PASSWORD": "pw_watcher",
        "RADIANT_DB_WORKER_PASSWORD": "pw_worker",
        "RADIANT_DB_ROUND_WORKER_PASSWORD": "pw_rw",
        "RADIANT_DB_WEIGHTS_PASSWORD": "pw_weights",
        "RADIANT_FEE_RECIPIENT": "5FeeRecipient11111111111111111111111111111111111",
        "RADIANT_S3_ENDPOINT_URL": "https://s3.hippius.com",
        "RADIANT_S3_REGION": "decentralized",
        "RADIANT_S3_BUCKET": "radiant-subnet",
        "RADIANT_S3_ACCESS_KEY": "s3_ak",
        "RADIANT_S3_SECRET_KEY": "s3_sk",
        "DATAHIVE_API_BASE": "https://api-stg.example.invalid/api",
        "DATAHIVE_API_KEY": "dh_secret_key",
        "DATAHIVE_API_MODE": "spec",
        "RADIANT_VALIDATOR_EGRESS_IP": "203.0.113.10",
        "RADIANT_AUDIT_HMAC_SECRET": "hmac_secret",
        "RADIANT_SHUFFLE_SECRET": "shuffle_secret",
        "MODAL_TOKEN_ID": "ak-modal",
        "MODAL_TOKEN_SECRET": "as-modal",
        "HF_PIN_ORG": "radiant-bittensor",
        "HF_PIN_TOKEN": "hf_secret",
        "RADIANT_BURN_UID": "7",
        "RADIANT_BURN_HOTKEY": "5BurnHotkey1111111111111111111111111111111111111",
        "RADIANT_VALIDATOR_WALLET": "val_wallet",
        "RADIANT_VALIDATOR_HOTKEY": "val_hotkey",
        "RADIANT_ALERT_WEBHOOK_URL": "https://hooks.slack.com/services/T/B/X",
    }


def test_bootstrap_systemd_env_isolation_and_bash_parseability(tmp_path: Path):
    direct = "postgresql://neondb_owner:ownerpw@ep-test.eu-west-2.aws.neon.tech/neondb?channel_binding=require&sslmode=require"
    pooled = "postgresql://neondb_owner:ownerpw@ep-test-pooler.eu-west-2.aws.neon.tech/neondb?channel_binding=require&sslmode=require"

    files = bootstrap_systemd_env.build_systemd_envs(
        _sample_env(),
        owner_direct_url=direct,
        owner_pooled_url=pooled,
        api_site="api.radiant.example",
    )
    assert set(files.keys()) == {
        "admin.env", "api.env", "watcher.env", "worker.env",
        "round-worker.env", "weights.env", "backup.env", "alerts.env", "caddy.env",
    }

    by_file = {name: dict(pairs) for name, pairs in files.items()}

    # Direct vs pooled DB URL guarantees + automatic sslmode=verify-full&sslrootcert=system upgrade
    assert not is_pooled_url(by_file["admin.env"]["RADIANT_DATABASE_URL"])
    assert "neondb_owner:ownerpw@" in by_file["admin.env"]["RADIANT_DATABASE_URL"]
    assert "sslmode=verify-full" in by_file["admin.env"]["RADIANT_DATABASE_URL"]
    assert "sslrootcert=system" in by_file["admin.env"]["RADIANT_DATABASE_URL"]
    assert not is_pooled_url(by_file["backup.env"]["RADIANT_DATABASE_URL"])
    assert "radiant_readonly:pw_ro@" in by_file["backup.env"]["RADIANT_DATABASE_URL"]
    assert "sslmode=verify-full" in by_file["backup.env"]["RADIANT_DATABASE_URL"]
    assert "sslrootcert=system" in by_file["backup.env"]["RADIANT_DATABASE_URL"]

    for svc, role in (
        ("api.env", "radiant_api"),
        ("watcher.env", "radiant_watcher"),
        ("worker.env", "radiant_worker"),
        ("round-worker.env", "radiant_round_worker"),
        ("weights.env", "radiant_weights"),
    ):
        url = by_file[svc]["RADIANT_DATABASE_URL"]
        assert is_pooled_url(url), f"{svc} must use pooled Neon URL"
        assert f"{role}:" in url
        assert "sslmode=verify-full" in url
        assert "sslrootcert=system" in url
        assert "sslmode=require" not in url

    # Secret isolation: forbidden keys never present
    for fname, forbidden in bootstrap_systemd_env.FORBIDDEN_KEYS.items():
        assert not (set(by_file[fname].keys()) & forbidden), f"{fname} leaked forbidden keys"

    # Write 0600 files and verify bash `source` parses every URL containing `&` cleanly
    etc_dir = tmp_path / "etc-radiant"
    written = bootstrap_systemd_env.write_env_files(etc_dir, files)
    assert len(written) == 9
    assert stat.S_IMODE(os.stat(etc_dir).st_mode) == 0o700
    for path in written:
        assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
        proc = subprocess.run(
            ["bash", "-c", f"set -euo pipefail; set -a; source {path}; set +a"],
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, f"{path.name} failed bash source: {proc.stderr}"


def test_bootstrap_get_defaults_and_exact_roundtrip_escaping(tmp_path: Path):
    # _get returns the declared default when the variable is absent or blank.
    assert bootstrap_systemd_env._get({}, "NEON_BRANCH", "r8-staging") == "r8-staging"
    assert bootstrap_systemd_env._get({"NEON_BRANCH": "   "}, "NEON_BRANCH", "r8-staging") == "r8-staging"
    assert bootstrap_systemd_env._get({"NEON_BRANCH": "prod"}, "NEON_BRANCH", "r8-staging") == "prod"

    # Tricky credentials with backslashes, backticks, quotes, $, and & round-trip
    # identically through both Bash `source` and systemd EnvironmentFile= parsing.
    from ops.alerts import load_alert_env_file

    tricky_values = {
        "RADIANT_ALERT_WEBHOOK_URL": 'https://hooks.example.invalid/a\\b`id`$\'q\'"d"\\"e\\$&x=1',
        "RADIANT_NETWORK": r"abc\def",
        "RADIANT_NETUID": "a`uname`b",
        "RADIANT_ALERT_WEBHOOK_FORMAT": "auto&strict",
    }
    env_path = tmp_path / "tricky.env"
    env_path.write_text(
        bootstrap_systemd_env.render_env_file("# test", list(tricky_values.items())),
        encoding="utf-8",
    )

    # 1) Verify exact values via Bash `source`
    for key, expected in tricky_values.items():
        out = subprocess.check_output(
            ["bash", "-c", f"set -euo pipefail; set -a; source {env_path}; printf '%s' \"${{{key}}}\""],
            text=True,
        )
        assert out == expected, f"Bash round-trip mismatch for {key}: got {out!r}, expected {expected!r}"

    # 2) Verify exact values via systemd EnvironmentFile= unescaping rules
    parsed_systemd = load_alert_env_file(env_path)
    assert parsed_systemd == tricky_values


def test_preflight_r8_2_datahive_and_systemd_checks():
    bad = preflight.check_datahive_config({
        "RADIANT_NETWORK": "finney",
        "RADIANT_NETUID": "99",
        "DATAHIVE_API_MODE": "demo",
        "RADIANT_VALIDATOR_EGRESS_IP": "2001:db8::1",
        "DATAHIVE_MAX_RPM": "0",
    })
    by_name = {r.name: r for r in bad}
    assert by_name["datahive_mode"].ok is False
    assert by_name["validator_egress_ip"].ok is False
    assert by_name["datahive_max_rpm"].ok is False

    good = preflight.check_datahive_config({
        "RADIANT_NETWORK": "finney",
        "RADIANT_NETUID": "99",
        "DATAHIVE_API_MODE": "spec",
        "RADIANT_VALIDATOR_EGRESS_IP": "203.0.113.10",
        "DATAHIVE_MAX_RPM": "55",
    })
    assert all(r.ok for r in good)

    sys_ok = preflight.check_systemd_units(
        units=("radiant-api.service", "radiant-db-backup.timer"),
        is_active_fn=lambda _u: (True, "active"),
    )
    assert all(r.ok for r in sys_ok)

    sys_bad = preflight.check_systemd_units(
        units=("radiant-api.service", "radiant-weights.service"),
        is_active_fn=lambda u: (u == "radiant-api.service", "active" if u == "radiant-api.service" else "failed"),
    )
    assert sys_bad[0].ok is True
    assert sys_bad[1].ok is False


def test_preflight_checks_database_tls_and_systemd_units_unset_proxy_env():
    bad_db = preflight.check_config_safety({
        "RADIANT_NETWORK": "test",
        "RADIANT_NETUID": "292",
        "RADIANT_DATABASE_URL": "postgresql://u:p@ep-test.us-east-2.aws.neon.tech/neondb?sslmode=require",
    })
    by_name = {r.name: r for r in bad_db}
    assert by_name["database_tls"].ok is False

    bad_dsn = preflight.check_config_safety({
        "RADIANT_NETWORK": "test",
        "RADIANT_NETUID": "292",
        "RADIANT_DATABASE_URL": "not-a-dsn-secretpw123",
    })
    bad_dsn_res = {r.name: r for r in bad_dsn}["database_tls"]
    assert bad_dsn_res.ok is False
    assert "secretpw123" not in bad_dsn_res.detail

    good_db = preflight.check_config_safety({
        "RADIANT_NETWORK": "test",
        "RADIANT_NETUID": "292",
        "RADIANT_DATABASE_URL": "postgresql://u:p@ep-test.us-east-2.aws.neon.tech/neondb?channel_binding=require&sslmode=verify-full&sslrootcert=system",
    })
    assert {r.name: r for r in good_db}["database_tls"].ok is True

    repo_root = Path(__file__).resolve().parents[2]
    required_unset = {
        "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY",
        "http_proxy", "https_proxy", "all_proxy",
        "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE",
        "SSL_CERT_FILE", "SSL_CERT_DIR", "AWS_CA_BUNDLE",
    }
    service_files = sorted((repo_root / "ops" / "systemd").rglob("radiant-*.service"))
    assert service_files
    for unit in service_files:
        text = unit.read_text(encoding="utf-8")
        unset_lines = [line.split("=", 1)[1] for line in text.splitlines() if line.startswith("UnsetEnvironment=")]
        assert unset_lines, f"{unit.name} is missing UnsetEnvironment= proxy/CA guard"
        unset_vars = set(" ".join(unset_lines).split())
        assert required_unset <= unset_vars, f"{unit.name} missing unset vars: {required_unset - unset_vars}"

    env_examples = sorted((repo_root / "ops" / "systemd" / "env").glob("*.env.example"))
    assert env_examples
    for ex in env_examples:
        text = ex.read_text(encoding="utf-8")
        if "RADIANT_DATABASE_URL=" in text:
            assert "sslmode=verify-full" in text, f"{ex.name} should use sslmode=verify-full"
            assert "sslrootcert=system" in text, f"{ex.name} should include sslrootcert=system"
            assert "sslmode=require" not in text, f"{ex.name} still references sslmode=require"
