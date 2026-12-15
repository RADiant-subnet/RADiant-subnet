"""Operator launch & deployment preflight checks (R7.5 / R8).

Verifies safety and infrastructure invariants before starting or upgrading a
production validator stack:
  1. Config & mainnet safety guards (burn UID / burn hotkey, API rate limits)
  2. Caddyfile edge hardening (request_body limit + security headers)
  3. Hippius AMD SEV-SNP CVM hardware attestation (when --cvm-id / HIPPIUS_VM_ID is set)
  4. Optional RAM-only tmpfs mount verification for scratch directories
  5. Optional swap-off verification (--require-no-swap) and hotkey-only weights wallet check (--check-weights-wallet)
  6. Optional database migration + round_evidence_items view parity check
  7. Optional Neon production branch, PITR retention, and DB endpoint parity check (--check-neon-branch)
  8. Optional mainnet (finney) launch readiness check (--check-mainnet: fee recipient pinned in SDK, production HTTPS DataHive)
  9. Optional live API /health + /v1/info network/netuid parity check

Usage:
    uv run --extra validator python -m scripts.preflight
    uv run --extra validator python -m scripts.preflight --cvm-id hipc-... --check-db --api-url https://api.joinradiant.app
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import os
import shlex
import subprocess
import sys
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import config
from db import connection, migrate
from radiant_sdk.submit import TRUSTED_FEE_RECIPIENTS
from scripts.check_neon import NeonClient
from scripts.datahive_uat import looks_like_production
from scripts.hippius_vm import DEFAULT_API_BASE, HippiusClient, is_attested

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WEIGHTS_WALLETS_DIR = Path("/var/lib/radiant/weights/.bittensor/wallets")
DEFAULT_SYSTEMD_DAEMONS = (
    "radiant-api.service",
    "radiant-watcher.service",
    "radiant-worker.service",
    "radiant-round-worker.service",
    "radiant-weights.service",
    "caddy.service",
)
DEFAULT_SYSTEMD_TIMERS = (
    "radiant-usage-audit.timer",
    "radiant-db-backup.timer",
)
DEFAULT_SYSTEMD_UNITS = DEFAULT_SYSTEMD_DAEMONS + DEFAULT_SYSTEMD_TIMERS


@dataclass(frozen=True)
class CheckResult:
    name: str
    ok: bool
    detail: str


def check_config_safety(
    env: Mapping[str, str] | None = None,
    *,
    allow_default_burn_uid: bool = False,
) -> list[CheckResult]:
    results: list[CheckResult] = []
    try:
        s = config.Settings.from_env(env)
    except Exception as exc:
        return [CheckResult("config", False, f"invalid settings: {exc}")]

    results.append(CheckResult("config", True, f"network={s.network} netuid={s.netuid}"))

    if s.network == "finney":
        if not s.burn_hotkey:
            results.append(
                CheckResult(
                    "burn_hotkey",
                    False,
                    "RADIANT_BURN_HOTKEY must be set on finney so weights.loop verifies burn UID ownership",
                )
            )
        else:
            results.append(CheckResult("burn_hotkey", True, f"pinned ({s.burn_hotkey[:8]}...)"))
        if s.burn_uid == 0 and not allow_default_burn_uid:
            results.append(
                CheckResult(
                    "burn_uid",
                    False,
                    "RADIANT_BURN_UID is still placeholder 0 on finney; set owner UID or pass --allow-default-burn-uid",
                )
            )
        else:
            results.append(CheckResult("burn_uid", True, f"burn_uid={s.burn_uid}"))
    else:
        results.append(CheckResult("burn_uid", True, f"network={s.network}, burn_uid={s.burn_uid}"))

    if s.api_rate_limit_read_per_min > 0 and s.api_rate_limit_write_per_min > 0:
        results.append(
            CheckResult(
                "api_rate_limit",
                True,
                f"read={s.api_rate_limit_read_per_min}/min write={s.api_rate_limit_write_per_min}/min",
            )
        )
    else:
        results.append(
            CheckResult(
                "api_rate_limit",
                False,
                f"rate limits disabled (read={s.api_rate_limit_read_per_min}, write={s.api_rate_limit_write_per_min})",
            )
        )
    return results


def check_caddyfile(path: Path | None = None) -> CheckResult:
    target = path or (REPO_ROOT / "Caddyfile")
    if not target.is_file():
        return CheckResult("caddyfile", False, f"missing {target}")
    text = target.read_text(encoding="utf-8")
    required = ("request_body", "max_size", "X-Content-Type-Options", "X-Real-IP")
    missing = [tok for tok in required if tok not in text]
    if missing:
        return CheckResult("caddyfile", False, f"missing hardening directives: {', '.join(missing)}")
    return CheckResult("caddyfile", True, "stock Caddy v2 body-size limit, security headers, and X-Real-IP present")


def check_cvm_attestation(
    vm_id: str,
    *,
    token: str = "",
    account: str = "",
    api_base: str = DEFAULT_API_BASE,
    client: Any | None = None,
) -> CheckResult:
    if not vm_id:
        return CheckResult("cvm_attestation", False, "vm_id is empty")
    try:
        cli = client or HippiusClient(token=token, base_url=api_base, account=account)
        att = cli.attestation(vm_id)
        ok, summary = is_attested(att)
        return CheckResult("cvm_attestation", ok, f"vm={vm_id} verdict={summary}")
    except Exception as exc:
        return CheckResult("cvm_attestation", False, f"vm={vm_id} attestation check error: {exc}")


def check_tmpfs_mount(scratch_dir: str, *, proc_mounts_path: Path = Path("/proc/mounts")) -> CheckResult:
    """Verify ``scratch_dir`` sits on a RAM-backed ``tmpfs`` mount (Linux CVMs)."""
    if not proc_mounts_path.is_file():
        return CheckResult("tmpfs_scratch", False, f"{proc_mounts_path} unavailable on this OS")
    target = Path(scratch_dir).resolve()
    best_mount: tuple[int, str] | None = None
    for line in proc_mounts_path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        mount_point, fstype = parts[1], parts[2]
        mp = Path(mount_point)
        try:
            target.relative_to(mp)
        except ValueError:
            continue
        depth = len(mp.parts)
        if best_mount is None or depth > best_mount[0]:
            best_mount = (depth, fstype)
    if best_mount is None:
        return CheckResult("tmpfs_scratch", False, f"no mount entry matched {target}")
    if best_mount[1] != "tmpfs":
        return CheckResult("tmpfs_scratch", False, f"{target} is mounted on {best_mount[1]!r}, expected 'tmpfs'")
    return CheckResult("tmpfs_scratch", True, f"{target} is mounted on tmpfs")


def check_swap_disabled(*, proc_swaps_path: Path = Path("/proc/swaps")) -> CheckResult:
    """Verify the host has no active swap devices so tmpfs scratch cannot spill to disk."""
    if not proc_swaps_path.is_file():
        return CheckResult("swap_disabled", False, f"{proc_swaps_path} unavailable on this OS")
    lines = [line.strip() for line in proc_swaps_path.read_text(encoding="utf-8", errors="replace").splitlines() if line.strip()]
    active = [line.split()[0] for line in lines[1:] if line.split()]
    if active:
        return CheckResult(
            "swap_disabled",
            False,
            f"active swap detected ({', '.join(active)}); run `sudo swapoff -a` and remove swap entries from /etc/fstab",
        )
    return CheckResult("swap_disabled", True, "no active swap devices")


def _is_private_coldkey_filename(name: str) -> bool:
    lower = name.lower()
    if lower in ("coldkeypub.txt", "coldkeypub"):
        return False
    if lower.endswith("pub.txt"):
        return False
    return lower == "coldkey" or lower.startswith("coldkey.") or lower.startswith("coldkey_") or lower.startswith("coldkey-")


def check_weights_wallet_hotkey_only(
    env: Mapping[str, str] | None = None,
    *,
    wallets_dir: Path = DEFAULT_WEIGHTS_WALLETS_DIR,
) -> CheckResult:
    """Verify radiant-weights holds the configured hotkey and NO private coldkey."""
    e = os.environ if env is None else env
    s = config.Settings.from_env(e)
    wallet_name = s.validator_wallet_name.strip()
    hotkey_name = s.validator_wallet_hotkey.strip()
    if not wallet_name or not hotkey_name:
        return CheckResult(
            "weights_wallet",
            False,
            "RADIANT_VALIDATOR_WALLET and RADIANT_VALIDATOR_HOTKEY must be set",
        )
    if (
        Path(wallet_name).name != wallet_name
        or Path(hotkey_name).name != hotkey_name
        or wallet_name in (".", "..")
        or hotkey_name in (".", "..")
    ):
        return CheckResult("weights_wallet", False, "wallet or hotkey name contains path separators")
    if wallets_dir.is_symlink():
        return CheckResult("weights_wallet", False, f"wallets directory must not be a symlink: {wallets_dir}")
    if not wallets_dir.is_dir():
        return CheckResult("weights_wallet", False, f"wallets directory missing: {wallets_dir}")

    symlinks: list[str] = []
    private_coldkeys: list[str] = []
    unreadable: list[str] = []

    def _on_walk_error(exc: OSError) -> None:
        bad_path = getattr(exc, "filename", None) or str(exc)
        try:
            rel_bad = str(Path(bad_path).relative_to(wallets_dir))
        except Exception:
            rel_bad = str(bad_path)
        unreadable.append(f"{rel_bad} ({exc.strerror or exc})")

    for dirpath, dirnames, filenames in os.walk(wallets_dir, followlinks=False, onerror=_on_walk_error):
        base = Path(dirpath)
        for name in sorted(dirnames):
            p = base / name
            if p.is_symlink():
                symlinks.append(str(p.relative_to(wallets_dir)))
        for name in sorted(filenames):
            p = base / name
            rel = str(p.relative_to(wallets_dir))
            if p.is_symlink():
                symlinks.append(rel)
            if _is_private_coldkey_filename(name):
                private_coldkeys.append(rel)
    if private_coldkeys:
        return CheckResult(
            "weights_wallet",
            False,
            f"private coldkey file(s) found under {wallets_dir}: {', '.join(sorted(set(private_coldkeys)))}; keep ONLY coldkeypub.txt + hotkeys/",
        )
    if unreadable:
        return CheckResult(
            "weights_wallet",
            False,
            f"could not inspect all directories under {wallets_dir}: {', '.join(sorted(set(unreadable)))}",
        )
    if symlinks:
        return CheckResult(
            "weights_wallet",
            False,
            f"symlink(s) not allowed under {wallets_dir}: {', '.join(sorted(set(symlinks)))}; use plain directories and files only",
        )

    hotkey_file = wallets_dir / wallet_name / "hotkeys" / hotkey_name
    if hotkey_file.is_symlink() or not hotkey_file.is_file():
        return CheckResult("weights_wallet", False, f"validator hotkey file missing: {hotkey_file}")
    return CheckResult("weights_wallet", True, f"hotkey {wallet_name}/{hotkey_name} present and no private coldkey under {wallets_dir}")


def check_mainnet_launch_readiness(
    env: Mapping[str, str] | None = None,
    *,
    trusted_recipients: Mapping[str, frozenset[str]] | None = None,
) -> list[CheckResult]:
    """Verify finney mainnet cutover invariants (netuid, SDK-pinned fee recipient, production DataHive)."""
    e = os.environ if env is None else env
    s = config.Settings.from_env(e)
    trusted = TRUSTED_FEE_RECIPIENTS if trusted_recipients is None else trusted_recipients
    results: list[CheckResult] = []

    if s.network != "finney" or s.netuid <= 0:
        results.append(
            CheckResult(
                "mainnet_network",
                False,
                f"expected RADIANT_NETWORK=finney and RADIANT_NETUID>0, got network={s.network!r} netuid={s.netuid}",
            )
        )
    else:
        results.append(CheckResult("mainnet_network", True, f"finney netuid={s.netuid}"))

    fee_recipient = e.get("RADIANT_FEE_RECIPIENT", "").strip()
    finney_trusted = trusted.get("finney", frozenset())
    if not fee_recipient:
        results.append(CheckResult("mainnet_fee_recipient", False, "RADIANT_FEE_RECIPIENT is not set"))
    elif fee_recipient not in finney_trusted:
        results.append(
            CheckResult(
                "mainnet_fee_recipient",
                False,
                f"RADIANT_FEE_RECIPIENT ({fee_recipient[:10]}...) is not pinned in radiant_sdk.submit.TRUSTED_FEE_RECIPIENTS['finney']",
            )
        )
    else:
        results.append(CheckResult("mainnet_fee_recipient", True, f"pinned in SDK ({fee_recipient[:10]}...)"))

    base = s.datahive_api_base.strip()
    parsed = urllib.parse.urlsplit(base)
    if not base:
        results.append(CheckResult("mainnet_datahive_url", False, "DATAHIVE_API_BASE is not set"))
    elif parsed.scheme.lower() != "https" or not parsed.hostname:
        results.append(CheckResult("mainnet_datahive_url", False, f"DATAHIVE_API_BASE must use https:// on finney, got {base!r}"))
    elif not looks_like_production(base):
        results.append(
            CheckResult(
                "mainnet_datahive_url",
                False,
                f"DATAHIVE_API_BASE ({parsed.hostname}) looks like a non-production/staging host on finney",
            )
        )
    else:
        results.append(CheckResult("mainnet_datahive_url", True, f"production HTTPS host {parsed.hostname}"))

    if not s.datahive_api_key.strip():
        results.append(CheckResult("mainnet_datahive_key", False, "DATAHIVE_API_KEY is not set"))
    else:
        results.append(CheckResult("mainnet_datahive_key", True, "DATAHIVE_API_KEY configured"))

    if s.datahive_max_rpm <= 0 or s.datahive_max_rpm > 60:
        results.append(
            CheckResult(
                "mainnet_datahive_rpm",
                False,
                f"finney requires 1 <= DATAHIVE_MAX_RPM <= 60 (recommended 55), got {s.datahive_max_rpm}",
            )
        )
    else:
        results.append(CheckResult("mainnet_datahive_rpm", True, f"DATAHIVE_MAX_RPM={s.datahive_max_rpm}"))
    return results


_PG_DEST_OVERRIDE_KEYS = frozenset({"host", "hostaddr", "service", "servicefile"})


def _extract_effective_pg_host(db_url: str) -> tuple[str | None, str | None]:
    """Return the verified single effective PostgreSQL hostname, rejecting libpq destination overrides."""
    parsed = urllib.parse.urlsplit(db_url)
    bad_params = sorted({
        k.lower()
        for k, _ in urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
        if k.lower() in _PG_DEST_OVERRIDE_KEYS
    })
    if bad_params:
        return (
            None,
            f"RADIANT_DATABASE_URL must not set libpq destination override parameter(s) ({', '.join(bad_params)})",
        )
    hostport = parsed.netloc.rsplit("@", 1)[-1]
    if "," in hostport:
        return None, "RADIANT_DATABASE_URL must target a single Neon host (multi-host URI rejected)"
    host = (parsed.hostname or "").strip().lower()
    if not host:
        return None, "RADIANT_DATABASE_URL has no hostname"
    return host, None


def _read_db_url_from_env_file(path: Path) -> tuple[str | None, str | None]:
    """Read ONLY ``RADIANT_DATABASE_URL`` from a systemd EnvironmentFile."""
    if not path.is_file():
        return None, f"env file not found: {path}"
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        return None, f"cannot read {path}: {exc}"
    found: str | None = None
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        if k.strip() != "RADIANT_DATABASE_URL":
            continue
        raw_val = v.strip()
        if not raw_val:
            found = ""
            continue
        try:
            tokens = shlex.split(raw_val, posix=True)
            found = tokens[0] if len(tokens) == 1 else raw_val
        except ValueError:
            found = raw_val
    if not found:
        return None, f"RADIANT_DATABASE_URL not set in {path}"
    return found, None


def _neon_endpoint_hosts(endpoints: Sequence[Mapping[str, Any]]) -> set[str]:
    hosts: set[str] = set()
    for ep in endpoints:
        host = str(ep.get("host") or "").strip().lower()
        if not host:
            continue
        hosts.add(host)
        first, sep, rest = host.partition(".")
        if sep and not first.endswith("-pooler"):
            hosts.add(f"{first}-pooler.{rest}")
    return hosts


def check_neon_production(
    env: Mapping[str, str] | None = None,
    *,
    expected_branch: str = "production",
    min_pitr_seconds: int = 86400,
    extra_db_urls: Mapping[str, str] | None = None,
    db_env_files: Sequence[Path] | None = None,
    client: Any | None = None,
) -> list[CheckResult]:
    """Verify Neon branch state, PITR history retention, and DB URL endpoint target(s)."""
    e = os.environ if env is None else env
    project_id = e.get("NEON_PROJECT_ID", "").strip()
    api_key = e.get("NEON_API_KEY", "").strip()
    db_url = e.get("RADIANT_DATABASE_URL", "").strip()

    if not project_id:
        return [CheckResult("neon_project", False, "NEON_PROJECT_ID is not set")]
    if client is None and not api_key:
        return [CheckResult("neon_project", False, "NEON_API_KEY is not set")]

    try:
        cli = client or NeonClient(api_key)
        project = cli.get_project(project_id)
        branches = cli.list_branches(project_id)
    except Exception as exc:
        return [CheckResult("neon_project", False, f"Neon API check failed: {exc}")]

    results: list[CheckResult] = []
    retention = int(project.get("history_retention_seconds") or 0)
    if retention < min_pitr_seconds:
        results.append(
            CheckResult(
                "neon_pitr",
                False,
                f"Neon PITR history_retention_seconds={retention}s is below required {min_pitr_seconds}s",
            )
        )
    else:
        results.append(CheckResult("neon_pitr", True, f"history_retention_seconds={retention}s ({retention // 3600}h)"))

    branch = next((b for b in branches if b.get("name") == expected_branch or b.get("id") == expected_branch), None)
    if branch is None:
        avail = [str(b.get("name") or b.get("id")) for b in branches]
        results.append(CheckResult("neon_branch", False, f"branch {expected_branch!r} not found (available: {avail})"))
        return results

    state = branch.get("current_state")
    if state not in ("ready", "active", None):
        results.append(CheckResult("neon_branch", False, f"branch {expected_branch!r} state={state!r}"))
    else:
        results.append(CheckResult("neon_branch", True, f"branch={branch.get('name')} id={branch.get('id')} state={state or 'ready'}"))

    targets: list[tuple[str, str | None, str | None]] = []
    if db_url:
        targets.append(("neon_db_target", db_url, None))
    for label, url in (extra_db_urls or {}).items():
        targets.append((f"neon_db_target:{label}", url, None if url else f"empty RADIANT_DATABASE_URL for {label}"))
    for env_path in (db_env_files or ()):
        parsed_url, read_err = _read_db_url_from_env_file(env_path)
        targets.append((f"neon_db_target:{env_path.name}", parsed_url, read_err))

    if targets:
        try:
            endpoints = cli.list_branch_endpoints(project_id, str(branch["id"]))
            valid_hosts = _neon_endpoint_hosts(endpoints)
        except Exception as exc:
            results.append(CheckResult("neon_db_target", False, f"failed to verify Neon branch endpoints: {exc}"))
            return results

        for check_name, target_url, read_err in targets:
            if read_err is not None or not target_url:
                results.append(CheckResult(check_name, False, read_err or "empty RADIANT_DATABASE_URL"))
                continue
            db_host, host_err = _extract_effective_pg_host(target_url)
            if host_err is not None or db_host is None:
                results.append(CheckResult(check_name, False, host_err or "invalid RADIANT_DATABASE_URL"))
                continue
            if db_host in valid_hosts:
                results.append(CheckResult(check_name, True, f"targets {expected_branch!r} ({db_host})"))
            else:
                results.append(
                    CheckResult(
                        check_name,
                        False,
                        f"host {db_host!r} does not match any endpoint on Neon branch {expected_branch!r} ({sorted(valid_hosts)})",
                    )
                )
    return results


def check_datahive_config(env: Mapping[str, str] | None = None) -> list[CheckResult]:
    """Verify DataHive v1 spec mode, IPv4 egress IP, and mainnet RPM pacing."""
    e = os.environ if env is None else env
    s = config.Settings.from_env(e)
    results: list[CheckResult] = []
    if s.datahive_api_mode != "spec":
        results.append(CheckResult("datahive_mode", False, f"expected DATAHIVE_API_MODE=spec, got {s.datahive_api_mode!r}"))
    else:
        results.append(CheckResult("datahive_mode", True, "DATAHIVE_API_MODE=spec"))

    if not s.validator_egress_ip:
        results.append(CheckResult("validator_egress_ip", False, "RADIANT_VALIDATOR_EGRESS_IP is not set"))
    else:
        try:
            ip_obj = ipaddress.ip_address(s.validator_egress_ip)
            if ip_obj.version != 4:
                results.append(
                    CheckResult(
                        "validator_egress_ip",
                        False,
                        f"RADIANT_VALIDATOR_EGRESS_IP={s.validator_egress_ip!r} is IPv{ip_obj.version}; DataHive requires IPv4",
                    )
                )
            else:
                results.append(CheckResult("validator_egress_ip", True, f"IPv4 {s.validator_egress_ip}"))
        except ValueError:
            results.append(
                CheckResult("validator_egress_ip", False, f"invalid IP address: {s.validator_egress_ip!r}")
            )

    if s.network == "finney":
        if s.datahive_max_rpm <= 0 or s.datahive_max_rpm > 60:
            results.append(
                CheckResult(
                    "datahive_max_rpm",
                    False,
                    f"finney requires 1 <= DATAHIVE_MAX_RPM <= 60 (production limit is 60/min), got {s.datahive_max_rpm}",
                )
            )
        else:
            results.append(CheckResult("datahive_max_rpm", True, f"{s.datahive_max_rpm} req/min"))
    else:
        results.append(CheckResult("datahive_max_rpm", True, f"{s.datahive_max_rpm} req/min (network={s.network})"))
    return results


def check_systemd_units(
    units: Sequence[str] = DEFAULT_SYSTEMD_UNITS,
    *,
    is_active_fn: Callable[[str], tuple[bool, str]] | None = None,
) -> list[CheckResult]:
    """Verify required RADiant systemd services and timers are active."""
    def _default_check(unit: str) -> tuple[bool, str]:
        try:
            proc = subprocess.run(["systemctl", "is-active", unit], capture_output=True, text=True, timeout=10)
            state = (proc.stdout or proc.stderr).strip() or f"rc={proc.returncode}"
            return proc.returncode == 0 and state == "active", state
        except Exception as exc:
            return False, str(exc)

    checker = is_active_fn or _default_check
    results: list[CheckResult] = []
    for unit in units:
        ok, state = checker(unit)
        results.append(CheckResult(f"systemd:{unit}", ok, state))
    return results


def check_database(database_url: str) -> CheckResult:
    if not database_url:
        return CheckResult("database", False, "RADIANT_DATABASE_URL is not set")
    try:
        expected = [v for v, _, _ in migrate.migration_files()]
        with connection.connect(database_url) as conn:
            applied = [r["version"] for r in conn.execute("SELECT version FROM schema_migrations ORDER BY version").fetchall()]
            has_view = conn.execute("SELECT to_regclass('round_evidence_items') AS v").fetchone()["v"]
        missing = [v for v in expected if v not in applied]
        if missing:
            return CheckResult("database", False, f"unapplied migrations: {missing}")
        if not has_view:
            return CheckResult("database", False, "round_evidence_items view missing")
        return CheckResult("database", True, f"{len(applied)} migrations applied; round_evidence_items view present")
    except Exception as exc:
        return CheckResult("database", False, f"database check failed: {exc}")


def check_api(
    api_url: str,
    *,
    expected_network: str,
    expected_netuid: int,
    get_json: Callable[[str], Any] | None = None,
) -> CheckResult:
    base = api_url.rstrip("/")

    def _fetch(url: str) -> Any:
        if get_json is not None:
            return get_json(url)
        with urllib.request.urlopen(url, timeout=10) as resp:
            return json.loads(resp.read().decode("utf-8"))

    try:
        health = _fetch(f"{base}/health")
        if not health.get("ok"):
            return CheckResult("api", False, f"/health returned ok={health.get('ok')!r}")
        info = _fetch(f"{base}/v1/info")
        if info.get("network") != expected_network or int(info.get("netuid", -1)) != expected_netuid:
            return CheckResult(
                "api",
                False,
                f"/v1/info mismatch: got ({info.get('network')}, {info.get('netuid')}), "
                f"expected ({expected_network}, {expected_netuid})",
            )
        return CheckResult("api", True, f"healthy (migrations={health.get('migrations')}, {info['network']}:{info['netuid']})")
    except Exception as exc:
        return CheckResult("api", False, f"API check failed: {exc}")


def run_preflight(
    *,
    env: Mapping[str, str] | None = None,
    cvm_id: str = "",
    require_tmpfs_scratch: bool = False,
    scratch_dirs: Sequence[str] | None = None,
    require_no_swap: bool = False,
    check_weights_wallet: bool = False,
    weights_wallets_dir: Path | None = None,
    check_mainnet: bool = False,
    neon_branch: str = "",
    min_pitr_seconds: int = 86400,
    neon_db_env_files: Sequence[Path] | None = None,
    check_db: bool = False,
    check_datahive: bool = False,
    check_systemd: bool = False,
    skip_systemd_timers: bool = False,
    systemd_units: Sequence[str] | None = None,
    api_url: str = "",
    allow_default_burn_uid: bool = False,
    caddyfile_path: Path | None = None,
) -> list[CheckResult]:
    e = os.environ if env is None else env
    results = check_config_safety(e, allow_default_burn_uid=allow_default_burn_uid)
    results.append(check_caddyfile(caddyfile_path))

    s: config.Settings | None = None
    try:
        s = config.Settings.from_env(e)
    except Exception:
        s = None

    effective_cvm_id = cvm_id or e.get("HIPPIUS_VM_ID", "").strip()
    if effective_cvm_id:
        results.append(
            check_cvm_attestation(
                effective_cvm_id,
                token=e.get("HIPPIUS_API_TOKEN", "").strip(),
                account=e.get("HIPPIUS_ACCOUNT", "").strip(),
                api_base=e.get("HIPPIUS_API_BASE", DEFAULT_API_BASE).strip() or DEFAULT_API_BASE,
            )
        )

    if require_tmpfs_scratch and s is not None:
        dirs = list(scratch_dirs) if scratch_dirs else [s.worker_scratch]
        for d in dirs:
            res = check_tmpfs_mount(d)
            if len(dirs) > 1:
                res = CheckResult(f"tmpfs_scratch:{d}", res.ok, res.detail)
            results.append(res)

    if require_no_swap:
        results.append(check_swap_disabled())

    if check_weights_wallet and s is not None:
        results.append(
            check_weights_wallet_hotkey_only(
                e,
                wallets_dir=weights_wallets_dir or DEFAULT_WEIGHTS_WALLETS_DIR,
            )
        )

    if check_mainnet and s is not None:
        results.extend(check_mainnet_launch_readiness(e))

    if check_datahive and s is not None:
        results.extend(check_datahive_config(e))

    if neon_branch:
        results.extend(
            check_neon_production(
                e,
                expected_branch=neon_branch,
                min_pitr_seconds=min_pitr_seconds,
                db_env_files=neon_db_env_files,
            )
        )

    if check_db and s is not None:
        results.append(check_database(s.database_url))

    if check_systemd:
        units = (
            tuple(systemd_units)
            if systemd_units
            else (DEFAULT_SYSTEMD_DAEMONS if skip_systemd_timers else DEFAULT_SYSTEMD_UNITS)
        )
        results.extend(check_systemd_units(units=units))

    if api_url and s is not None:
        results.append(check_api(api_url, expected_network=s.network, expected_netuid=s.netuid))

    return results


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m scripts.preflight")
    p.add_argument("--cvm-id", default="", help="Hippius CVM id to verify AMD SEV-SNP attestation")
    p.add_argument("--require-tmpfs-scratch", action="store_true", help="require scratch directories to be mounted on tmpfs")
    p.add_argument(
        "--scratch-dir",
        action="append",
        dest="scratch_dirs",
        default=None,
        help="Scratch dir to verify on tmpfs (repeatable; default: RADIANT_WORKER_SCRATCH)",
    )
    p.add_argument("--require-no-swap", action="store_true", help="require host swap to be disabled (/proc/swaps empty)")
    p.add_argument(
        "--check-weights-wallet",
        action="store_true",
        help="verify radiant-weights holds the configured hotkey and NO private coldkey",
    )
    p.add_argument(
        "--weights-wallets-dir",
        default=str(DEFAULT_WEIGHTS_WALLETS_DIR),
        help=f"wallets directory for --check-weights-wallet (default: {DEFAULT_WEIGHTS_WALLETS_DIR})",
    )
    p.add_argument(
        "--check-mainnet",
        action="store_true",
        help="verify finney mainnet cutover guards (SDK-pinned fee recipient, production HTTPS DataHive, RPM<=60)",
    )
    p.add_argument(
        "--check-neon-branch",
        default="",
        help="verify Neon branch exists, PITR retention meets --min-pitr-hours, and RADIANT_DATABASE_URL targets it (e.g. production)",
    )
    p.add_argument(
        "--min-pitr-hours",
        type=int,
        default=24,
        help="minimum Neon PITR history_retention_seconds in hours for --check-neon-branch (default: 24)",
    )
    p.add_argument(
        "--neon-db-env-file",
        action="append",
        dest="neon_db_env_files",
        default=None,
        help="additional systemd env file whose RADIANT_DATABASE_URL must target --check-neon-branch (repeatable)",
    )
    p.add_argument("--check-db", action="store_true", help="verify DB migrations and round_evidence_items view")
    p.add_argument("--check-datahive", action="store_true", help="verify DataHive spec mode, IPv4 egress IP, and RPM pacing")
    p.add_argument("--check-systemd", action="store_true", help="verify RADiant systemd daemons, timers, and Caddy are active")
    p.add_argument(
        "--skip-systemd-timers",
        action="store_true",
        help="with --check-systemd, check daemons + Caddy only (allow usage-audit/backup timers to stay paused during cutover)",
    )
    p.add_argument(
        "--systemd-unit",
        action="append",
        dest="systemd_units",
        default=None,
        help="explicit systemd unit to check with --check-systemd (repeatable; overrides default list)",
    )
    p.add_argument("--api-url", default="", help="verify live API /health and /v1/info")
    p.add_argument("--allow-default-burn-uid", action="store_true", help="allow RADIANT_BURN_UID=0 on finney")
    p.add_argument("--json", action="store_true", dest="as_json", help="emit JSON report")
    args = p.parse_args(argv)

    results = run_preflight(
        cvm_id=args.cvm_id,
        require_tmpfs_scratch=args.require_tmpfs_scratch,
        scratch_dirs=args.scratch_dirs,
        require_no_swap=args.require_no_swap,
        check_weights_wallet=args.check_weights_wallet,
        weights_wallets_dir=Path(args.weights_wallets_dir),
        check_mainnet=args.check_mainnet,
        neon_branch=args.check_neon_branch,
        min_pitr_seconds=max(0, args.min_pitr_hours) * 3600,
        neon_db_env_files=[Path(p) for p in args.neon_db_env_files] if args.neon_db_env_files else None,
        check_db=args.check_db,
        check_datahive=args.check_datahive,
        check_systemd=args.check_systemd,
        skip_systemd_timers=args.skip_systemd_timers,
        systemd_units=args.systemd_units,
        api_url=args.api_url,
        allow_default_burn_uid=args.allow_default_burn_uid,
    )
    ok = all(r.ok for r in results)
    if args.as_json:
        print(json.dumps({"ok": ok, "checks": [r.__dict__ for r in results]}, indent=2))
    else:
        for r in results:
            tag = "PASS" if r.ok else "FAIL"
            print(f"[{tag}] {r.name}: {r.detail}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
