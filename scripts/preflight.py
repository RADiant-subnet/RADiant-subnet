"""Operator launch & deployment preflight checks (R7.5 / R8).

Verifies safety and infrastructure invariants before starting or upgrading a
production validator stack:
  1. Config & mainnet safety guards (burn UID / burn hotkey, API rate limits)
  2. Caddyfile edge hardening (request_body limit + security headers)
  3. Hippius AMD SEV-SNP CVM hardware attestation (when --cvm-id / HIPPIUS_VM_ID is set)
  4. Optional RAM-only tmpfs mount verification for scratch directories
  5. Optional database migration + round_evidence_items view parity check
  6. Optional live API /health + /v1/info network/netuid parity check

Usage:
    uv run --extra validator python -m scripts.preflight
    uv run --extra validator python -m scripts.preflight --cvm-id hipc-... --check-db --api-url https://api.phaosai.org
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

import config
from db import connection, migrate
from scripts.hippius_vm import DEFAULT_API_BASE, HippiusClient, is_attested

REPO_ROOT = Path(__file__).resolve().parents[1]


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
    check_db: bool = False,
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
        results.append(check_tmpfs_mount(s.worker_scratch))

    if check_db and s is not None:
        results.append(check_database(s.database_url))

    if api_url and s is not None:
        results.append(check_api(api_url, expected_network=s.network, expected_netuid=s.netuid))

    return results


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m scripts.preflight")
    p.add_argument("--cvm-id", default="", help="Hippius CVM id to verify AMD SEV-SNP attestation")
    p.add_argument("--require-tmpfs-scratch", action="store_true", help="require worker scratch to be mounted on tmpfs")
    p.add_argument("--check-db", action="store_true", help="verify DB migrations and round_evidence_items view")
    p.add_argument("--api-url", default="", help="verify live API /health and /v1/info")
    p.add_argument("--allow-default-burn-uid", action="store_true", help="allow RADIANT_BURN_UID=0 on finney")
    p.add_argument("--json", action="store_true", dest="as_json", help="emit JSON report")
    args = p.parse_args(argv)

    results = run_preflight(
        cvm_id=args.cvm_id,
        require_tmpfs_scratch=args.require_tmpfs_scratch,
        check_db=args.check_db,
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
