"""Generate isolated /etc/radiant/*.env files from a verified .env + Neon URIs (R8.2).

Splits a single operator ``.env`` into the nine least-privilege ``0600 root:root``
``/etc/radiant/<service>.env`` files required by ``ops/systemd/``, enforcing the
secret isolation matrix in ``docs/validators.md``:

  - ``admin.env``        : neondb_owner DIRECT URL, 6 role passwords, fee recipient, S3
  - ``api.env``          : radiant_api POOLED URL, S3, rate limits & cache
  - ``watcher.env``      : radiant_watcher POOLED URL, S3, chain intake
  - ``worker.env``       : radiant_worker POOLED URL, S3, Modal, HF pin org/token
  - ``round-worker.env`` : radiant_round_worker POOLED URL, DataHive, HMAC/shuffle, Modal, alerts
  - ``weights.env``      : radiant_weights POOLED URL, burn UID/hotkey, validator wallet/hotkey
  - ``backup.env``       : radiant_readonly DIRECT URL, S3, backup retention, alerts
  - ``alerts.env``       : webhook URL/format only (zero DB/S3/Modal/HF/DataHive/wallet)
  - ``caddy.env``        : public API site + local upstream only (zero secrets)

Dry-run by default (prints only file paths, key names, and missing-key warnings;
never prints secret values). Pass ``--apply`` as root to write ``0600`` files.

Usage:
    # Preview what will be written (no secrets printed)
    set -a; source .env; set +a
    uv run --extra validator python -m scripts.bootstrap_systemd_env

    # Write /etc/radiant/*.env (run under sudo after `sudo ./ops/install_systemd.sh`)
    sudo bash -c 'set -a; source .env; set +a; .venv/bin/python -m scripts.bootstrap_systemd_env --apply'
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Mapping

from db.connection import is_pooled_url
from scripts.check_neon import NeonClient, enforce_verify_full, with_credentials

_SAFE_UNQUOTED_RE = re.compile(r"^[A-Za-z0-9_./:@%+=,-]+$")

# Forbidden keys per service env file — enforced at render time as a hard invariant.
FORBIDDEN_KEYS: dict[str, frozenset[str]] = {
    "admin.env": frozenset({
        "DATAHIVE_API_KEY", "MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET", "HF_PIN_TOKEN",
        "RADIANT_AUDIT_HMAC_SECRET", "RADIANT_SHUFFLE_SECRET", "RADIANT_VALIDATOR_HOTKEY",
    }),
    "api.env": frozenset({
        "DATAHIVE_API_KEY", "MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET", "HF_PIN_TOKEN",
        "RADIANT_AUDIT_HMAC_SECRET", "RADIANT_SHUFFLE_SECRET", "RADIANT_VALIDATOR_HOTKEY",
        "RADIANT_VALIDATOR_WALLET",
    }),
    "watcher.env": frozenset({
        "DATAHIVE_API_KEY", "MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET", "HF_PIN_TOKEN",
        "RADIANT_AUDIT_HMAC_SECRET", "RADIANT_SHUFFLE_SECRET", "RADIANT_VALIDATOR_HOTKEY",
        "RADIANT_VALIDATOR_WALLET",
    }),
    "worker.env": frozenset({
        "DATAHIVE_API_KEY", "RADIANT_AUDIT_HMAC_SECRET", "RADIANT_SHUFFLE_SECRET",
        "RADIANT_VALIDATOR_HOTKEY", "RADIANT_VALIDATOR_WALLET",
    }),
    "round-worker.env": frozenset({
        "RADIANT_S3_ACCESS_KEY", "RADIANT_S3_SECRET_KEY", "HF_PIN_TOKEN", "HF_PIN_ORG",
        "RADIANT_VALIDATOR_HOTKEY", "RADIANT_VALIDATOR_WALLET",
    }),
    "weights.env": frozenset({
        "DATAHIVE_API_KEY", "MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET", "HF_PIN_TOKEN",
        "RADIANT_S3_ACCESS_KEY", "RADIANT_S3_SECRET_KEY", "RADIANT_AUDIT_HMAC_SECRET",
        "RADIANT_SHUFFLE_SECRET",
    }),
    "backup.env": frozenset({
        "DATAHIVE_API_KEY", "MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET", "HF_PIN_TOKEN",
        "RADIANT_AUDIT_HMAC_SECRET", "RADIANT_SHUFFLE_SECRET", "RADIANT_VALIDATOR_HOTKEY",
        "RADIANT_VALIDATOR_WALLET",
    }),
    "alerts.env": frozenset({
        "RADIANT_DATABASE_URL", "DATAHIVE_API_KEY", "MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET",
        "HF_PIN_TOKEN", "RADIANT_S3_ACCESS_KEY", "RADIANT_S3_SECRET_KEY",
        "RADIANT_AUDIT_HMAC_SECRET", "RADIANT_SHUFFLE_SECRET", "RADIANT_VALIDATOR_HOTKEY",
    }),
    "caddy.env": frozenset({
        "RADIANT_DATABASE_URL", "DATAHIVE_API_KEY", "MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET",
        "HF_PIN_TOKEN", "RADIANT_S3_ACCESS_KEY", "RADIANT_S3_SECRET_KEY",
        "RADIANT_ALERT_WEBHOOK_URL",
    }),
}


def _get(env: Mapping[str, str], key: str, default: str = "") -> str:
    val = env.get(key)
    if val is None:
        return default
    stripped = val.strip()
    return stripped if stripped else default


def _quote_env_value(val: str) -> str:
    if val == "":
        return ""
    if "\n" in val or "\r" in val or "\x00" in val:
        raise ValueError("environment values must be single-line strings without NUL or newline characters")
    if _SAFE_UNQUOTED_RE.match(val):
        return val
    # When no backslash or single quote is present, single-quoting is parsed identically
    # by both Bash `source` and systemd `EnvironmentFile=` (e.g. Neon URLs containing `&`).
    if "\\" not in val and "'" not in val:
        return f"'{val}'"
    # Double-quoted escapes (`\\`, `\"`, `\$`, `` \` ``) preserve backslashes, backticks,
    # single quotes, and shell metacharacters identically in both Bash and systemd.
    escaped = (
        val.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("$", "\\$")
        .replace("`", "\\`")
    )
    return f'"{escaped}"'


def render_env_file(header: str, entries: list[tuple[str, str]]) -> str:
    lines = [header, ""]
    for key, val in entries:
        lines.append(f"{key}={_quote_env_value(val)}")
    return "\n".join(lines) + "\n"


def resolve_neon_urls(
    env: Mapping[str, str],
    *,
    direct_url: str = "",
    pooled_url: str = "",
    branch: str = "",
    database: str = "",
    owner_role: str = "",
) -> tuple[str, str]:
    """Return ``(owner_direct_url, owner_pooled_url)`` from explicit args or the Neon API."""
    d_url = direct_url.strip() or _get(env, "NEON_OWNER_DIRECT_URL")
    p_url = pooled_url.strip() or _get(env, "NEON_OWNER_POOLED_URL")
    if d_url and p_url:
        if is_pooled_url(d_url):
            raise ValueError("direct_url must not contain '-pooler.'")
        if not is_pooled_url(p_url):
            raise ValueError("pooled_url must contain '-pooler.'")
        return d_url, p_url

    api_key = _get(env, "NEON_API_KEY")
    project_id = _get(env, "NEON_PROJECT_ID")
    if not (api_key and project_id):
        raise ValueError(
            "Provide NEON_API_KEY + NEON_PROJECT_ID in env, or pass both --direct-url and --pooled-url"
        )
    br_name = branch.strip() or _get(env, "NEON_BRANCH", "r8-staging")
    db_name = database.strip() or _get(env, "NEON_DATABASE", "neondb")
    role_name = owner_role.strip() or _get(env, "NEON_OWNER_ROLE", "neondb_owner")

    client = NeonClient(api_key)
    br = client.ensure_branch(project_id, br_name, create=False)
    br_id = br["id"]
    d_url = client.connection_uri(project_id, branch_id=br_id, database_name=db_name, role_name=role_name, pooled=False)
    p_url = client.connection_uri(project_id, branch_id=br_id, database_name=db_name, role_name=role_name, pooled=True)
    return d_url, p_url


def build_systemd_envs(
    env: Mapping[str, str],
    *,
    owner_direct_url: str,
    owner_pooled_url: str,
    api_site: str = "",
) -> dict[str, list[tuple[str, str]]]:
    """Build exact key-value lists for each of the 9 isolated /etc/radiant/*.env files."""
    if is_pooled_url(owner_direct_url):
        raise ValueError("owner_direct_url must be unpooled (no '-pooler.')")
    if not is_pooled_url(owner_pooled_url):
        raise ValueError("owner_pooled_url must be pooled (contain '-pooler.')")
    owner_direct_url = enforce_verify_full(owner_direct_url)
    owner_pooled_url = enforce_verify_full(owner_pooled_url)

    network = _get(env, "RADIANT_NETWORK") or "test"
    netuid = _get(env, "RADIANT_NETUID") or ("292" if network == "test" else "0")

    role_names = {
        "readonly": _get(env, "RADIANT_DB_READONLY_ROLE") or "radiant_readonly",
        "api": _get(env, "RADIANT_DB_API_ROLE") or "radiant_api",
        "watcher": _get(env, "RADIANT_DB_WATCHER_ROLE") or "radiant_watcher",
        "worker": _get(env, "RADIANT_DB_WORKER_ROLE") or "radiant_worker",
        "round_worker": _get(env, "RADIANT_DB_ROUND_WORKER_ROLE") or "radiant_round_worker",
        "weights": _get(env, "RADIANT_DB_WEIGHTS_ROLE") or "radiant_weights",
    }
    role_pws = {
        "readonly": _get(env, "RADIANT_DB_READONLY_PASSWORD"),
        "api": _get(env, "RADIANT_DB_API_PASSWORD"),
        "watcher": _get(env, "RADIANT_DB_WATCHER_PASSWORD"),
        "worker": _get(env, "RADIANT_DB_WORKER_PASSWORD"),
        "round_worker": _get(env, "RADIANT_DB_ROUND_WORKER_PASSWORD"),
        "weights": _get(env, "RADIANT_DB_WEIGHTS_PASSWORD"),
    }
    missing_pws = [k for k, v in role_pws.items() if not v]
    if missing_pws:
        raise ValueError(f"missing SQL role passwords in env: {', '.join(missing_pws)}")

    s3_endpoint = _get(env, "RADIANT_S3_ENDPOINT_URL")
    s3_presign = _get(env, "RADIANT_S3_PRESIGN_ENDPOINT_URL") or s3_endpoint
    s3_region = _get(env, "RADIANT_S3_REGION") or "decentralized"
    s3_bucket = _get(env, "RADIANT_S3_BUCKET") or "radiant-subnet"
    s3_prefix = _get(env, "RADIANT_S3_PREFIX") or "radiant"
    s3_access = _get(env, "RADIANT_S3_ACCESS_KEY")
    s3_secret = _get(env, "RADIANT_S3_SECRET_KEY")

    alert_url = _get(env, "RADIANT_ALERT_WEBHOOK_URL")
    alert_fmt = _get(env, "RADIANT_ALERT_WEBHOOK_FORMAT") or "auto"
    site = api_site.strip() or _get(env, "RADIANT_API_SITE") or ":80"

    files: dict[str, list[tuple[str, str]]] = {
        "admin.env": [
            ("RADIANT_NETWORK", network),
            ("RADIANT_NETUID", netuid),
            ("RADIANT_DATABASE_URL", owner_direct_url),
            ("RADIANT_DB_READONLY_ROLE", role_names["readonly"]),
            ("RADIANT_DB_READONLY_PASSWORD", role_pws["readonly"]),
            ("RADIANT_DB_API_ROLE", role_names["api"]),
            ("RADIANT_DB_API_PASSWORD", role_pws["api"]),
            ("RADIANT_DB_WATCHER_ROLE", role_names["watcher"]),
            ("RADIANT_DB_WATCHER_PASSWORD", role_pws["watcher"]),
            ("RADIANT_DB_WORKER_ROLE", role_names["worker"]),
            ("RADIANT_DB_WORKER_PASSWORD", role_pws["worker"]),
            ("RADIANT_DB_ROUND_WORKER_ROLE", role_names["round_worker"]),
            ("RADIANT_DB_ROUND_WORKER_PASSWORD", role_pws["round_worker"]),
            ("RADIANT_DB_WEIGHTS_ROLE", role_names["weights"]),
            ("RADIANT_DB_WEIGHTS_PASSWORD", role_pws["weights"]),
            ("RADIANT_FEE_RECIPIENT", _get(env, "RADIANT_FEE_RECIPIENT")),
            ("RADIANT_FEE_TAO", _get(env, "RADIANT_FEE_TAO")),
            ("RADIANT_S3_ENDPOINT_URL", s3_endpoint),
            ("RADIANT_S3_REGION", s3_region),
            ("RADIANT_S3_BUCKET", s3_bucket),
            ("RADIANT_S3_PREFIX", s3_prefix),
            ("RADIANT_S3_ACCESS_KEY", s3_access),
            ("RADIANT_S3_SECRET_KEY", s3_secret),
        ],
        "api.env": [
            ("RADIANT_NETWORK", network),
            ("RADIANT_NETUID", netuid),
            ("RADIANT_DATABASE_URL", with_credentials(owner_pooled_url, role_names["api"], role_pws["api"])),
            ("RADIANT_S3_ENDPOINT_URL", s3_endpoint),
            ("RADIANT_S3_PRESIGN_ENDPOINT_URL", s3_presign),
            ("RADIANT_S3_REGION", s3_region),
            ("RADIANT_S3_BUCKET", s3_bucket),
            ("RADIANT_S3_PREFIX", s3_prefix),
            ("RADIANT_S3_ACCESS_KEY", s3_access),
            ("RADIANT_S3_SECRET_KEY", s3_secret),
            ("RADIANT_API_HOST", "127.0.0.1"),
            ("RADIANT_API_PORT", "8000"),
            ("RADIANT_UPLOAD_AUTH_TTL_S", _get(env, "RADIANT_UPLOAD_AUTH_TTL_S") or "300"),
            ("RADIANT_PRESIGN_EXPIRES_S", _get(env, "RADIANT_PRESIGN_EXPIRES_S") or "600"),
            ("RADIANT_UPLOADS_PER_HOTKEY_PER_HOUR", _get(env, "RADIANT_UPLOADS_PER_HOTKEY_PER_HOUR") or "10"),
            ("RADIANT_API_RATE_LIMIT_READ_PER_MIN", _get(env, "RADIANT_API_RATE_LIMIT_READ_PER_MIN") or "600"),
            ("RADIANT_API_RATE_LIMIT_WRITE_PER_MIN", _get(env, "RADIANT_API_RATE_LIMIT_WRITE_PER_MIN") or "30"),
            ("RADIANT_API_CACHE_ENABLED", _get(env, "RADIANT_API_CACHE_ENABLED") or "1"),
        ],
        "watcher.env": [
            ("RADIANT_NETWORK", network),
            ("RADIANT_NETUID", netuid),
            ("RADIANT_DATABASE_URL", with_credentials(owner_pooled_url, role_names["watcher"], role_pws["watcher"])),
            ("RADIANT_S3_ENDPOINT_URL", s3_endpoint),
            ("RADIANT_S3_REGION", s3_region),
            ("RADIANT_S3_BUCKET", s3_bucket),
            ("RADIANT_S3_PREFIX", s3_prefix),
            ("RADIANT_S3_ACCESS_KEY", s3_access),
            ("RADIANT_S3_SECRET_KEY", s3_secret),
            ("RADIANT_POLL_INTERVAL_S", _get(env, "RADIANT_POLL_INTERVAL_S") or "30"),
            ("RADIANT_FEE_EXEMPT_HOTKEYS", _get(env, "RADIANT_FEE_EXEMPT_HOTKEYS")),
            ("RADIANT_MAX_PAYMENT_AGE_BLOCKS", _get(env, "RADIANT_MAX_PAYMENT_AGE_BLOCKS") or "7200"),
        ],
        "worker.env": [
            ("RADIANT_NETWORK", network),
            ("RADIANT_NETUID", netuid),
            ("RADIANT_DATABASE_URL", with_credentials(owner_pooled_url, role_names["worker"], role_pws["worker"])),
            ("RADIANT_S3_ENDPOINT_URL", s3_endpoint),
            ("RADIANT_S3_REGION", s3_region),
            ("RADIANT_S3_BUCKET", s3_bucket),
            ("RADIANT_S3_PREFIX", s3_prefix),
            ("RADIANT_S3_ACCESS_KEY", s3_access),
            ("RADIANT_S3_SECRET_KEY", s3_secret),
            ("RADIANT_POLL_INTERVAL_S", _get(env, "RADIANT_POLL_INTERVAL_S") or "30"),
            ("RADIANT_WORKER_SCRATCH", "/var/lib/radiant/scratch"),
            ("SANDBOX_GPU_WAIT_S", _get(env, "SANDBOX_GPU_WAIT_S") or "900"),
            ("RADIANT_INFRA_RETRY_AFTER_S", _get(env, "RADIANT_INFRA_RETRY_AFTER_S") or "900"),
            ("MODAL_TOKEN_ID", _get(env, "MODAL_TOKEN_ID")),
            ("MODAL_TOKEN_SECRET", _get(env, "MODAL_TOKEN_SECRET")),
            ("RADIANT_MODAL_ENVIRONMENT", _get(env, "RADIANT_MODAL_ENVIRONMENT")),
            ("HF_PIN_ORG", _get(env, "HF_PIN_ORG")),
            ("HF_PIN_TOKEN", _get(env, "HF_PIN_TOKEN")),
        ],
        "round-worker.env": [
            ("RADIANT_NETWORK", network),
            ("RADIANT_NETUID", netuid),
            (
                "RADIANT_DATABASE_URL",
                with_credentials(owner_pooled_url, role_names["round_worker"], role_pws["round_worker"]),
            ),
            ("DATAHIVE_API_BASE", _get(env, "DATAHIVE_API_BASE")),
            ("DATAHIVE_API_KEY", _get(env, "DATAHIVE_API_KEY")),
            ("DATAHIVE_API_MODE", _get(env, "DATAHIVE_API_MODE") or "spec"),
            ("DATAHIVE_FETCH_CONCURRENCY", _get(env, "DATAHIVE_FETCH_CONCURRENCY") or "8"),
            ("DATAHIVE_MAX_RPM", _get(env, "DATAHIVE_MAX_RPM") or ("55" if network == "finney" else "0")),
            ("DATAHIVE_ALLOWED_BLOB_HOSTS", _get(env, "DATAHIVE_ALLOWED_BLOB_HOSTS")),
            ("MAX_ROUNDS_PER_24H", _get(env, "MAX_ROUNDS_PER_24H") or "1"),
            ("RADIANT_VALIDATOR_EGRESS_IP", _get(env, "RADIANT_VALIDATOR_EGRESS_IP")),
            ("RADIANT_AUDIT_HMAC_SECRET", _get(env, "RADIANT_AUDIT_HMAC_SECRET")),
            ("RADIANT_SHUFFLE_SECRET", _get(env, "RADIANT_SHUFFLE_SECRET")),
            ("RADIANT_WORKER_SCRATCH", "/var/lib/radiant/round-scratch"),
            ("RADIANT_POLL_INTERVAL_S", _get(env, "RADIANT_POLL_INTERVAL_S") or "30"),
            ("SANDBOX_GPU_WAIT_S", _get(env, "SANDBOX_GPU_WAIT_S") or "900"),
            ("RADIANT_INFRA_RETRY_AFTER_S", _get(env, "RADIANT_INFRA_RETRY_AFTER_S") or "900"),
            ("MODAL_TOKEN_ID", _get(env, "MODAL_TOKEN_ID")),
            ("MODAL_TOKEN_SECRET", _get(env, "MODAL_TOKEN_SECRET")),
            ("RADIANT_MODAL_ENVIRONMENT", _get(env, "RADIANT_MODAL_ENVIRONMENT")),
            ("RADIANT_ALERT_WEBHOOK_URL", alert_url),
            ("RADIANT_ALERT_WEBHOOK_FORMAT", alert_fmt),
        ],
        "weights.env": [
            ("RADIANT_NETWORK", network),
            ("RADIANT_NETUID", netuid),
            ("RADIANT_DATABASE_URL", with_credentials(owner_pooled_url, role_names["weights"], role_pws["weights"])),
            ("RADIANT_BURN_UID", _get(env, "RADIANT_BURN_UID") or "0"),
            ("RADIANT_BURN_HOTKEY", _get(env, "RADIANT_BURN_HOTKEY")),
            ("RADIANT_WEIGHTS_INTERVAL_BLOCKS", _get(env, "RADIANT_WEIGHTS_INTERVAL_BLOCKS") or "360"),
            ("RADIANT_POLL_INTERVAL_S", _get(env, "RADIANT_POLL_INTERVAL_S") or "30"),
            ("RADIANT_VALIDATOR_WALLET", _get(env, "RADIANT_VALIDATOR_WALLET")),
            ("RADIANT_VALIDATOR_HOTKEY", _get(env, "RADIANT_VALIDATOR_HOTKEY")),
        ],
        "backup.env": [
            ("RADIANT_NETWORK", network),
            ("RADIANT_NETUID", netuid),
            # pg_dump requires a direct (unpooled) host with least-privilege radiant_readonly.
            ("RADIANT_DATABASE_URL", with_credentials(owner_direct_url, role_names["readonly"], role_pws["readonly"])),
            ("RADIANT_S3_ENDPOINT_URL", s3_endpoint),
            ("RADIANT_S3_REGION", s3_region),
            ("RADIANT_S3_BUCKET", s3_bucket),
            ("RADIANT_S3_PREFIX", s3_prefix),
            ("RADIANT_S3_ACCESS_KEY", s3_access),
            ("RADIANT_S3_SECRET_KEY", s3_secret),
            ("RADIANT_BACKUP_RETAIN_DAYS", _get(env, "RADIANT_BACKUP_RETAIN_DAYS") or "30"),
            ("RADIANT_ALERT_WEBHOOK_URL", alert_url),
            ("RADIANT_ALERT_WEBHOOK_FORMAT", alert_fmt),
        ],
        "alerts.env": [
            ("RADIANT_NETWORK", network),
            ("RADIANT_NETUID", netuid),
            ("RADIANT_ALERT_WEBHOOK_URL", alert_url),
            ("RADIANT_ALERT_WEBHOOK_FORMAT", alert_fmt),
        ],
        "caddy.env": [
            ("RADIANT_API_SITE", site),
            ("RADIANT_API_UPSTREAM", "127.0.0.1:8000"),
        ],
    }

    # Hard runtime invariant: verify no forbidden secret entered any service file.
    for fname, pairs in files.items():
        present = {k for k, _ in pairs}
        leaked = present & FORBIDDEN_KEYS.get(fname, frozenset())
        if leaked:
            raise AssertionError(f"secret isolation violation in {fname}: {sorted(leaked)}")

    return files


def write_env_files(etc_dir: Path, files: dict[str, list[tuple[str, str]]]) -> list[Path]:
    etc_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(etc_dir, 0o700)
    written: list[Path] = []
    for fname, pairs in files.items():
        dest = etc_dir / fname
        content = render_env_file(
            f"# {dest} (chmod 0600; generated by scripts.bootstrap_systemd_env — do not commit)",
            pairs,
        )
        fd, tmp_name = tempfile.mkstemp(prefix=f".{fname}.", suffix=".tmp", dir=etc_dir)
        try:
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(content)
            os.replace(tmp_name, dest)
        except BaseException:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
        written.append(dest)
    return written


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m scripts.bootstrap_systemd_env",
        description="Split .env + Neon URIs into isolated 0600 /etc/radiant/*.env files.",
    )
    p.add_argument("--etc-dir", type=Path, default=Path("/etc/radiant"))
    p.add_argument("--direct-url", default="", help="Override Neon direct owner URL (skip Neon API lookup)")
    p.add_argument("--pooled-url", default="", help="Override Neon pooled owner URL (skip Neon API lookup)")
    p.add_argument("--branch", default="", help="Override NEON_BRANCH")
    p.add_argument("--api-site", default="", help="Override RADIANT_API_SITE in caddy.env (e.g. api.radiant.example)")
    p.add_argument("--apply", action="store_true", help="Write files to --etc-dir (default is dry-run)")
    args = p.parse_args(argv)

    try:
        direct_url, pooled_url = resolve_neon_urls(
            os.environ,
            direct_url=args.direct_url,
            pooled_url=args.pooled_url,
            branch=args.branch,
        )
        files = build_systemd_envs(
            os.environ,
            owner_direct_url=direct_url,
            owner_pooled_url=pooled_url,
            api_site=args.api_site,
        )
    except Exception as exc:
        print(f"bootstrap_systemd_env: FAILED: {exc}", file=sys.stderr)
        return 1

    for fname, pairs in files.items():
        empty_keys = [k for k, v in pairs if not v]
        note = f" (blank: {', '.join(empty_keys)})" if empty_keys else ""
        print(f"  {args.etc_dir / fname}: {len(pairs)} keys{note}")

    if not args.apply:
        print("Dry-run complete (no files written; pass --apply to write 0600 env files).")
        return 0

    written = write_env_files(args.etc_dir, files)
    print(f"Wrote {len(written)} isolated 0600 env files under {args.etc_dir}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
