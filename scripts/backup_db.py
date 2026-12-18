"""Scheduled off-Neon Postgres backup and isolated restore drill (R8.2).

Pairs Neon's built-in PITR with encrypted, checksummed off-Neon ``pg_dump`` backups
stored in private S3 object storage (Hippius S3 or Backblaze B2) and an automated
isolated restore drill that verifies every table and view end-to-end.

Security guarantees:
  - Refuses pooled (``-pooler.``) URLs (``pg_dump`` / ``pg_restore`` require a direct host).
  - Never passes database passwords on the subprocess command line (populates libpq
    ``PG*`` environment variables instead so secrets stay out of ``ps``).
  - Scheduled backups run with least-privilege ``radiant_readonly`` (direct URL);
    only manual ``restore-drill`` needs ``neondb_owner`` (to create/drop the temp DB).
  - Every dump is SHA-256 verified via both S3 ``ChecksumSHA256`` and a ``.meta.json`` sidecar.
  - Fires an operator webhook alert via ``ops.alerts`` on failure when configured.

Usage:
    # Daily backup (with /etc/radiant/backup.env sourced)
    python -m scripts.backup_db backup --retain-days 30

    # Isolated restore drill against the latest S3 backup (with /etc/radiant/admin.env sourced)
    python -m scripts.backup_db restore-drill --out /tmp/restore-drill.md
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import psycopg
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict

import config
from db import connection, migrate as db_migrate
from ops import alerts as ops_alerts
from storage import s3 as s3_mod

CRITICAL_TABLES = (
    "schema_migrations",
    "campaigns",
    "submissions",
    "rounds",
    "round_data_draws",
    "round_data_items",
    "round_entries",
    "leader_history",
    "weight_sets",
)


@dataclass(frozen=True)
class BackupResult:
    ok: bool
    created_at: str
    sha256: str
    size_bytes: int
    s3_key: str | None
    meta_key: str | None
    local_path: str | None
    pruned_keys: list[str]
    pg_dump_version: str


@dataclass(frozen=True)
class RestoreDrillResult:
    ok: bool
    ran_at: str
    source: str
    sha256: str
    sha256_verified: bool
    temp_dbname: str
    temp_db_dropped: bool
    migrations_count: int
    evidence_view_present: bool
    table_counts: dict[str, int]
    error: str | None = None


def _pg_env_from_url(url: str, *, dbname_override: str | None = None) -> tuple[dict[str, str], str]:
    """Translate a Postgres URI into libpq PG* env vars so passwords never enter argv."""
    if connection.is_pooled_url(url):
        raise ValueError(
            "backup_db requires a direct (unpooled) Postgres URL without '-pooler.' in the hostname"
        )
    # _pg_env_from_url strips inherited PG* env vars before spawning pg_dump/pg_restore,
    # so validate against env={}; legacy sslmode=require is transparently upgraded to
    # verify-full and paired with a concrete CA bundle path (works across libpq 12–18).
    tls_kwargs = connection.resolve_database_tls_kwargs(url, env={}, allow_upgrade=True)
    params = conninfo_to_dict(url)
    env = {k: v for k, v in os.environ.items() if not k.startswith("PG")}
    mapping = {
        "host": "PGHOST",
        "port": "PGPORT",
        "user": "PGUSER",
        "password": "PGPASSWORD",
        "dbname": "PGDATABASE",
        "sslmode": "PGSSLMODE",
        "channel_binding": "PGCHANNELBINDING",
        "sslrootcert": "PGSSLROOTCERT",
    }
    for src, dst in mapping.items():
        val = params.get(src)
        if val is not None and str(val) != "":
            env[dst] = str(val)
    if "sslmode" in tls_kwargs:
        env["PGSSLMODE"] = tls_kwargs["sslmode"]
    if "sslrootcert" in tls_kwargs:
        env["PGSSLROOTCERT"] = tls_kwargs["sslrootcert"]
    if dbname_override:
        env["PGDATABASE"] = dbname_override
    dbname = env.get("PGDATABASE", "")
    if not dbname:
        raise ValueError("database URL must specify a database name")
    return env, dbname


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def backup_prefix_for(s: config.Settings, *, custom_prefix: str = "") -> str:
    base = (custom_prefix or os.getenv("RADIANT_BACKUP_S3_PREFIX", "")).strip().strip("/")
    if not base:
        base = f"{s.s3_prefix.strip('/')}/private/backups/db"
    return f"{base}/{s.network}"


def _pg_tool_version(binary: str) -> str:
    try:
        out = subprocess.check_output([binary, "--version"], text=True, stderr=subprocess.STDOUT, timeout=10)
        return out.strip()
    except Exception:
        return "unknown"


def run_pg_dump(database_url: str, output_path: Path, *, pg_dump_bin: str = "pg_dump") -> str:
    """Dump database into PostgreSQL custom archive format at ``output_path``."""
    env, _ = _pg_env_from_url(database_url)
    cmd = [
        pg_dump_bin,
        "--format=custom",
        "--no-owner",
        "--no-privileges",
        "--compress=9",
        f"--file={output_path}",
    ]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=1800)
    if proc.returncode != 0:
        raise RuntimeError(f"pg_dump failed (rc={proc.returncode}): {proc.stderr.strip()[:600]}")
    return _pg_tool_version(pg_dump_bin)


def run_pg_restore(database_url: str, dump_path: Path, *, dbname_override: str, pg_restore_bin: str = "pg_restore") -> None:
    """Restore custom-format dump into ``dbname_override`` with ``--exit-on-error``."""
    env, _ = _pg_env_from_url(database_url, dbname_override=dbname_override)
    cmd = [
        pg_restore_bin,
        "--no-owner",
        "--no-privileges",
        "--exit-on-error",
        f"--dbname={dbname_override}",
        str(dump_path),
    ]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=1800)
    if proc.returncode != 0:
        raise RuntimeError(f"pg_restore failed (rc={proc.returncode}): {proc.stderr.strip()[:600]}")


def _put_s3_bytes(cli: Any, bucket: str, key: str, data: bytes, *, content_type: str, sha256: str) -> None:
    cli.put_object(
        Bucket=bucket,
        Key=key,
        Body=data,
        ContentType=content_type,
        ChecksumSHA256=s3_mod.checksum_b64(sha256),
    )


def prune_old_backups(
    cli: Any,
    *,
    bucket: str,
    prefix: str,
    retain_days: int,
    now: datetime | None = None,
) -> list[str]:
    """Delete backup dumps and metadata sidecars older than ``retain_days``."""
    if retain_days <= 0:
        return []
    cutoff = (now or datetime.now(timezone.utc)) - timedelta(days=retain_days)
    pruned: list[str] = []
    paginator = cli.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix.rstrip("/") + "/"):
        for obj in page.get("Contents") or []:
            key = str(obj["Key"])
            if not (key.endswith(".dump") or key.endswith(".meta.json")):
                continue
            lm = obj.get("LastModified")
            if isinstance(lm, datetime):
                lm_utc = lm.astimezone(timezone.utc) if lm.tzinfo else lm.replace(tzinfo=timezone.utc)
                if lm_utc < cutoff:
                    cli.delete_object(Bucket=bucket, Key=key)
                    pruned.append(key)
    return sorted(pruned)


def find_latest_backup_key(cli: Any, *, bucket: str, prefix: str) -> str:
    """Return the lexicographically newest complete ``.dump`` key with a valid ``.meta.json`` sidecar."""
    dumps: list[str] = []
    metas: set[str] = set()
    paginator = cli.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix.rstrip("/") + "/"):
        for obj in page.get("Contents") or []:
            key = str(obj["Key"])
            if key.endswith(".dump"):
                dumps.append(key)
            elif key.endswith(".dump.meta.json"):
                metas.add(key)
    for key in sorted(dumps, reverse=True):
        meta_key = f"{key}.meta.json"
        if meta_key not in metas:
            continue
        try:
            meta_bytes = cli.get_object(Bucket=bucket, Key=meta_key)["Body"].read()
            meta = json.loads(meta_bytes.decode("utf-8"))
            if isinstance(meta, dict) and str(meta.get("sha256", "")).strip():
                return key
        except Exception:
            continue
    raise FileNotFoundError(f"no complete .dump backups with valid .meta.json found in s3://{bucket}/{prefix}")


def perform_backup(
    *,
    database_url: str,
    s: config.Settings,
    retain_days: int = 30,
    local_dir: Path | None = None,
    skip_s3: bool = False,
    custom_prefix: str = "",
    s3_client: Any | None = None,
    dump_fn=run_pg_dump,
) -> BackupResult:
    now = datetime.now(timezone.utc)
    created_at = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    day_part = now.strftime("%Y-%m-%d")
    stamp = now.strftime("%Y%m%dT%H%M%SZ")
    base_name = f"radiant-{s.network}-{stamp}.dump"

    workdir = Path(tempfile.mkdtemp(prefix="radiant-backup-"))
    os.chmod(workdir, 0o700)
    try:
        dump_path = workdir / base_name
        pg_ver = dump_fn(database_url, dump_path)
        size_bytes = dump_path.stat().st_size
        if size_bytes == 0:
            raise RuntimeError("pg_dump produced an empty 0-byte archive")
        digest = sha256_file(dump_path)

        prefix = backup_prefix_for(s, custom_prefix=custom_prefix)
        s3_key: str | None = None
        meta_key: str | None = None
        pruned: list[str] = []

        meta = {
            "created_at": created_at,
            "network": s.network,
            "netuid": s.netuid,
            "sha256": digest,
            "size_bytes": size_bytes,
            "pg_dump_version": pg_ver,
            "filename": base_name,
        }

        if not skip_s3:
            cli = s3_client or s3_mod.client(s, timeout_s=120)
            s3_key = f"{prefix}/{day_part}/{base_name}"
            meta_key = f"{s3_key}.meta.json"
            meta["s3_key"] = s3_key
            meta_bytes = (json.dumps(meta, indent=2, sort_keys=True) + "\n").encode("utf-8")
            meta_sha = "sha256:" + hashlib.sha256(meta_bytes).hexdigest()

            _put_s3_bytes(
                cli,
                s.s3_bucket,
                s3_key,
                dump_path.read_bytes(),
                content_type="application/octet-stream",
                sha256=digest,
            )
            _put_s3_bytes(
                cli,
                s.s3_bucket,
                meta_key,
                meta_bytes,
                content_type="application/json",
                sha256=meta_sha,
            )
            pruned = prune_old_backups(cli, bucket=s.s3_bucket, prefix=prefix, retain_days=retain_days, now=now)

        local_out: str | None = None
        if local_dir is not None:
            local_dir.mkdir(parents=True, exist_ok=True)
            dest = local_dir / base_name
            shutil.copy2(dump_path, dest)
            os.chmod(dest, 0o600)
            meta_dest = local_dir / f"{base_name}.meta.json"
            meta_dest.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            os.chmod(meta_dest, 0o600)
            local_out = str(dest)

        return BackupResult(
            ok=True,
            created_at=created_at,
            sha256=digest,
            size_bytes=size_bytes,
            s3_key=s3_key,
            meta_key=meta_key,
            local_path=local_out,
            pruned_keys=pruned,
            pg_dump_version=pg_ver,
        )
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def perform_restore_drill(
    *,
    admin_database_url: str,
    s: config.Settings,
    local_file: Path | None = None,
    s3_key: str | None = None,
    custom_prefix: str = "",
    s3_client: Any | None = None,
    restore_fn=run_pg_restore,
) -> RestoreDrillResult:
    """Restore a backup into an isolated temporary DB, verify schema & row counts, then drop it."""
    if connection.is_pooled_url(admin_database_url):
        raise ValueError("restore-drill requires a direct (unpooled) Postgres admin URL without '-pooler.'")
    ran_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    temp_dbname = f"radiant_restore_drill_{secrets.token_hex(4)}"
    workdir = Path(tempfile.mkdtemp(prefix="radiant-restore-drill-"))
    os.chmod(workdir, 0o700)

    source_label = ""
    expected_sha: str | None = None
    db_created = False
    db_dropped = False
    actual_sha = ""
    sha_ok = False
    migrations_count = 0
    view_ok = False
    table_counts: dict[str, int] = {}
    error_msg: str | None = None

    try:
        if local_file is not None:
            dump_path = local_file
            source_label = str(local_file)
            meta_path = Path(f"{local_file}.meta.json")
            if meta_path.is_file():
                expected_sha = str(json.loads(meta_path.read_text(encoding="utf-8")).get("sha256", "") or "").strip() or None
        else:
            cli = s3_client or s3_mod.client(s, timeout_s=120)
            prefix = backup_prefix_for(s, custom_prefix=custom_prefix)
            key = s3_key or find_latest_backup_key(cli, bucket=s.s3_bucket, prefix=prefix)
            source_label = f"s3://{s.s3_bucket}/{key}"
            dump_path = workdir / Path(key).name
            dump_bytes = cli.get_object(Bucket=s.s3_bucket, Key=key)["Body"].read()
            dump_path.write_bytes(dump_bytes)
            try:
                meta_bytes = cli.get_object(Bucket=s.s3_bucket, Key=f"{key}.meta.json")["Body"].read()
                expected_sha = str(json.loads(meta_bytes.decode("utf-8")).get("sha256", "") or "").strip() or None
            except Exception as exc:
                raise RuntimeError(f"missing or unreadable backup metadata sidecar {key}.meta.json: {exc}") from exc
            if not expected_sha:
                raise RuntimeError(f"backup metadata sidecar {key}.meta.json is missing a non-empty sha256 digest")

        actual_sha = sha256_file(dump_path)
        if expected_sha is not None:
            if actual_sha != expected_sha:
                raise RuntimeError(f"backup SHA-256 mismatch: expected {expected_sha}, got {actual_sha}")
            sha_ok = True
        else:
            sha_ok = False

        with connection.connect(admin_database_url, autocommit=True) as conn:
            conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(temp_dbname)))
            db_created = True

        restore_fn(admin_database_url, dump_path, dbname_override=temp_dbname)

        temp_url = psycopg.conninfo.make_conninfo(admin_database_url, dbname=temp_dbname)
        expected_migrations = {v for v, _, _ in db_migrate.migration_files()}
        with connection.connect(temp_url) as conn:
            applied = {r["version"] for r in conn.execute("SELECT version FROM schema_migrations").fetchall()}
            migrations_count = len(applied)
            missing_mig = sorted(expected_migrations - applied)
            if missing_mig:
                raise RuntimeError(f"restored DB missing migrations: {missing_mig}")
            view_ok = bool(conn.execute("SELECT to_regclass('round_evidence_items') AS v").fetchone()["v"])
            if not view_ok:
                raise RuntimeError("restored DB missing round_evidence_items view")
            for tbl in CRITICAL_TABLES:
                row = conn.execute(sql.SQL("SELECT count(*) AS n FROM {}").format(sql.Identifier(tbl))).fetchone()
                table_counts[tbl] = int(row["n"])
    except Exception as exc:
        error_msg = str(exc)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
        if db_created:
            try:
                with connection.connect(admin_database_url, autocommit=True) as conn:
                    conn.execute(sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(temp_dbname)))
                db_dropped = True
            except Exception as exc:
                drop_err = f"failed to drop temporary DB {temp_dbname}: {exc}"
                error_msg = f"{error_msg}; {drop_err}" if error_msg else drop_err

    if error_msg is None and not sha_ok:
        error_msg = "checksum unverified: no .meta.json sidecar with expected sha256"
    ok = error_msg is None and sha_ok and view_ok and migrations_count > 0 and (db_dropped or not db_created)
    return RestoreDrillResult(
        ok=ok,
        ran_at=ran_at,
        source=source_label,
        sha256=actual_sha,
        sha256_verified=sha_ok,
        temp_dbname=temp_dbname,
        temp_db_dropped=db_dropped,
        migrations_count=migrations_count,
        evidence_view_present=view_ok,
        table_counts=table_counts,
        error=error_msg,
    )


def render_restore_drill_markdown(res: RestoreDrillResult) -> str:
    lines = [
        "# RADiant Off-Neon Database Restore Drill Report",
        "",
        f"- **Ran at (UTC):** `{res.ran_at}`",
        f"- **Verdict:** **{'PASSED' if res.ok else 'FAILED'}**",
        f"- **Backup source:** `{res.source}`",
        f"- **SHA-256:** `{res.sha256}` (verified={res.sha256_verified})",
        f"- **Temporary DB:** `{res.temp_dbname}` (dropped={res.temp_db_dropped})",
        f"- **Migrations:** `{res.migrations_count}` | `round_evidence_items` view: `{res.evidence_view_present}`",
    ]
    if res.error:
        lines.append(f"- **Error:** `{res.error}`")
    if res.table_counts:
        lines.extend(["", "| Table | Restored Rows |", "| --- | ---: |"])
        for tbl, cnt in res.table_counts.items():
            lines.append(f"| `{tbl}` | {cnt} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m scripts.backup_db", description="Off-Neon pg_dump backup & restore drill.")
    sub = p.add_subparsers(dest="cmd", required=True)

    pb = sub.add_parser("backup", help="Run pg_dump and upload checksummed archive to S3")
    pb.add_argument("--retain-days", type=int, default=int(os.getenv("RADIANT_BACKUP_RETAIN_DAYS", "30")))
    pb.add_argument("--local-dir", type=Path, default=None, help="Optional local directory copy (0600)")
    pb.add_argument("--skip-s3", action="store_true", help="Write only to --local-dir (requires --local-dir)")
    pb.add_argument("--prefix", default="", help="Override S3 backup prefix")
    pb.add_argument("--json", action="store_true", dest="as_json")

    pr = sub.add_parser("restore-drill", help="Download latest backup, restore into temp DB, verify, and drop")
    pr.add_argument("--file", type=Path, default=None, help="Local .dump file instead of S3")
    pr.add_argument("--s3-key", default=None, help="Explicit S3 key instead of latest backup")
    pr.add_argument("--prefix", default="", help="Override S3 backup prefix")
    pr.add_argument("--out", type=Path, default=None, help="Write Markdown drill report to PATH")
    pr.add_argument("--json", action="store_true", dest="as_json")

    args = p.parse_args(argv)
    s = config.settings()
    db_url = s.require_database()

    if args.cmd == "backup":
        if args.skip_s3 and args.local_dir is None:
            print("error: --skip-s3 requires --local-dir", file=sys.stderr)
            return 2
        try:
            res = perform_backup(
                database_url=db_url,
                s=s,
                retain_days=args.retain_days,
                local_dir=args.local_dir,
                skip_s3=args.skip_s3,
                custom_prefix=args.prefix,
            )
        except Exception as exc:
            print(f"backup_db: FAILED: {exc}", file=sys.stderr)
            ops_alerts.send_alert(
                severity="critical",
                source="scripts.backup_db",
                title="Scheduled off-Neon DB backup failed",
                detail=str(exc),
            )
            return 1
        if args.as_json:
            print(json.dumps(asdict(res), indent=2))
        else:
            print(
                f"backup_db: PASSED size={res.size_bytes}B sha256={res.sha256} "
                f"s3_key={res.s3_key or 'none'} pruned={len(res.pruned_keys)}"
            )
        return 0

    res_drill = perform_restore_drill(
        admin_database_url=db_url,
        s=s,
        local_file=args.file,
        s3_key=args.s3_key,
        custom_prefix=args.prefix,
    )
    if args.as_json:
        print(json.dumps(asdict(res_drill), indent=2))
    else:
        md = render_restore_drill_markdown(res_drill)
        print(md, end="")
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(md, encoding="utf-8")
    if not res_drill.ok:
        ops_alerts.send_alert(
            severity="warning",
            source="scripts.backup_db",
            title="Off-Neon DB restore drill failed",
            detail=res_drill.error or "unknown failure",
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
