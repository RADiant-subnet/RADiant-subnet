#!/usr/bin/env python3
"""Pull-based auto-deploy coordinator for RADiant validator hosts.

Invoked every 60s by ``radiant-deploy.timer`` (via ``radiant-deploy.service``)
or manually via ``radiant-deploy {tick,status,hold,unhold,retry}``.

Design principles (adapted from SN10 Pareton's ``ops/release.py`` to RADiant's
isolated systemd + Neon + Caddy architecture):

1. **Zero third-party dependencies:** runs under system ``/usr/bin/python3`` from
   ``/usr/local/lib/radiant-deploy/deploy.py`` so neither ``git merge`` nor
   ``uv sync`` mutating ``/opt/radiant/.venv`` can break the running deployer.
2. **Manual DB migrations only:** never reads ``/etc/radiant/admin.env`` and
   never runs ``db.migrate``. Before draining or pulling, inspects
   ``db/migrations/*.sql`` on ``origin/<branch>`` and compares against live
   ``schema_migrations`` (using least-privilege ``/etc/radiant/api.env``). If
   any new or altered migration is not yet applied, defers the deploy cleanly,
   keeps workers running, and sends a deduplicated operator alert.
3. **Never interrupts an active round or gating submission:** sets the runtime
   claim gate (``/run/radiant-deploy/state.json``) to ``draining``, acquires
   the exclusive ``flock`` on ``/run/radiant-deploy/activity.lock`` (which
   ``radiant-worker`` and ``radiant-round-worker`` hold shared for each
   claim+execution cycle), double-checks Neon DB for running rounds or
   active-lease gating submissions, and waits for active backup/audit jobs.
4. **Safe git hygiene:** runs all git commands as the repository owner (no
   ``dubious ownership`` errors, no root-owned ``.git/`` files), requires a
   clean tracked worktree on the configured branch, and enforces fast-forward
   updates only.
5. **Post-deploy health check + automatic rollback:** verifies ``/health`` and
   strictly ``active`` systemd states across a brief soak window; on any apply
   or health failure, rolls back to the previous commit, records
   ``failed_commit`` so the 60s timer does not retry-loop, and alerts.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import pwd
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable
import urllib.error
import urllib.parse
import urllib.request

SCHEMA_VERSION = 1
ALERT_DEDUP_S = 1800  # 30 minutes between identical alert reminders
MANAGED_SERVICES = (
    "radiant-api",
    "radiant-watcher",
    "radiant-worker",
    "radiant-round-worker",
    "radiant-weights",
)
PRE_APPLY_STOP_SERVICES = (
    "radiant-worker",
    "radiant-round-worker",
    "radiant-watcher",
    "radiant-weights",
)
ONESHOT_GUARD_SERVICES = (
    "radiant-db-backup",
    "radiant-usage-audit",
)


def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


def _now_iso() -> str:
    return _now_utc().strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_iso(raw: str) -> datetime | None:
    if not raw:
        return None
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None


def _env_int(name: str, default: int, env: dict[str, str] | None = None) -> int:
    src = env if env is not None else os.environ
    raw = (src.get(name) or "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def parse_env_file(path: Path) -> dict[str, str]:
    """Parse a systemd ``EnvironmentFile`` (single/double quotes, comments)."""
    if not path.is_file():
        return {}
    out: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip()
        if len(v) >= 2 and v[0] == "'" and v[-1] == "'":
            v = v[1:-1]
        elif len(v) >= 2 and v[0] == '"' and v[-1] == '"':
            v = re.sub(r'\\([\\"$`])', r"\1", v[1:-1])
        out[k] = v
    return out


def read_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def write_json_atomic(path: Path, payload: dict[str, Any], *, mode: int = 0o644) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp_name, mode)
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


@dataclass(frozen=True)
class DeployConfig:
    repo_dir: Path
    branch: str = "main"
    remote: str = "origin"
    install_dir: Path = Path("/opt/radiant")
    etc_dir: Path = Path("/etc/radiant")
    runtime_dir: Path = Path("/run/radiant-deploy")
    state_dir: Path = Path("/var/lib/radiant/deploy")
    api_health_url: str = "http://127.0.0.1:8000/health"
    health_timeout_s: int = 45
    stop_timeout_s: int = 60
    drain_warn_s: int = 7200
    soak_s: int = 3
    notify_on_success: bool = False
    git_user: str = ""

    @property
    def deploy_lock_path(self) -> Path:
        return self.runtime_dir / "deploy.lock"

    @property
    def activity_lock_path(self) -> Path:
        return self.runtime_dir / "activity.lock"

    @property
    def runtime_state_path(self) -> Path:
        return self.runtime_dir / "state.json"

    @property
    def persistent_state_path(self) -> Path:
        return self.state_dir / "persistent.json"

    @property
    def hold_path(self) -> Path:
        return self.state_dir / "hold"

    @property
    def retry_path(self) -> Path:
        return self.state_dir / "retry"

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> DeployConfig:
        src = dict(env if env is not None else os.environ)
        etc_dir = Path(src.get("RADIANT_ETC_DIR") or "/etc/radiant")
        # Load deploy.env as fallback defaults without overriding explicit env vars.
        file_env = parse_env_file(etc_dir / "deploy.env")
        merged = {**file_env, **{k: v for k, v in src.items() if v != ""}}

        repo_raw = (merged.get("RADIANT_DEPLOY_REPO") or "").strip()
        repo_dir = Path(repo_raw) if repo_raw else Path("/home/ubuntu/RADiant-subnet")
        return cls(
            repo_dir=repo_dir,
            branch=(merged.get("RADIANT_DEPLOY_BRANCH") or "main").strip() or "main",
            remote=(merged.get("RADIANT_DEPLOY_REMOTE") or "origin").strip() or "origin",
            install_dir=Path((merged.get("RADIANT_INSTALL_DIR") or "/opt/radiant").strip()),
            etc_dir=etc_dir,
            runtime_dir=Path((merged.get("RADIANT_DEPLOY_RUNTIME_DIR") or "/run/radiant-deploy").strip()),
            state_dir=Path((merged.get("RADIANT_DEPLOY_STATE_DIR") or "/var/lib/radiant/deploy").strip()),
            api_health_url=(merged.get("RADIANT_DEPLOY_API_HEALTH_URL") or "http://127.0.0.1:8000/health").strip(),
            health_timeout_s=max(5, _env_int("RADIANT_DEPLOY_HEALTH_TIMEOUT_S", 45, merged)),
            stop_timeout_s=max(5, _env_int("RADIANT_DEPLOY_STOP_TIMEOUT_S", 60, merged)),
            drain_warn_s=max(60, _env_int("RADIANT_DEPLOY_DRAIN_WARN_S", 7200, merged)),
            soak_s=max(0, _env_int("RADIANT_DEPLOY_SOAK_S", 3, merged)),
            notify_on_success=(merged.get("RADIANT_DEPLOY_NOTIFY_ON_SUCCESS") or "").strip() in ("1", "true", "yes"),
            git_user=(merged.get("RADIANT_DEPLOY_GIT_USER") or "").strip(),
        )


@dataclass
class DbProbeResult:
    ok: bool
    error: str = ""
    applied_migrations: dict[str, str] = field(default_factory=dict)
    running_rounds: list[dict[str, Any]] = field(default_factory=list)
    gating_submissions: list[dict[str, Any]] = field(default_factory=list)
    open_scoring_rules: tuple[str, ...] = ()
    open_scoring_features: tuple[str, ...] = ()


@dataclass(frozen=True)
class MigrationDiff:
    pending: tuple[str, ...] = ()
    mismatched: tuple[str, ...] = ()
    unknown_in_db: tuple[str, ...] = ()

    @property
    def has_issues(self) -> bool:
        return bool(self.pending or self.mismatched or self.unknown_in_db)


def compare_migrations(
    target_migrations: dict[str, str],
    applied_migrations: dict[str, str],
) -> MigrationDiff:
    """Compare ``origin/<branch>:db/migrations/*.sql`` against ``schema_migrations``."""
    pending = tuple(sorted(v for v in target_migrations if v not in applied_migrations))
    mismatched = tuple(
        sorted(
            v
            for v, digest in target_migrations.items()
            if v in applied_migrations and applied_migrations[v] != digest
        )
    )
    unknown_in_db = tuple(sorted(v for v in applied_migrations if v not in target_migrations))
    return MigrationDiff(pending=pending, mismatched=mismatched, unknown_in_db=unknown_in_db)


def _ensure_activity_lock_file(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(path), os.O_RDWR | os.O_CREAT, 0o644)
    os.close(fd)
    try:
        os.chmod(path, 0o644)
    except OSError:
        pass


class _FileLock:
    def __init__(self, fd: int) -> None:
        self.fd = fd

    @classmethod
    def try_acquire(cls, path: Path, *, mode: int = 0o644) -> _FileLock | None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(path), os.O_RDWR | os.O_CREAT, mode)
        try:
            os.chmod(path, mode)
        except OSError:
            pass
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            return None
        except BaseException:
            os.close(fd)
            raise
        return cls(fd)

    def release(self) -> None:
        if self.fd >= 0:
            fd = self.fd
            self.fd = -1
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)


def _git_owner_kwargs(repo_dir: Path, git_user: str) -> dict[str, Any]:
    """Drop privileges to the repo owner when running as root so git never hits
    ``dubious ownership`` or leaves root-owned files inside ``.git/``.
    """
    if os.geteuid() != 0:
        return {}
    try:
        if git_user:
            pw = pwd.getpwnam(git_user)
            uid, gid, home = pw.pw_uid, pw.pw_gid, pw.pw_dir
        else:
            st = os.stat(repo_dir)
            uid, gid = st.st_uid, st.st_gid
            try:
                home = pwd.getpwuid(uid).pw_dir
            except KeyError:
                home = "/tmp"
        if uid == 0:
            return {}
        env = dict(os.environ)
        env["HOME"] = home
        return {"user": uid, "group": gid, "env": env}
    except (OSError, KeyError):
        return {}


def _run_git(cfg: DeployConfig, *args: str, timeout: int = 120) -> subprocess.CompletedProcess[str]:
    kwargs = _git_owner_kwargs(cfg.repo_dir, cfg.git_user)
    return subprocess.run(
        ["git", "-C", str(cfg.repo_dir), *args],
        capture_output=True,
        text=True,
        timeout=timeout,
        **kwargs,
    )


def read_git_migrations(cfg: DeployConfig, ref: str) -> dict[str, str]:
    """Read ``db/migrations/*.sql`` versions and SHA-256 digests directly from a git ref."""
    ls = _run_git(cfg, "ls-tree", "--name-only", ref, "db/migrations/")
    if ls.returncode != 0:
        raise RuntimeError(f"git ls-tree {ref} db/migrations/ failed: {ls.stderr.strip()}")
    out: dict[str, str] = {}
    for rel in sorted(line.strip() for line in ls.stdout.splitlines() if line.strip()):
        if not rel.endswith(".sql"):
            continue
        version = Path(rel).stem
        kwargs = _git_owner_kwargs(cfg.repo_dir, cfg.git_user)
        blob = subprocess.run(
            ["git", "-C", str(cfg.repo_dir), "show", f"{ref}:{rel}"],
            capture_output=True,
            timeout=60,
            **kwargs,
        )
        if blob.returncode != 0:
            err = blob.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"git show {ref}:{rel} failed: {err}")
        out[version] = hashlib.sha256(blob.stdout).hexdigest()
    return out


_DB_PROBE_CODE = r"""
import json, os, sys
from db.connection import connect

url = (os.environ.get("RADIANT_DATABASE_URL") or "").strip()
if not url:
    print(json.dumps({"ok": False, "error": "RADIANT_DATABASE_URL is empty in api.env"}))
    sys.exit(0)

try:
    with connect(url, autocommit=True) as conn:
        mig_rows = conn.execute(
            "SELECT version, sha256 FROM schema_migrations ORDER BY version"
        ).fetchall()
        round_rows = conn.execute(
            "SELECT id, campaign_id, round_ordinal, started_at, heartbeat_at "
            "FROM rounds WHERE status = 'running' ORDER BY id"
        ).fetchall()
        sub_rows = conn.execute(
            "SELECT id, campaign_id, state, lease_until "
            "FROM submissions WHERE state = 'gating' AND (lease_until IS NULL OR lease_until > now()) "
            "ORDER BY id"
        ).fetchall()
        rule_rows = conn.execute(
            "SELECT DISTINCT COALESCE(manifest->'scoring_rule'->>'name', 'weighted_quality_speed_cost_v1') AS rule_name, "
            "COALESCE(manifest->'scoring_rule'->>'metric_aggregation', 'arithmetic') AS metric_agg, "
            "COALESCE(manifest->'scoring_rule'->>'label_aggregation', 'arithmetic') AS label_agg, "
            "COALESCE(manifest->'scoring_rule'->>'efficiency_scaling', 'linear') AS eff_scaling, "
            "(CASE WHEN jsonb_typeof(manifest->'scoring_rule'->'min_overtake_pauroc_gain') = 'number' "
            "AND (manifest->'scoring_rule'->>'min_overtake_pauroc_gain')::double precision > 0 "
            "THEN 'positive' ELSE 'none' END) AS min_pauroc_gain_mode, "
            "(CASE WHEN jsonb_typeof(manifest->'scoring_rule'->'min_overtake_error_reduction') = 'number' "
            "AND (manifest->'scoring_rule'->>'min_overtake_error_reduction')::double precision > 0 "
            "THEN 'set' ELSE 'none' END) AS min_err_red_mode, "
            "(CASE WHEN jsonb_typeof(manifest->'scoring_rule'->'clinical_overtake_quality_only') = 'boolean' "
            "AND (manifest->'scoring_rule'->>'clinical_overtake_quality_only')::boolean "
            "THEN 'true' ELSE 'false' END) AS clinical_q_only_mode, "
            "(CASE WHEN jsonb_typeof(manifest->'scoring_rule'->'require_non_regressing_quality') = 'boolean' "
            "AND (manifest->'scoring_rule'->>'require_non_regressing_quality')::boolean "
            "THEN 'true' ELSE 'false' END) AS req_non_regressing_q, "
            "(CASE WHEN jsonb_typeof(manifest->'scoring_rule'->'anchor_quality_margin') = 'number' "
            "THEN 'set' ELSE 'none' END) AS anchor_margin_mode, "
            "(CASE WHEN jsonb_typeof(manifest->'scoring_rule'->'efficiency_overtake') = 'object' "
            "THEN 'enabled' ELSE 'none' END) AS eff_overtake_mode, "
            "(CASE WHEN jsonb_typeof(manifest->'scoring_rule'->'efficiency_overtake') = 'object' "
            "AND (jsonb_typeof(manifest->'scoring_rule'->'efficiency_overtake'->'max_label_q_drop') = 'number' "
            "OR jsonb_typeof(manifest->'scoring_rule'->'efficiency_overtake'->'max_label_pauroc_drop') = 'number') "
            "THEN 'enabled' ELSE 'none' END) AS eff_overtake_per_label_mode, "
            "(CASE WHEN NOT (COALESCE(manifest->'harness', '{}'::jsonb) ? 'max_batch_size') "
            "OR jsonb_typeof(manifest->'harness'->'max_batch_size') = 'null' "
            "THEN 'true' ELSE 'false' END) AS harness_batch_free "
            "FROM campaigns WHERE status IN ('open', 'submissions_closed') "
            "ORDER BY rule_name, metric_agg, label_agg, eff_scaling, min_pauroc_gain_mode, min_err_red_mode, clinical_q_only_mode, req_non_regressing_q, anchor_margin_mode, eff_overtake_mode, eff_overtake_per_label_mode, harness_batch_free"
        ).fetchall()
    open_features = sorted({
        f"{k}={r[col]}"
        for r in rule_rows
        for k, col, default_v in (
            ("metric_aggregation", "metric_agg", "arithmetic"),
            ("label_aggregation", "label_agg", "arithmetic"),
            ("efficiency_scaling", "eff_scaling", "linear"),
            ("min_overtake_pauroc_gain", "min_pauroc_gain_mode", "none"),
            ("min_overtake_error_reduction", "min_err_red_mode", "none"),
            ("clinical_overtake_quality_only", "clinical_q_only_mode", "false"),
            ("require_non_regressing_quality", "req_non_regressing_q", "false"),
            ("anchor_quality_margin", "anchor_margin_mode", "none"),
            ("efficiency_overtake", "eff_overtake_mode", "none"),
            ("efficiency_overtake_per_label", "eff_overtake_per_label_mode", "none"),
            ("harness_batch_free", "harness_batch_free", "false"),
        )
        if r.get(col) and str(r[col]) != default_v
    })
    print(json.dumps({
        "ok": True,
        "applied_migrations": {str(r["version"]): str(r["sha256"]) for r in mig_rows},
        "running_rounds": [
            {
                "id": int(r["id"]),
                "campaign_id": str(r["campaign_id"]),
                "round_ordinal": int(r["round_ordinal"]),
                "started_at": str(r["started_at"]),
                "heartbeat_at": str(r["heartbeat_at"]),
            }
            for r in round_rows
        ],
        "gating_submissions": [
            {
                "id": int(r["id"]),
                "campaign_id": str(r["campaign_id"]),
                "state": str(r["state"]),
                "lease_until": str(r["lease_until"]) if r["lease_until"] is not None else None,
            }
            for r in sub_rows
        ],
        "open_scoring_rules": sorted({str(r["rule_name"]) for r in rule_rows if r.get("rule_name")}),
        "open_scoring_features": open_features,
    }))
except Exception as exc:
    print(json.dumps({"ok": False, "error": f"{exc.__class__.__name__}: {exc}"}))
"""


_PSQL_PROBE_SQL = (
    "SELECT json_build_object("
    "'ok', true, "
    "'applied_migrations', COALESCE((SELECT json_object_agg(version, sha256) FROM schema_migrations), '{}'::json), "
    "'running_rounds', COALESCE((SELECT json_agg(json_build_object("
    "'id', id, 'campaign_id', campaign_id, 'round_ordinal', round_ordinal, "
    "'started_at', started_at, 'heartbeat_at', heartbeat_at) ORDER BY id) "
    "FROM rounds WHERE status = 'running'), '[]'::json), "
    "'gating_submissions', COALESCE((SELECT json_agg(json_build_object("
    "'id', id, 'campaign_id', campaign_id, 'state', state, 'lease_until', lease_until) ORDER BY id) "
    "FROM submissions WHERE state = 'gating' AND (lease_until IS NULL OR lease_until > now())), '[]'::json), "
    "'open_scoring_rules', COALESCE((SELECT json_agg(DISTINCT "
    "COALESCE(manifest->'scoring_rule'->>'name', 'weighted_quality_speed_cost_v1')) "
    "FROM campaigns WHERE status IN ('open', 'submissions_closed')), '[]'::json), "
    "'open_scoring_features', COALESCE((SELECT json_agg(DISTINCT feat) FROM ("
    "SELECT 'metric_aggregation=' || (manifest->'scoring_rule'->>'metric_aggregation') AS feat "
    "FROM campaigns WHERE status IN ('open', 'submissions_closed') "
    "AND COALESCE(manifest->'scoring_rule'->>'metric_aggregation', 'arithmetic') <> 'arithmetic' "
    "UNION "
    "SELECT 'label_aggregation=' || (manifest->'scoring_rule'->>'label_aggregation') AS feat "
    "FROM campaigns WHERE status IN ('open', 'submissions_closed') "
    "AND COALESCE(manifest->'scoring_rule'->>'label_aggregation', 'arithmetic') <> 'arithmetic' "
    "UNION "
    "SELECT 'efficiency_scaling=' || (manifest->'scoring_rule'->>'efficiency_scaling') AS feat "
    "FROM campaigns WHERE status IN ('open', 'submissions_closed') "
    "AND COALESCE(manifest->'scoring_rule'->>'efficiency_scaling', 'linear') <> 'linear' "
    "UNION "
    "SELECT 'min_overtake_pauroc_gain=positive' AS feat "
    "FROM campaigns WHERE status IN ('open', 'submissions_closed') "
    "AND jsonb_typeof(manifest->'scoring_rule'->'min_overtake_pauroc_gain') = 'number' "
    "AND (manifest->'scoring_rule'->>'min_overtake_pauroc_gain')::double precision > 0 "
    "UNION "
    "SELECT 'min_overtake_error_reduction=set' AS feat "
    "FROM campaigns WHERE status IN ('open', 'submissions_closed') "
    "AND jsonb_typeof(manifest->'scoring_rule'->'min_overtake_error_reduction') = 'number' "
    "AND (manifest->'scoring_rule'->>'min_overtake_error_reduction')::double precision > 0 "
    "UNION "
    "SELECT 'clinical_overtake_quality_only=true' AS feat "
    "FROM campaigns WHERE status IN ('open', 'submissions_closed') "
    "AND jsonb_typeof(manifest->'scoring_rule'->'clinical_overtake_quality_only') = 'boolean' "
    "AND (manifest->'scoring_rule'->>'clinical_overtake_quality_only')::boolean "
    "UNION "
    "SELECT 'require_non_regressing_quality=true' AS feat "
    "FROM campaigns WHERE status IN ('open', 'submissions_closed') "
    "AND jsonb_typeof(manifest->'scoring_rule'->'require_non_regressing_quality') = 'boolean' "
    "AND (manifest->'scoring_rule'->>'require_non_regressing_quality')::boolean "
    "UNION "
    "SELECT 'anchor_quality_margin=set' AS feat "
    "FROM campaigns WHERE status IN ('open', 'submissions_closed') "
    "AND jsonb_typeof(manifest->'scoring_rule'->'anchor_quality_margin') = 'number' "
    "UNION "
    "SELECT 'efficiency_overtake=enabled' AS feat "
    "FROM campaigns WHERE status IN ('open', 'submissions_closed') "
    "AND jsonb_typeof(manifest->'scoring_rule'->'efficiency_overtake') = 'object' "
    "UNION "
    "SELECT 'efficiency_overtake_per_label=enabled' AS feat "
    "FROM campaigns WHERE status IN ('open', 'submissions_closed') "
    "AND jsonb_typeof(manifest->'scoring_rule'->'efficiency_overtake') = 'object' "
    "AND (jsonb_typeof(manifest->'scoring_rule'->'efficiency_overtake'->'max_label_q_drop') = 'number' "
    "OR jsonb_typeof(manifest->'scoring_rule'->'efficiency_overtake'->'max_label_pauroc_drop') = 'number') "
    "UNION "
    "SELECT 'harness_batch_free=true' AS feat "
    "FROM campaigns WHERE status IN ('open', 'submissions_closed') "
    "AND (NOT (COALESCE(manifest->'harness', '{}'::jsonb) ? 'max_batch_size') "
    "OR jsonb_typeof(manifest->'harness'->'max_batch_size') = 'null')"
    ") AS f), '[]'::json)"
    ")::text;"
)


def _pg_env_from_url(db_url: str) -> dict[str, str]:
    """Map a PostgreSQL URI to ``PG*`` env vars so credentials never appear in argv."""
    parsed = urllib.parse.urlsplit(db_url)
    env: dict[str, str] = {
        "PATH": os.environ.get("PATH", "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"),
        "PGCONNECT_TIMEOUT": "10",
    }
    if parsed.hostname:
        env["PGHOST"] = parsed.hostname
    if parsed.port:
        env["PGPORT"] = str(parsed.port)
    dbname = urllib.parse.unquote(parsed.path.lstrip("/"))
    if dbname:
        env["PGDATABASE"] = dbname
    if parsed.username is not None:
        env["PGUSER"] = urllib.parse.unquote(parsed.username)
    if parsed.password is not None:
        env["PGPASSWORD"] = urllib.parse.unquote(parsed.password)
    qs = urllib.parse.parse_qs(parsed.query, keep_blank_values=False)
    for param, env_key in (
        ("sslmode", "PGSSLMODE"),
        ("sslrootcert", "PGSSLROOTCERT"),
        ("channel_binding", "PGCHANNELBINDING"),
        ("options", "PGOPTIONS"),
    ):
        vals = qs.get(param)
        if vals and vals[-1].strip():
            env[env_key] = vals[-1].strip()
    return env


def _parse_probe_json(raw: str) -> DbProbeResult:
    try:
        data = json.loads(raw.strip())
    except ValueError:
        return DbProbeResult(ok=False, error=f"invalid db probe json: {raw.strip()[:200]}")
    if not isinstance(data, dict) or not data.get("ok"):
        err = data.get("error") if isinstance(data, dict) else "unexpected payload"
        return DbProbeResult(ok=False, error=str(err or "unknown db probe error"))
    return DbProbeResult(
        ok=True,
        applied_migrations={str(k): str(v) for k, v in (data.get("applied_migrations") or {}).items()},
        running_rounds=list(data.get("running_rounds") or []),
        gating_submissions=list(data.get("gating_submissions") or []),
        open_scoring_rules=tuple(sorted({str(r) for r in (data.get("open_scoring_rules") or []) if r})),
        open_scoring_features=tuple(sorted({str(f) for f in (data.get("open_scoring_features") or []) if f})),
    )


_SCORING_RULE_RE = re.compile(r"\bweighted_quality_speed_cost_v\d+\b")
_QUOTED_STR_RE = re.compile(r"""['"]([^'"]+)['"]""")


def _supported_quality_modes(quality_src: str, key: str) -> set[str]:
    """Extract supported values for ``key`` (e.g. ``metric_aggregation``) from ``round/quality.py``."""
    m = re.search(rf"""if\s+{re.escape(key)}\s+not\s+in\s*\(([^)]*)\)""", quality_src)
    if not m:
        return {"arithmetic"}
    return set(_QUOTED_STR_RE.findall(m.group(1))) or {"arithmetic"}


def _supported_efficiency_scalings(score_src: str) -> set[str]:
    """Extract supported ``efficiency_scaling`` values from ``round/score.py``."""
    m = re.search(r"SUPPORTED_EFFICIENCY_SCALINGS[^{]*\{([^}]*)\}", score_src, re.S)
    if not m:
        return {"linear"}
    return set(_QUOTED_STR_RE.findall(m.group(1))) or {"linear"}


def _incompatible_open_scoring_rules(
    cfg: DeployConfig,
    ops: SystemOps,
    commit: str,
    open_scoring_rules: tuple[str, ...],
    open_scoring_features: tuple[str, ...] = (),
) -> list[str]:
    """Return active-campaign scoring rules or quality features not supported by ``commit``.

    Pre-v2 commits contain no explicit rule name in ``round/score.py`` and only
    implement ``weighted_quality_speed_cost_v1``; v2+ commits list every
    supported rule name verbatim. Non-default quality features (such as
    ``metric_aggregation=geometric`` or ``label_aggregation=geometric``) are
    verified against ``commit:round/quality.py``, and ``efficiency_scaling`` is
    verified against ``commit:round/score.py``. Fails closed if any required
    file cannot be inspected when active campaigns require them.
    """
    incompatible: list[str] = []
    score_src: str | None = None
    score_needed = bool(open_scoring_rules) or any(
        f.startswith(
            (
                "efficiency_scaling=",
                "anchor_quality_margin=",
                "efficiency_overtake_per_label=",
                "min_overtake_error_reduction=",
                "clinical_overtake_quality_only=",
            )
        )
        for f in open_scoring_features
    )
    if score_needed:
        proc = ops.run_git(cfg, "show", f"{commit}:round/score.py")
        if proc.returncode == 0:
            score_src = proc.stdout
    if open_scoring_rules:
        if score_src is None:
            incompatible.extend(open_scoring_rules)
        else:
            found = set(_SCORING_RULE_RE.findall(score_src))
            supported = found if found else {"weighted_quality_speed_cost_v1"}
            incompatible.extend(rule for rule in open_scoring_rules if rule not in supported)
    if open_scoring_features:
        efficiency_features = [f for f in open_scoring_features if f.startswith("efficiency_scaling=")]
        anchor_features = [f for f in open_scoring_features if f.startswith("anchor_quality_margin=")]
        ranking_features = [
            f
            for f in open_scoring_features
            if f.startswith(
                (
                    "min_overtake_pauroc_gain=",
                    "min_overtake_error_reduction=",
                    "clinical_overtake_quality_only=",
                    "require_non_regressing_quality=",
                    "efficiency_overtake=",
                    "efficiency_overtake_per_label=",
                )
            )
        ]
        harness_features = [f for f in open_scoring_features if f.startswith("harness_batch_free=")]
        quality_features = [
            f
            for f in open_scoring_features
            if not f.startswith("min_overtake_pauroc_gain=")
            and not f.startswith("min_overtake_error_reduction=")
            and not f.startswith("clinical_overtake_quality_only=")
            and not f.startswith("require_non_regressing_quality=")
            and not f.startswith("efficiency_overtake=")
            and not f.startswith("efficiency_overtake_per_label=")
            and not f.startswith("efficiency_scaling=")
            and not f.startswith("anchor_quality_margin=")
            and not f.startswith("harness_batch_free=")
        ]
        if efficiency_features:
            if score_src is None:
                incompatible.extend(efficiency_features)
            else:
                supported_eff = _supported_efficiency_scalings(score_src)
                for feat in efficiency_features:
                    _, val = feat.split("=", 1)
                    if val not in supported_eff:
                        incompatible.append(feat)
        if anchor_features:
            anchor_ok = score_src is not None and "anchor_quality_margin" in score_src
            for feat in anchor_features:
                if feat != "anchor_quality_margin=set" or not anchor_ok:
                    incompatible.append(feat)
        if quality_features:
            q_proc = ops.run_git(cfg, "show", f"{commit}:round/quality.py")
            if q_proc.returncode != 0:
                incompatible.extend(quality_features)
            else:
                for feat in quality_features:
                    if "=" not in feat:
                        incompatible.append(feat)
                        continue
                    key, val = feat.split("=", 1)
                    if val not in _supported_quality_modes(q_proc.stdout, key):
                        incompatible.append(feat)
        if ranking_features:
            rk_proc = ops.run_git(cfg, "show", f"{commit}:round/rank.py")
            rn_proc = ops.run_git(cfg, "show", f"{commit}:round/runner.py")
            pauroc_rank_ok = (
                rk_proc.returncode == 0
                and rn_proc.returncode == 0
                and "min_overtake_pauroc_gain" in rk_proc.stdout
                and "min_overtake_pauroc_gain" in rn_proc.stdout
            )
            non_reg_q_ok = (
                rk_proc.returncode == 0
                and rn_proc.returncode == 0
                and "require_non_regressing_quality" in rk_proc.stdout
                and "require_non_regressing_quality" in rn_proc.stdout
            )
            eff_overtake_ok = (
                rk_proc.returncode == 0
                and rn_proc.returncode == 0
                and "efficiency_overtake" in rk_proc.stdout
                and "efficiency_overtake" in rn_proc.stdout
            )
            rank_and_score_src = rk_proc.stdout + "\n" + (score_src or "")
            eff_overtake_per_label_ok = (
                eff_overtake_ok
                and "max_label_pauroc_drop" in rank_and_score_src
                and "max_label_q_drop" in rank_and_score_src
                and "eligible_label_aurocs" in rn_proc.stdout
                and "eligible_label_qualities" in rn_proc.stdout
            )
            min_err_red_ok = (
                rk_proc.returncode == 0
                and rn_proc.returncode == 0
                and score_src is not None
                and "min_overtake_error_reduction" in score_src
                and "min_overtake_error_reduction" in rk_proc.stdout
                and "min_overtake_error_reduction" in rn_proc.stdout
            )
            clinical_q_only_ok = (
                rk_proc.returncode == 0
                and rn_proc.returncode == 0
                and score_src is not None
                and "clinical_overtake_quality_only" in score_src
                and "clinical_overtake_quality_only" in rk_proc.stdout
                and "clinical_overtake_quality_only" in rn_proc.stdout
            )
            for feat in ranking_features:
                if feat == "min_overtake_pauroc_gain=positive":
                    if not pauroc_rank_ok:
                        incompatible.append(feat)
                elif feat == "min_overtake_error_reduction=set":
                    if not min_err_red_ok:
                        incompatible.append(feat)
                elif feat == "clinical_overtake_quality_only=true":
                    if not clinical_q_only_ok:
                        incompatible.append(feat)
                elif feat == "require_non_regressing_quality=true":
                    if not non_reg_q_ok:
                        incompatible.append(feat)
                elif feat == "efficiency_overtake=enabled":
                    if not eff_overtake_ok:
                        incompatible.append(feat)
                elif feat == "efficiency_overtake_per_label=enabled":
                    if not eff_overtake_per_label_ok:
                        incompatible.append(feat)
                else:
                    incompatible.append(feat)
        if harness_features:
            m_proc = ops.run_git(cfg, "show", f"{commit}:campaign/models.py")
            ch_proc = ops.run_git(cfg, "show", f"{commit}:radiant_sdk/checks.py")
            c_proc = ops.run_git(cfg, "show", f"{commit}:radiant_sdk/coordinator.py")
            batch_free_ok = (
                m_proc.returncode == 0
                and ch_proc.returncode == 0
                and c_proc.returncode == 0
                and "def validate_harness" in m_proc.stdout
                and 'v.get("max_batch_size"' not in m_proc.stdout
                and "is_inference_base_class" not in m_proc.stdout
                and "max_batch_size" not in ch_proc.stdout
                and "drive_inference_round" in c_proc.stdout
            )
            for feat in harness_features:
                if feat != "harness_batch_free=true" or not batch_free_ok:
                    incompatible.append(feat)
    return sorted(set(incompatible))


def _workers_blocked_by_rules(bad_rules: list[str]) -> tuple[str, ...]:
    """Return worker services that must stay stopped when ``bad_rules`` is non-empty.

    Batch-free campaigns (omitting ``harness.max_batch_size``) also require PR #63+
    ``radiant-worker`` (gating worker), not just ``radiant-round-worker``.
    """
    if "harness_batch_free=true" in bad_rules:
        return ("radiant-round-worker", "radiant-worker")
    return ("radiant-round-worker",)


def _probe_db_via_psql(psql_bin: str, db_url: str) -> DbProbeResult:
    try:
        proc = subprocess.run(
            [psql_bin, "-X", "-A", "-t", "-q", "-v", "ON_ERROR_STOP=1", "-c", _PSQL_PROBE_SQL],
            env=_pg_env_from_url(db_url),
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return DbProbeResult(ok=False, error=f"psql probe failed: {exc}")
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()[:400]
        return DbProbeResult(ok=False, error=f"psql probe exited {proc.returncode}: {detail}")
    return _parse_probe_json(proc.stdout)


def probe_db_state(cfg: DeployConfig) -> DbProbeResult:
    """Query ``schema_migrations``, active rounds, and active gating submissions.

    Uses ``/etc/radiant/api.env`` (least-privilege ``radiant_api`` pooled role)
    and prefers the system ``psql`` binary (from ``postgresql-client-18``) so
    database probes remain operational even if ``/opt/radiant/.venv`` is broken
    during installation recovery. Falls back to ``/opt/radiant/.venv/bin/python``
    when ``psql`` is unavailable. Never touches ``/etc/radiant/admin.env``.
    """
    api_env_path = cfg.etc_dir / "api.env"
    if not api_env_path.is_file():
        return DbProbeResult(ok=False, error=f"missing {api_env_path}")
    api_env = parse_env_file(api_env_path)
    db_url = (api_env.get("RADIANT_DATABASE_URL") or "").strip()
    if not db_url:
        return DbProbeResult(ok=False, error=f"RADIANT_DATABASE_URL not set in {api_env_path}")

    psql_bin = shutil.which("psql")
    if psql_bin:
        return _probe_db_via_psql(psql_bin, db_url)

    venv_py = cfg.install_dir / ".venv" / "bin" / "python"
    py_bin = str(venv_py) if venv_py.is_file() else sys.executable
    sub_env = {
        "PATH": os.environ.get("PATH", "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"),
        "PYTHONPATH": str(cfg.install_dir),
        "RADIANT_DATABASE_URL": db_url,
    }
    try:
        proc = subprocess.run(
            [py_bin, "-c", _DB_PROBE_CODE],
            cwd=str(cfg.install_dir) if cfg.install_dir.is_dir() else None,
            env=sub_env,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return DbProbeResult(ok=False, error=f"db probe subprocess failed: {exc}")

    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()[:400]
        return DbProbeResult(ok=False, error=f"db probe exited {proc.returncode}: {detail}")
    return _parse_probe_json(proc.stdout)


def _send_webhook_alert(
    cfg: DeployConfig,
    *,
    severity: str,
    title: str,
    detail: str,
) -> bool:
    """Stdlib-only webhook sender compatible with ``ops/alerts.py`` and ``/etc/radiant/alerts.env``."""
    alert_env = parse_env_file(cfg.etc_dir / "alerts.env")
    url = (alert_env.get("RADIANT_ALERT_WEBHOOK_URL") or "").strip()
    if not url:
        return False
    fmt = (alert_env.get("RADIANT_ALERT_WEBHOOK_FORMAT") or "auto").strip().lower()
    if fmt == "auto":
        host = (urllib.parse.urlsplit(url).hostname or "").lower()
        if host in ("discord.com", "discordapp.com") or host.endswith(".discord.com") or host.endswith(".discordapp.com"):
            fmt = "discord"
        elif host == "hooks.slack.com" or host.endswith(".slack.com"):
            fmt = "slack"
        else:
            fmt = "json"
    network = alert_env.get("RADIANT_NETWORK") or ""
    netuid = alert_env.get("RADIANT_NETUID") or ""
    net_tag = f"{network}:{netuid}" if network and netuid else (network or "unknown")
    hostname = socket.gethostname()
    summary = f"[RADiant {severity.upper()}] ({net_tag} @ {hostname}) radiant-deploy: {title.strip()[:200]}"
    body_text = f"{summary}\n{detail.strip()[:1400]}" if detail.strip() else summary

    if fmt == "discord":
        payload: dict[str, Any] = {"content": body_text[:1950]}
    elif fmt == "slack":
        payload = {"text": body_text[:3000]}
    else:
        payload = {
            "severity": severity,
            "source": "radiant-deploy",
            "title": title.strip()[:200],
            "detail": detail.strip()[:1400],
            "host": hostname,
            "network": network,
            "netuid": netuid,
            "timestamp": _now_iso(),
        }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "User-Agent": "radiant-deploy/1.0"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return 200 <= int(getattr(resp, "status", 200)) < 300
    except Exception:
        return False


def _systemctl(*args: str, timeout: int = 60) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["systemctl", *args],
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def _service_active_state(unit: str) -> str:
    proc = _systemctl("show", "-p", "ActiveState", "--value", f"{unit}.service", timeout=15)
    if proc.returncode != 0:
        return "unknown"
    return proc.stdout.strip()


def _service_is_strictly_active(unit: str) -> bool:
    return _service_active_state(unit) == "active"


def _service_is_running_or_starting(unit: str) -> bool:
    return _service_active_state(unit) in ("active", "activating", "reloading")


def _api_health_ok(url: str) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=5) as resp:
            if int(getattr(resp, "status", 0)) != 200:
                return False
            body = json.loads(resp.read().decode("utf-8"))
            return bool(isinstance(body, dict) and body.get("ok") is True)
    except Exception:
        return False


@dataclass
class SystemOps:
    """Injectable OS/subprocess hooks so every coordinator path is unit-testable."""

    run_git: Callable[..., subprocess.CompletedProcess[str]]
    read_git_migrations: Callable[[DeployConfig, str], dict[str, str]]
    probe_db: Callable[[DeployConfig], DbProbeResult]
    service_active_state: Callable[[str], str]
    stop_services: Callable[[list[str], int], tuple[bool, str]]
    start_services: Callable[[list[str]], tuple[bool, str]]
    restart_service: Callable[[str], tuple[bool, str]]
    run_installer: Callable[[DeployConfig], tuple[bool, str]]
    reload_caddy: Callable[[], tuple[bool, str]]
    check_api_health: Callable[[str], bool]
    send_alert: Callable[..., bool]
    sleep: Callable[[float], None] = time.sleep


def _default_stop_services(units: list[str], timeout_s: int) -> tuple[bool, str]:
    if not units:
        return True, ""
    full_units = [f"{u}.service" for u in units]
    try:
        proc = _systemctl("stop", "--no-block", *full_units, timeout=30)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, f"systemctl stop error: {exc}"
    if proc.returncode != 0:
        return False, f"systemctl stop failed: {proc.stderr.strip()[:300]}"
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        remaining = [u for u in units if _service_active_state(u) not in ("inactive", "failed")]
        if not remaining:
            return True, ""
        time.sleep(0.5)
    remaining = [u for u in units if _service_active_state(u) not in ("inactive", "failed")]
    return False, f"timed out waiting for services to stop: {remaining}"


def _default_start_services(units: list[str]) -> tuple[bool, str]:
    if not units:
        return True, ""
    try:
        proc = _systemctl("start", *[f"{u}.service" for u in units], timeout=60)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, f"systemctl start error: {exc}"
    if proc.returncode != 0:
        return False, f"systemctl start failed: {proc.stderr.strip()[:300]}"
    return True, ""


def _default_restart_service(unit: str) -> tuple[bool, str]:
    try:
        proc = _systemctl("restart", f"{unit}.service", timeout=60)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, f"systemctl restart {unit} error: {exc}"
    if proc.returncode != 0:
        return False, f"systemctl restart {unit} failed: {proc.stderr.strip()[:300]}"
    return True, ""


def _terminate_process_group(proc: subprocess.Popen[str], *, grace_s: float = 5.0) -> None:
    """Terminate and reap an entire process group (parent + all descendants)."""
    try:
        pgid = os.getpgid(proc.pid)
    except ProcessLookupError:
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        return

    try:
        os.killpg(pgid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        pass

    deadline = time.monotonic() + max(0.1, grace_s)
    while time.monotonic() < deadline:
        proc.poll()
        try:
            os.killpg(pgid, 0)
        except (ProcessLookupError, PermissionError):
            break
        time.sleep(0.1)

    try:
        os.killpg(pgid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass

    kill_deadline = time.monotonic() + 5.0
    while time.monotonic() < kill_deadline:
        proc.poll()
        try:
            os.killpg(pgid, 0)
        except (ProcessLookupError, PermissionError):
            break
        time.sleep(0.1)

    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        pass


def _run_subprocess_in_pgroup(
    cmd: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    timeout_s: float,
    grace_s: float = 5.0,
) -> tuple[int, str, str, bool]:
    """Run ``cmd`` in its own session/process group; kill and reap all descendants on timeout."""
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout_s)
        return proc.returncode, stdout, stderr, False
    except subprocess.TimeoutExpired:
        _terminate_process_group(proc, grace_s=grace_s)
        try:
            stdout, stderr = proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            stdout, stderr = "", ""
        return -1, stdout, stderr, True


def _default_run_installer(cfg: DeployConfig, *, timeout_s: float = 900.0) -> tuple[bool, str]:
    installer = cfg.repo_dir / "ops" / "install_systemd.sh"
    if not installer.is_file():
        return False, f"missing installer script: {installer}"
    env = dict(os.environ)
    env["RADIANT_INSTALL_DIR"] = str(cfg.install_dir)
    env["RADIANT_ETC_DIR"] = str(cfg.etc_dir)
    try:
        rc, stdout, stderr, timed_out = _run_subprocess_in_pgroup(
            ["bash", str(installer)],
            cwd=cfg.repo_dir,
            env=env,
            timeout_s=timeout_s,
        )
    except OSError as exc:
        return False, f"install_systemd.sh error: {exc}"
    if timed_out:
        return False, f"install_systemd.sh timed out after {int(timeout_s)}s (process group terminated)"
    if rc != 0:
        tail = (stderr or stdout).strip()[-600:]
        return False, f"install_systemd.sh exited {rc}: {tail}"
    return True, ""


def _default_reload_caddy() -> tuple[bool, str]:
    try:
        val = subprocess.run(
            ["caddy", "validate", "--config", "/etc/caddy/Caddyfile"],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, f"caddy validate error: {exc}"
    if val.returncode != 0:
        return False, f"caddy validate failed: {(val.stderr or val.stdout).strip()[:300]}"
    try:
        rel = _systemctl("reload", "caddy.service", timeout=30)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, f"systemctl reload caddy error: {exc}"
    if rel.returncode != 0:
        return False, f"systemctl reload caddy failed: {rel.stderr.strip()[:300]}"
    return True, ""


def default_ops() -> SystemOps:
    return SystemOps(
        run_git=_run_git,
        read_git_migrations=read_git_migrations,
        probe_db=probe_db_state,
        service_active_state=_service_active_state,
        stop_services=_default_stop_services,
        start_services=_default_start_services,
        restart_service=_default_restart_service,
        run_installer=_default_run_installer,
        reload_caddy=_default_reload_caddy,
        check_api_health=_api_health_ok,
        send_alert=_send_webhook_alert,
    )


def _set_runtime_phase(
    cfg: DeployConfig,
    phase: str,
    *,
    target_commit: str = "",
    preserve_since_if_same: bool = False,
) -> dict[str, Any]:
    now = _now_iso()
    existing = read_json(cfg.runtime_state_path) or {}
    if (
        preserve_since_if_same
        and existing.get("phase") == phase
        and existing.get("target_commit") == target_commit
        and existing.get("phase_since")
    ):
        phase_since = str(existing["phase_since"])
    else:
        phase_since = now
    payload = {
        "schema_version": SCHEMA_VERSION,
        "phase": phase,
        "target_commit": target_commit,
        "phase_since": phase_since,
        "updated_at": now,
    }
    write_json_atomic(cfg.runtime_state_path, payload, mode=0o644)
    return payload


def _load_persistent(cfg: DeployConfig) -> dict[str, Any]:
    data = read_json(cfg.persistent_state_path)
    if data and data.get("schema_version") == SCHEMA_VERSION:
        data.setdefault("restore_services", [])
        data.setdefault("restore_caddy", False)
        data.setdefault("install_recovery_needed", False)
        data.setdefault("caddy_reload_needed", False)
        data.setdefault("api_restart_needed", False)
        data.setdefault("recovery_commit", "")
        return data
    return {
        "schema_version": SCHEMA_VERSION,
        "verified_commit": "",
        "failed_commit": "",
        "last_step": "init",
        "pending_migrations": [],
        "restore_services": [],
        "restore_caddy": False,
        "install_recovery_needed": False,
        "caddy_reload_needed": False,
        "api_restart_needed": False,
        "recovery_commit": "",
        "last_alert_key": "",
        "last_alert_at": "",
        "updated_at": _now_iso(),
    }


def _save_persistent(cfg: DeployConfig, state: dict[str, Any]) -> None:
    state["schema_version"] = SCHEMA_VERSION
    state["updated_at"] = _now_iso()
    write_json_atomic(cfg.persistent_state_path, state, mode=0o644)


def _maybe_alert(
    cfg: DeployConfig,
    ops: SystemOps,
    persistent: dict[str, Any],
    *,
    dedup_key: str,
    severity: str,
    title: str,
    detail: str,
    force: bool = False,
) -> None:
    now = _now_utc()
    if not force and persistent.get("last_alert_key") == dedup_key:
        prev_ts = _parse_iso(str(persistent.get("last_alert_at") or ""))
        if prev_ts is not None and (now - prev_ts).total_seconds() < ALERT_DEDUP_S:
            return
    ops.send_alert(cfg, severity=severity, title=title, detail=detail)
    persistent["last_alert_key"] = dedup_key
    persistent["last_alert_at"] = _now_iso()


def _verify_health(
    cfg: DeployConfig,
    ops: SystemOps,
    active_services: list[str],
) -> tuple[bool, str]:
    check_api = "radiant-api" in active_services
    deadline = time.monotonic() + cfg.health_timeout_s
    while True:
        unhealthy = [u for u in active_services if ops.service_active_state(u) != "active"]
        api_ok = (not check_api) or ops.check_api_health(cfg.api_health_url)
        if not unhealthy and api_ok:
            break
        if time.monotonic() >= deadline:
            reasons: list[str] = []
            if unhealthy:
                reasons.append(f"inactive services: {unhealthy}")
            if not api_ok:
                reasons.append(f"API health check failed at {cfg.api_health_url}")
            return False, "; ".join(reasons)
        ops.sleep(1.0)

    if cfg.soak_s > 0:
        ops.sleep(cfg.soak_s)
        unhealthy = [u for u in active_services if ops.service_active_state(u) != "active"]
        api_ok = (not check_api) or ops.check_api_health(cfg.api_health_url)
        if unhealthy or not api_ok:
            reasons = []
            if unhealthy:
                reasons.append(f"services crashed during soak: {unhealthy}")
            if not api_ok:
                reasons.append(f"API health degraded during soak at {cfg.api_health_url}")
            return False, "; ".join(reasons)
    return True, ""


def _apply_and_verify(
    cfg: DeployConfig,
    ops: SystemOps,
    persistent: dict[str, Any],
    *,
    active_services: list[str],
    caddy_active: bool,
    caddyfile_changed: bool,
) -> tuple[bool, str]:
    try:
        persistent["install_recovery_needed"] = True
        if "radiant-api" in active_services:
            persistent["api_restart_needed"] = True
        if caddyfile_changed and caddy_active:
            persistent["caddy_reload_needed"] = True
        _save_persistent(cfg, persistent)

        ok, err = ops.run_installer(cfg)
        if not ok:
            return False, err
        persistent["install_recovery_needed"] = False
        _save_persistent(cfg, persistent)

        if persistent.get("caddy_reload_needed"):
            ok, err = ops.reload_caddy()
            if not ok:
                return False, err
            persistent["caddy_reload_needed"] = False
            _save_persistent(cfg, persistent)

        if "radiant-api" in active_services:
            ok, err = ops.restart_service("radiant-api")
            if not ok:
                return False, err
            persistent["api_restart_needed"] = False
            _save_persistent(cfg, persistent)

        other_active = [u for u in active_services if u != "radiant-api"]
        if other_active:
            ok, err = ops.start_services(other_active)
            if not ok:
                return False, err

        return _verify_health(cfg, ops, active_services)
    except Exception as exc:
        return False, f"{exc.__class__.__name__}: {exc}"


def _has_pending_recovery(persistent: dict[str, Any]) -> bool:
    return bool(
        persistent.get("recovery_commit")
        or persistent.get("install_recovery_needed")
        or persistent.get("caddy_reload_needed")
        or persistent.get("api_restart_needed")
        or persistent.get("restore_services")
    )


def _complete_pending_recovery(
    cfg: DeployConfig,
    ops: SystemOps,
    persistent: dict[str, Any],
    *,
    target_commit: str,
    already_holds_activity_lock: bool = False,
) -> tuple[bool, bool, str]:
    """Complete any pending checkout, install, Caddy reload, API restart, and service restoration.

    Returns ``(ok, deferred, detail)``:
      - ``(True, False, "")``: no recovery needed, or all pending recovery succeeded and markers cleared.
      - ``(False, True, reason)``: deferred cleanly (active work / busy lock / DB probe failure);
        runtime phase is left at ``draining`` so stale-round maintenance can run.
      - ``(False, False, reason)``: recovery step failed; markers stay intact for later retry.
    """
    if not _has_pending_recovery(persistent):
        return True, False, ""

    pending = [u for u in (persistent.get("restore_services") or []) if u in MANAGED_SERVICES]
    expected_commit = str(persistent.get("recovery_commit") or "")
    needs_checkout = False
    if expected_commit:
        hp = ops.run_git(cfg, "rev-parse", "HEAD")
        if hp.returncode != 0:
            return False, False, f"checkout recovery rev-parse failed: {hp.stderr.strip()[:200]}"
        needs_checkout = hp.stdout.strip() != expected_commit
    needs_install = bool(persistent.get("install_recovery_needed")) or needs_checkout
    needs_caddy = bool(persistent.get("caddy_reload_needed"))
    effective_commit = expected_commit or target_commit
    rec_lock: _FileLock | None = None

    try:
        def _exclude_incompatible_workers(
            probe_result: DbProbeResult | None = None,
        ) -> tuple[bool, bool, str] | None:
            nonlocal pending
            if (
                "radiant-round-worker" not in pending and "radiant-worker" not in pending
            ) or not effective_commit:
                return None
            rec_probe = probe_result if probe_result is not None else ops.probe_db(cfg)
            if not rec_probe.ok:
                # Fail closed: never treat a failed recovery DB probe as
                # compatibility approval for worker services. Defer cleanly
                # and preserve recovery markers until a successful probe runs.
                return (
                    False,
                    True,
                    f"DB probe failed before restoring worker services ({rec_probe.error})",
                )
            bad_rec_rules = _incompatible_open_scoring_rules(
                cfg, ops, effective_commit, rec_probe.open_scoring_rules, rec_probe.open_scoring_features
            )
            if bad_rec_rules:
                blocked_workers = set(_workers_blocked_by_rules(bad_rec_rules))
                to_defer = [u for u in pending if u in blocked_workers]
                if to_defer:
                    pending = [u for u in pending if u not in blocked_workers]
                    persistent["restore_services"] = [
                        u for u in (persistent.get("restore_services") or [])
                        if u not in blocked_workers
                    ]
                    deferred = [
                        u for u in (persistent.get("deferred_services") or [])
                        if u in MANAGED_SERVICES
                    ]
                    for u in to_defer:
                        if u not in deferred:
                            deferred.append(u)
                    persistent["deferred_services"] = deferred
                    _save_persistent(cfg, persistent)
                    print(
                        f"radiant-deploy: leaving {to_defer} stopped during recovery to "
                        f"{effective_commit[:12]} (unsupported open scoring/harness feature(s): {bad_rec_rules})",
                        file=sys.stderr,
                    )
            return None

        if needs_checkout or needs_install:
            pre_install_probe: DbProbeResult | None = None
            if not already_holds_activity_lock:
                _set_runtime_phase(cfg, "draining", target_commit=effective_commit, preserve_since_if_same=True)
                busy_oneshots = [
                    u for u in ONESHOT_GUARD_SERVICES if ops.service_active_state(u) in ("active", "activating")
                ]
                if busy_oneshots:
                    return False, True, f"oneshot service(s) active during recovery: {busy_oneshots}"
                rec_lock = _FileLock.try_acquire(cfg.activity_lock_path, mode=0o644)
                if rec_lock is None:
                    return False, True, "activity lock busy while attempting installation recovery"
                pre_install_probe = ops.probe_db(cfg)
                if not pre_install_probe.ok:
                    return False, True, f"DB probe failed before installation recovery: {pre_install_probe.error}"
                if pre_install_probe.running_rounds or pre_install_probe.gating_submissions:
                    return (
                        False,
                        True,
                        "active DB work present before installation recovery: "
                        f"running_rounds={[r['id'] for r in pre_install_probe.running_rounds]}, "
                        f"gating_submissions={[s['id'] for s in pre_install_probe.gating_submissions]}",
                    )

            _set_runtime_phase(cfg, "applying", target_commit=effective_commit)
            # Stop every saved PRE_APPLY_STOP_SERVICES unit regardless of active/activating state
            # so a service in RestartSec cannot auto-start mid-install.
            stop_list = [u for u in PRE_APPLY_STOP_SERVICES if u in pending]
            if stop_list:
                ok, err = ops.stop_services(stop_list, cfg.stop_timeout_s)
                if not ok:
                    return False, False, f"install recovery stop failed: {err}"

            if needs_checkout:
                reset_proc = ops.run_git(cfg, "reset", "--hard", expected_commit)
                if reset_proc.returncode != 0:
                    return False, False, f"git reset --hard {expected_commit[:12]} failed: {reset_proc.stderr.strip()[:300]}"
                persistent["install_recovery_needed"] = True
                if "radiant-api" in pending:
                    persistent["api_restart_needed"] = True
                _save_persistent(cfg, persistent)

            # Persist any incompatible worker exclusion BEFORE run_installer can
            # downgrade the installed coordinator on disk.
            blocked = _exclude_incompatible_workers(pre_install_probe)
            if blocked is not None:
                return blocked

            ok, err = ops.run_installer(cfg)
            if not ok:
                return False, False, f"install recovery failed: {err}"
            persistent["install_recovery_needed"] = False
            _save_persistent(cfg, persistent)

        if needs_caddy:
            ok, err = ops.reload_caddy()
            if not ok:
                return False, False, f"caddy reload recovery failed: {err}"
            persistent["caddy_reload_needed"] = False
            _save_persistent(cfg, persistent)

        if persistent.get("api_restart_needed") and "radiant-api" in pending:
            ok, err = ops.restart_service("radiant-api")
            if not ok:
                return False, False, f"API restart recovery failed: {err}"
            persistent["api_restart_needed"] = False
            _save_persistent(cfg, persistent)

        if pending:
            blocked = _exclude_incompatible_workers()
            if blocked is not None:
                return blocked
            missing = [u for u in pending if ops.service_active_state(u) != "active"]
            if missing:
                ok, err = ops.start_services(missing)
                if not ok:
                    return False, False, f"service recovery failed: {err}"
            if pending:
                healthy, err = _verify_health(cfg, ops, pending)
                if not healthy:
                    return False, False, f"service recovery health check failed: {err}"

        persistent["restore_services"] = []
        persistent["restore_caddy"] = False
        persistent["install_recovery_needed"] = False
        persistent["caddy_reload_needed"] = False
        persistent["api_restart_needed"] = False
        persistent["recovery_commit"] = ""
        if expected_commit:
            persistent["verified_commit"] = expected_commit
        _save_persistent(cfg, persistent)
        return True, False, ""
    except Exception as exc:
        return False, False, f"recovery error: {exc.__class__.__name__}: {exc}"
    finally:
        if rec_lock is not None:
            rec_lock.release()


def tick(cfg: DeployConfig, *, ops: SystemOps | None = None) -> int:
    """Execute one idempotent deploy coordinator tick.

    Returns:
      0 — no-op, cleanly deferred (busy round / pending manual migration / held), or deployed successfully
      1 — hard error (non-FF history, git failure, failed deploy rolled back)
    """
    ops = ops or default_ops()
    cfg.runtime_dir.mkdir(parents=True, exist_ok=True)
    cfg.state_dir.mkdir(parents=True, exist_ok=True)
    _ensure_activity_lock_file(cfg.activity_lock_path)

    deploy_lock = _FileLock.try_acquire(cfg.deploy_lock_path)
    if deploy_lock is None:
        print("radiant-deploy: another deploy tick is already running; skipping")
        return 0

    activity_lock: _FileLock | None = None
    try:
        persistent = _load_persistent(cfg)

        # Atomically claim any queued retry marker before clearing failed_commit so a newer
        # `radiant-deploy retry` published during this tick is never unlinked.
        claimed_retry: Path | None = cfg.state_dir / f".retry.claimed.{os.getpid()}"
        try:
            os.replace(cfg.retry_path, claimed_retry)
        except FileNotFoundError:
            claimed_retry = None
        if claimed_retry is not None:
            try:
                persistent["failed_commit"] = ""
                persistent["last_alert_key"] = ""
                persistent["last_alert_at"] = ""
                _save_persistent(cfg, persistent)
            finally:
                try:
                    claimed_retry.unlink()
                except FileNotFoundError:
                    pass

        if cfg.hold_path.exists():
            _set_runtime_phase(cfg, "idle")
            persistent["last_step"] = "held"
            _save_persistent(cfg, persistent)
            print(f"radiant-deploy: held ({cfg.hold_path})")
            return 0

        if not (cfg.repo_dir / ".git").exists():
            _set_runtime_phase(cfg, "idle")
            msg = f"RADIANT_DEPLOY_REPO is not a git repository: {cfg.repo_dir}"
            print(f"radiant-deploy: {msg}", file=sys.stderr)
            _maybe_alert(cfg, ops, persistent, dedup_key="repo-missing", severity="critical", title="Invalid deploy repo", detail=msg)
            persistent["last_step"] = "repo-missing"
            _save_persistent(cfg, persistent)
            return 1

        branch_proc = ops.run_git(cfg, "rev-parse", "--abbrev-ref", "HEAD")
        if branch_proc.returncode != 0:
            _set_runtime_phase(cfg, "idle")
            err = branch_proc.stderr.strip()
            print(f"radiant-deploy: git rev-parse branch failed: {err}", file=sys.stderr)
            persistent["last_step"] = "git-error"
            _save_persistent(cfg, persistent)
            return 1
        current_branch = branch_proc.stdout.strip()
        if current_branch != cfg.branch:
            _set_runtime_phase(cfg, "idle")
            msg = f"repo {cfg.repo_dir} is on branch {current_branch!r} (expected {cfg.branch!r}); skipping auto-deploy"
            print(f"radiant-deploy: {msg}", file=sys.stderr)
            _maybe_alert(cfg, ops, persistent, dedup_key=f"wrong-branch:{current_branch}", severity="warning", title="Auto-deploy paused (wrong branch)", detail=msg)
            persistent["last_step"] = f"wrong-branch:{current_branch}"
            _save_persistent(cfg, persistent)
            return 0

        status_proc = ops.run_git(cfg, "status", "--porcelain", "--untracked-files=no")
        if status_proc.returncode != 0:
            _set_runtime_phase(cfg, "idle")
            print(f"radiant-deploy: git status failed: {status_proc.stderr.strip()}", file=sys.stderr)
            persistent["last_step"] = "git-error"
            _save_persistent(cfg, persistent)
            return 1
        if status_proc.stdout.strip():
            _set_runtime_phase(cfg, "idle")
            msg = f"repo {cfg.repo_dir} has uncommitted tracked changes; refusing to auto-deploy"
            print(f"radiant-deploy: {msg}", file=sys.stderr)
            _maybe_alert(cfg, ops, persistent, dedup_key="worktree-dirty", severity="warning", title="Auto-deploy paused (dirty worktree)", detail=msg)
            persistent["last_step"] = "worktree-dirty"
            _save_persistent(cfg, persistent)
            return 0

        fetch_proc = ops.run_git(cfg, "fetch", "--quiet", cfg.remote, cfg.branch)
        if fetch_proc.returncode != 0:
            _set_runtime_phase(cfg, "idle")
            err = fetch_proc.stderr.strip()
            print(f"radiant-deploy: git fetch {cfg.remote} {cfg.branch} failed: {err}", file=sys.stderr)
            _maybe_alert(cfg, ops, persistent, dedup_key="git-fetch-failed", severity="warning", title="Auto-deploy git fetch failed", detail=err[:400])
            persistent["last_step"] = "git-fetch-failed"
            _save_persistent(cfg, persistent)
            return 1

        head_proc = ops.run_git(cfg, "rev-parse", "HEAD")
        target_proc = ops.run_git(cfg, "rev-parse", f"{cfg.remote}/{cfg.branch}")
        if head_proc.returncode != 0 or target_proc.returncode != 0:
            _set_runtime_phase(cfg, "idle")
            print("radiant-deploy: failed to resolve HEAD or target ref", file=sys.stderr)
            return 1
        head = head_proc.stdout.strip()
        target = target_proc.stdout.strip()

        if not persistent.get("verified_commit"):
            persistent["verified_commit"] = head

        # Complete any pending rollback/install/Caddy/service recovery BEFORE evaluating
        # new targets or running the forward migration gate, so stopped workers are always
        # restored to the verified baseline even if origin/main advances to a commit with
        # unapplied migrations.
        if _has_pending_recovery(persistent):
            rec_commit = str(persistent.get("recovery_commit") or head)
            rec_ok, rec_deferred, rec_err = _complete_pending_recovery(
                cfg,
                ops,
                persistent,
                target_commit=rec_commit,
            )
            if rec_deferred:
                persistent["last_step"] = "recovery-draining"
                _maybe_alert(
                    cfg,
                    ops,
                    persistent,
                    dedup_key=f"recovery-deferred:{rec_commit}",
                    severity="warning",
                    title=f"Pending deploy recovery deferred on {rec_commit[:12]}",
                    detail=rec_err,
                )
                _save_persistent(cfg, persistent)
                print(f"radiant-deploy: recovery deferred ({rec_err})")
                return 0
            _set_runtime_phase(cfg, "idle", target_commit=rec_commit)
            if not rec_ok:
                persistent["last_step"] = "recovery-failed"
                _maybe_alert(
                    cfg,
                    ops,
                    persistent,
                    dedup_key=f"recovery-failed:{rec_commit}",
                    severity="critical",
                    title=f"Pending deploy recovery failed on {rec_commit[:12]}",
                    detail=rec_err,
                )
                _save_persistent(cfg, persistent)
                print(f"radiant-deploy: recovery failed ({rec_err})", file=sys.stderr)
                return 1
            hp_after = ops.run_git(cfg, "rev-parse", "HEAD")
            if hp_after.returncode == 0:
                head = hp_after.stdout.strip()

        if head == target and persistent.get("verified_commit") == target:
            _set_runtime_phase(cfg, "idle", target_commit=target)
            persistent["last_step"] = "up-to-date"
            persistent["pending_migrations"] = []
            _save_persistent(cfg, persistent)
            return 0

        if persistent.get("failed_commit") == target:
            _set_runtime_phase(cfg, "idle", target_commit=head)
            persistent["last_step"] = "skipped-failed-commit"
            _save_persistent(cfg, persistent)
            print(
                f"radiant-deploy: skipping previously failed commit {target[:12]} "
                "(push a newer commit or run 'sudo radiant-deploy retry')"
            )
            return 0

        if head != target:
            anc = ops.run_git(cfg, "merge-base", "--is-ancestor", head, target)
            if anc.returncode != 0:
                _set_runtime_phase(cfg, "idle", target_commit=head)
                msg = (
                    f"HEAD ({head[:12]}) is not an ancestor of {cfg.remote}/{cfg.branch} ({target[:12]}); "
                    "refusing non-fast-forward auto-deploy"
                )
                print(f"radiant-deploy: {msg}", file=sys.stderr)
                _maybe_alert(cfg, ops, persistent, dedup_key=f"non-ff:{head}:{target}", severity="critical", title="Auto-deploy blocked (non-fast-forward)", detail=msg)
                persistent["last_step"] = "non-fast-forward"
                _save_persistent(cfg, persistent)
                return 1

        # ── Manual DB migration gate (BEFORE draining workers) ───────────────
        try:
            target_migrations = ops.read_git_migrations(cfg, target)
        except Exception as exc:
            _set_runtime_phase(cfg, "idle", target_commit=head)
            msg = f"failed reading db/migrations from {target[:12]}: {exc}"
            print(f"radiant-deploy: {msg}", file=sys.stderr)
            _maybe_alert(cfg, ops, persistent, dedup_key=f"mig-read-err:{target}", severity="warning", title="Auto-deploy migration inspect failed", detail=msg)
            persistent["last_step"] = "migration-inspect-error"
            _save_persistent(cfg, persistent)
            return 1

        probe = ops.probe_db(cfg)
        if not probe.ok:
            _set_runtime_phase(cfg, "idle", target_commit=head)
            msg = f"DB probe failed before drain ({probe.error}); deferring deploy of {target[:12]}"
            print(f"radiant-deploy: {msg}", file=sys.stderr)
            _maybe_alert(cfg, ops, persistent, dedup_key=f"db-probe-err:{target}", severity="warning", title="Auto-deploy deferred (DB probe failed)", detail=msg)
            persistent["last_step"] = "db-probe-error"
            _save_persistent(cfg, persistent)
            return 0

        mig_diff = compare_migrations(target_migrations, probe.applied_migrations)
        if mig_diff.has_issues:
            # Keep workers running in `idle` while waiting for manual `db.migrate`.
            _set_runtime_phase(cfg, "idle", target_commit=head)
            parts: list[str] = []
            if mig_diff.pending:
                parts.append(f"unapplied migrations in {target[:12]}: {list(mig_diff.pending)}")
            if mig_diff.mismatched:
                parts.append(f"migration checksum mismatch: {list(mig_diff.mismatched)}")
            if mig_diff.unknown_in_db:
                parts.append(f"DB has migrations missing from {target[:12]}: {list(mig_diff.unknown_in_db)}")
            detail = (
                "; ".join(parts)
                + ". DB migrations are manual by policy: pull & run "
                "`sudo bash -c 'set -a; source /etc/radiant/admin.env; set +a; cd /opt/radiant && .venv/bin/python -m db.migrate'` "
                "(or migrate from the repo checkout) so auto-deploy can proceed."
            )
            print(f"radiant-deploy: manual DB migration required; {detail}")
            _maybe_alert(
                cfg,
                ops,
                persistent,
                dedup_key=f"pending-migrations:{target}:{mig_diff.pending}:{mig_diff.mismatched}:{mig_diff.unknown_in_db}",
                severity="warning",
                title=f"Deploy {target[:12]} waiting on manual DB migration",
                detail=detail,
            )
            persistent["last_step"] = "pending-migrations"
            persistent["pending_migrations"] = list(mig_diff.pending)
            _save_persistent(cfg, persistent)
            return 0

        unsupported_target_rules = _incompatible_open_scoring_rules(
            cfg, ops, target, probe.open_scoring_rules, probe.open_scoring_features
        )
        if unsupported_target_rules:
            _set_runtime_phase(cfg, "idle", target_commit=head)
            detail = (
                f"target commit {target[:12]} does not support open campaign scoring rule(s) "
                f"{unsupported_target_rules}; deferring deploy to keep radiant-round-worker compatible"
            )
            print(f"radiant-deploy: {detail}", file=sys.stderr)
            _maybe_alert(
                cfg,
                ops,
                persistent,
                dedup_key=f"unsupported-scoring-rules:{target}:{unsupported_target_rules}",
                severity="critical",
                title=f"Deploy {target[:12]} blocked (unsupported scoring rule)",
                detail=detail,
            )
            persistent["last_step"] = "unsupported-scoring-rules"
            _save_persistent(cfg, persistent)
            return 0

        # ── Drain phase: close worker claim gate and wait for active work ────
        rt_state = _set_runtime_phase(cfg, "draining", target_commit=target, preserve_since_if_same=True)

        busy_oneshots = [u for u in ONESHOT_GUARD_SERVICES if ops.service_active_state(u) in ("active", "activating")]
        if busy_oneshots:
            persistent["last_step"] = f"draining-oneshot:{','.join(busy_oneshots)}"
            _save_persistent(cfg, persistent)
            print(f"radiant-deploy: deferring {target[:12]}; oneshot service(s) active: {busy_oneshots}")
            return 0

        activity_lock = _FileLock.try_acquire(cfg.activity_lock_path, mode=0o644)
        if activity_lock is None:
            since = _parse_iso(str(rt_state.get("phase_since") or ""))
            waited_s = int((_now_utc() - since).total_seconds()) if since else 0
            detail = (
                f"target={target[:12]} waited={waited_s}s "
                f"running_rounds={[r['id'] for r in probe.running_rounds]} "
                f"gating_submissions={[s['id'] for s in probe.gating_submissions]}"
            )
            print(f"radiant-deploy: draining active worker ({detail}); will retry next tick")
            if waited_s >= cfg.drain_warn_s:
                _maybe_alert(
                    cfg,
                    ops,
                    persistent,
                    dedup_key=f"drain-wait:{target}",
                    severity="warning",
                    title=f"Deploy {target[:12]} still waiting on active round/worker",
                    detail=detail,
                )
            persistent["last_step"] = "draining-active-work"
            _save_persistent(cfg, persistent)
            return 0

        # Holding exclusive activity_lock: re-probe DB & oneshots as defense in depth.
        busy_oneshots = [u for u in ONESHOT_GUARD_SERVICES if ops.service_active_state(u) in ("active", "activating")]
        if busy_oneshots:
            persistent["last_step"] = f"draining-oneshot:{','.join(busy_oneshots)}"
            _save_persistent(cfg, persistent)
            print(f"radiant-deploy: deferring {target[:12]}; oneshot service(s) became active: {busy_oneshots}")
            return 0

        probe_after = ops.probe_db(cfg)
        if not probe_after.ok:
            msg = f"DB probe failed under activity lock ({probe_after.error}); deferring {target[:12]}"
            print(f"radiant-deploy: {msg}", file=sys.stderr)
            _maybe_alert(cfg, ops, persistent, dedup_key=f"db-probe-locked-err:{target}", severity="warning", title="Auto-deploy deferred (DB probe failed)", detail=msg)
            persistent["last_step"] = "db-probe-error"
            _save_persistent(cfg, persistent)
            return 0

        if probe_after.running_rounds or probe_after.gating_submissions:
            # A round or active gating lease is still in DB even though activity_lock is free
            # (e.g., an uncoordinated worker or an unreaped stale round). Never deploy over it.
            detail = (
                f"active DB work present while activity lock is free: "
                f"running_rounds={[r['id'] for r in probe_after.running_rounds]}, "
                f"gating_submissions={[s['id'] for s in probe_after.gating_submissions]}"
            )
            print(f"radiant-deploy: deferring {target[:12]}; {detail}", file=sys.stderr)
            _maybe_alert(
                cfg,
                ops,
                persistent,
                dedup_key=f"active-db-work:{target}",
                severity="warning",
                title=f"Deploy {target[:12]} deferred (running round/submission in DB)",
                detail=detail,
            )
            persistent["last_step"] = "draining-db-active-work"
            _save_persistent(cfg, persistent)
            return 0

        unsupported_after_drain = _incompatible_open_scoring_rules(
            cfg, ops, target, probe_after.open_scoring_rules, probe_after.open_scoring_features
        )
        if unsupported_after_drain:
            _set_runtime_phase(cfg, "idle", target_commit=head)
            detail = (
                f"target commit {target[:12]} does not support open campaign scoring rule(s) "
                f"{unsupported_after_drain} (opened during drain); deferring deploy to keep "
                "radiant-round-worker compatible"
            )
            print(f"radiant-deploy: {detail}", file=sys.stderr)
            _maybe_alert(
                cfg,
                ops,
                persistent,
                dedup_key=f"unsupported-scoring-rules:{target}:{unsupported_after_drain}",
                severity="critical",
                title=f"Deploy {target[:12]} blocked (unsupported scoring rule)",
                detail=detail,
            )
            persistent["last_step"] = "unsupported-scoring-rules"
            _save_persistent(cfg, persistent)
            return 0

        # ── Apply phase (exclusive deploy_lock + exclusive activity_lock) ────
        rollback_commit = str(persistent.get("verified_commit") or head)
        currently_active = [u for u in MANAGED_SERVICES if ops.service_active_state(u) == "active"]
        saved_restore = [u for u in (persistent.get("restore_services") or []) if u in MANAGED_SERVICES]
        deferred_restore = [u for u in (persistent.get("deferred_services") or []) if u in MANAGED_SERVICES]
        active_services = [
            u for u in MANAGED_SERVICES
            if u in saved_restore or u in deferred_restore or u in currently_active
        ]
        caddy_active = bool(persistent.get("restore_caddy")) or (ops.service_active_state("caddy") == "active")

        # Persist the restoration set BEFORE stopping any service so a failed rollback,
        # retry, or timeout kill never loses track of previously active workers.
        persistent["restore_services"] = list(active_services)
        persistent["restore_caddy"] = caddy_active
        _save_persistent(cfg, persistent)

        diff_proc = ops.run_git(cfg, "diff", "--name-only", rollback_commit, target)
        changed_files = [ln.strip() for ln in diff_proc.stdout.splitlines() if ln.strip()] if diff_proc.returncode == 0 else []
        caddyfile_changed = "Caddyfile" in changed_files

        _set_runtime_phase(cfg, "applying", target_commit=target)
        print(f"radiant-deploy: applying {rollback_commit[:12]} -> {target[:12]} (active services: {active_services})")

        stop_list = [u for u in PRE_APPLY_STOP_SERVICES if u in active_services]
        try:
            stop_ok, stop_err = ops.stop_services(stop_list, cfg.stop_timeout_s)
        except Exception as exc:
            stop_ok, stop_err = False, f"{exc.__class__.__name__}: {exc}"
        if not stop_ok:
            # Restart any already-stopped services and defer cleanly.
            _complete_pending_recovery(
                cfg,
                ops,
                persistent,
                target_commit=head,
                already_holds_activity_lock=True,
            )
            _set_runtime_phase(cfg, "idle", target_commit=head)
            _maybe_alert(cfg, ops, persistent, dedup_key=f"stop-failed:{target}", severity="critical", title=f"Deploy {target[:12]} failed to stop workers", detail=stop_err)
            persistent["last_step"] = "stop-failed"
            _save_persistent(cfg, persistent)
            print(f"radiant-deploy: {stop_err}", file=sys.stderr)
            return 1

        if head != target:
            merge_proc = ops.run_git(cfg, "merge", "--ff-only", target)
            if merge_proc.returncode != 0:
                _complete_pending_recovery(
                    cfg,
                    ops,
                    persistent,
                    target_commit=head,
                    already_holds_activity_lock=True,
                )
                _set_runtime_phase(cfg, "idle", target_commit=head)
                err = merge_proc.stderr.strip()[:400]
                _maybe_alert(cfg, ops, persistent, dedup_key=f"merge-failed:{target}", severity="critical", title=f"Deploy {target[:12]} git merge failed", detail=err)
                persistent["last_step"] = "merge-failed"
                _save_persistent(cfg, persistent)
                print(f"radiant-deploy: git merge --ff-only failed: {err}", file=sys.stderr)
                return 1

        ok, apply_err = _apply_and_verify(
            cfg,
            ops,
            persistent,
            active_services=active_services,
            caddy_active=caddy_active,
            caddyfile_changed=caddyfile_changed,
        )
        if ok:
            _set_runtime_phase(cfg, "idle", target_commit=target)
            persistent["verified_commit"] = target
            persistent["failed_commit"] = ""
            persistent["pending_migrations"] = []
            persistent["restore_services"] = []
            persistent["deferred_services"] = []
            persistent["restore_caddy"] = False
            persistent["install_recovery_needed"] = False
            persistent["caddy_reload_needed"] = False
            persistent["api_restart_needed"] = False
            persistent["recovery_commit"] = ""
            persistent["last_step"] = "deployed"
            persistent["last_alert_key"] = ""
            persistent["last_alert_at"] = ""
            _save_persistent(cfg, persistent)
            msg = f"deployed {rollback_commit[:12]} -> {target[:12]} ({len(active_services)} active service(s) verified healthy)"
            print(f"radiant-deploy: {msg}")
            if cfg.notify_on_success:
                ops.send_alert(cfg, severity="info", title=f"Deployed {target[:12]}", detail=msg)
            return 0

        # ── Rollback on install or health-check failure ──────────────────────
        print(f"radiant-deploy: deploy {target[:12]} failed ({apply_err}); rolling back to {rollback_commit[:12]}", file=sys.stderr)
        # Persist failed_commit alongside recovery_commit BEFORE stopping/resetting so
        # even an abrupt kill mid-rollback cannot cause the next tick to retry `target`.
        persistent["failed_commit"] = target
        persistent["recovery_commit"] = rollback_commit
        persistent["install_recovery_needed"] = True
        if "radiant-api" in active_services:
            persistent["api_restart_needed"] = True
        if caddyfile_changed and caddy_active:
            persistent["caddy_reload_needed"] = True
        _save_persistent(cfg, persistent)

        try:
            rb_stop_ok, rb_stop_err = ops.stop_services(stop_list, cfg.stop_timeout_s)
        except Exception as exc:
            rb_stop_ok, rb_stop_err = False, f"{exc.__class__.__name__}: {exc}"

        rb_blocked_reason = ""
        if not rb_stop_ok:
            rb_ok, rb_err = False, f"rollback stop failed: {rb_stop_err}"
        else:
            reset_proc = ops.run_git(cfg, "reset", "--hard", rollback_commit)
            if reset_proc.returncode != 0:
                rb_ok, rb_err = False, f"git reset --hard {rollback_commit[:12]} failed: {reset_proc.stderr.strip()[:300]}"
            else:
                # Never restart incompatible worker services when open campaigns use newer scoring
                # rules or batch-free manifests, or when a fresh DB probe cannot verify compatibility.
                rb_services = list(active_services)
                if "radiant-round-worker" in rb_services or "radiant-worker" in rb_services:
                    rb_probe = ops.probe_db(cfg)
                    rb_blocked_workers: tuple[str, ...] = ()
                    if not rb_probe.ok:
                        rb_blocked_reason = f"fresh DB probe failed before rollback restore ({rb_probe.error})"
                        rb_blocked_workers = ("radiant-round-worker", "radiant-worker")
                    else:
                        rb_blocked_rules = _incompatible_open_scoring_rules(
                            cfg, ops, rollback_commit, rb_probe.open_scoring_rules, rb_probe.open_scoring_features
                        )
                        if rb_blocked_rules:
                            rb_blocked_reason = f"unsupported open scoring/harness feature(s) {rb_blocked_rules}"
                            rb_blocked_workers = _workers_blocked_by_rules(rb_blocked_rules)
                    if rb_blocked_reason:
                        to_defer = [u for u in rb_services if u in rb_blocked_workers]
                        rb_services = [u for u in rb_services if u not in rb_blocked_workers]
                        persistent["restore_services"] = [
                            u for u in (persistent.get("restore_services") or [])
                            if u not in rb_blocked_workers
                        ]
                        if to_defer:
                            deferred = [
                                u for u in (persistent.get("deferred_services") or [])
                                if u in MANAGED_SERVICES
                            ]
                            for u in to_defer:
                                if u not in deferred:
                                    deferred.append(u)
                            persistent["deferred_services"] = deferred
                        _save_persistent(cfg, persistent)
                rb_ok, rb_err = _apply_and_verify(
                    cfg,
                    ops,
                    persistent,
                    active_services=rb_services,
                    caddy_active=caddy_active,
                    caddyfile_changed=caddyfile_changed,
                )

        _set_runtime_phase(cfg, "idle", target_commit=rollback_commit)
        persistent["failed_commit"] = target
        persistent["last_step"] = "rolled-back" if rb_ok else "rollback-failed"
        if rb_ok:
            persistent["verified_commit"] = rollback_commit
            persistent["restore_services"] = []
            persistent["restore_caddy"] = False
            persistent["install_recovery_needed"] = False
            persistent["caddy_reload_needed"] = False
            persistent["api_restart_needed"] = False
            persistent["recovery_commit"] = ""
        _save_persistent(cfg, persistent)

        rb_summary = f"rolled back cleanly to {rollback_commit[:12]}" if rb_ok else f"ROLLBACK FAILED: {rb_err}"
        if rb_blocked_reason:
            rb_summary += (
                f" (radiant-round-worker LEFT STOPPED on {rollback_commit[:12]}: {rb_blocked_reason}; "
                "deferred for automatic restoration on the next compatible deploy)"
            )
        detail = f"Deploy of {target[:12]} failed ({apply_err}). {rb_summary}. Auto-deploy will skip {target[:12]} until a newer commit lands or 'sudo radiant-deploy retry' is run."
        _maybe_alert(
            cfg,
            ops,
            persistent,
            dedup_key=f"deploy-failed:{target}",
            severity="critical",
            title=f"Deploy {target[:12]} failed ({'rolled back' if rb_ok else 'rollback failed'})",
            detail=detail,
            force=True,
        )
        _save_persistent(cfg, persistent)
        print(f"radiant-deploy: {detail}", file=sys.stderr)
        return 1
    finally:
        if activity_lock is not None:
            activity_lock.release()
        deploy_lock.release()


def cmd_status(cfg: DeployConfig, *, as_json: bool = False) -> int:
    rt = read_json(cfg.runtime_state_path)
    pers = _load_persistent(cfg)
    held = cfg.hold_path.exists()
    hold_reason = cfg.hold_path.read_text(encoding="utf-8").strip() if held else ""
    head = ""
    branch = ""
    if (cfg.repo_dir / ".git").exists():
        hp = _run_git(cfg, "rev-parse", "HEAD")
        bp = _run_git(cfg, "rev-parse", "--abbrev-ref", "HEAD")
        head = hp.stdout.strip() if hp.returncode == 0 else ""
        branch = bp.stdout.strip() if bp.returncode == 0 else ""
    payload = {
        "repo_dir": str(cfg.repo_dir),
        "branch": branch,
        "expected_branch": cfg.branch,
        "head": head,
        "held": held,
        "hold_reason": hold_reason,
        "runtime": rt,
        "persistent": pers,
    }
    if as_json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(f"repo:            {cfg.repo_dir} (branch={branch or '?'}, head={head[:12] or '?'})")
        print(f"held:            {held}" + (f" ({hold_reason})" if hold_reason else ""))
        print(f"runtime phase:   {(rt or {}).get('phase', 'no-state')}")
        print(f"verified commit: {(pers.get('verified_commit') or '-')[:12]}")
        print(f"failed commit:   {(pers.get('failed_commit') or '-')[:12]}")
        print(f"last step:       {pers.get('last_step', '-')}")
        if pers.get("pending_migrations"):
            print(f"pending migs:    {pers['pending_migrations']}")
    return 0


def cmd_hold(cfg: DeployConfig, reason: str) -> int:
    cfg.state_dir.mkdir(parents=True, exist_ok=True)
    text = f"{_now_iso()} {reason.strip()}".strip() + "\n"
    cfg.hold_path.write_text(text, encoding="utf-8")
    os.chmod(cfg.hold_path, 0o644)
    print(f"radiant-deploy: held ({cfg.hold_path})")
    return 0


def cmd_unhold(cfg: DeployConfig) -> int:
    try:
        cfg.hold_path.unlink()
        print("radiant-deploy: hold removed")
    except FileNotFoundError:
        print("radiant-deploy: not held")
    return 0


def _publish_marker_atomic(path: Path, text: str, *, mode: int = 0o644) -> None:
    """Write a marker file via temp file + chmod + atomic replace (no post-publish chmod)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp_name, mode)
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def cmd_retry(cfg: DeployConfig) -> int:
    cfg.state_dir.mkdir(parents=True, exist_ok=True)
    cfg.runtime_dir.mkdir(parents=True, exist_ok=True)
    # Publish a lock-free retry marker atomically (mode set before replace) so a
    # concurrent tick consuming the marker can never trigger FileNotFoundError.
    _publish_marker_atomic(cfg.retry_path, f"{_now_iso()}\n", mode=0o644)

    lock = _FileLock.try_acquire(cfg.deploy_lock_path)
    if lock is not None:
        try:
            claimed = cfg.state_dir / f".retry.claimed.{os.getpid()}"
            try:
                os.replace(cfg.retry_path, claimed)
            except FileNotFoundError:
                claimed = None
            pers = _load_persistent(cfg)
            prev = pers.get("failed_commit") or ""
            pers["failed_commit"] = ""
            pers["last_alert_key"] = ""
            pers["last_alert_at"] = ""
            _save_persistent(cfg, pers)
            if claimed is not None:
                try:
                    claimed.unlink()
                except FileNotFoundError:
                    pass
            print(f"radiant-deploy: cleared failed_commit ({prev[:12] or 'none'}); next tick will retry")
            return 0
        finally:
            lock.release()
    print("radiant-deploy: deploy tick in progress; queued retry marker for next tick")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="radiant-deploy", description="RADiant pull-based auto-deploy coordinator")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("tick", help="run one auto-deploy check/apply cycle")
    ps = sub.add_parser("status", help="print deploy coordinator state")
    ps.add_argument("--json", action="store_true", dest="as_json")
    ph = sub.add_parser("hold", help="pause automatic deploys")
    ph.add_argument("--reason", default="manual operator hold")
    sub.add_parser("unhold", help="resume automatic deploys")
    sub.add_parser("retry", help="clear failed_commit so the next tick retries")

    args = p.parse_args(argv)
    cfg = DeployConfig.from_env()
    if args.cmd == "tick":
        return tick(cfg)
    if args.cmd == "status":
        return cmd_status(cfg, as_json=args.as_json)
    if args.cmd == "hold":
        return cmd_hold(cfg, args.reason)
    if args.cmd == "unhold":
        return cmd_unhold(cfg)
    if args.cmd == "retry":
        return cmd_retry(cfg)
    return 2


if __name__ == "__main__":
    sys.exit(main())
