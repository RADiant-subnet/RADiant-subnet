"""Real-credential Neon Postgres setup & integration check for R4.5.

Using the Neon API v2 (``NEON_API_KEY`` + ``NEON_PROJECT_ID``), this script:
  1. Ensures the target Neon branch exists (creating it from the project default
     branch if ``--ensure-branch`` is passed).
  2. Fetches ``neondb_owner``'s direct (unpooled) and pooled (``-pooler.``)
     connection URIs via ``GET /projects/{project_id}/connection_uri``.
  3. Cleans up any Neon-API/Console-created ``radiant_*`` roles that inherited
     ``neon_superuser`` (Neon grants ``neon_superuser`` to Console/API roles,
     which bypasses least-privilege RBAC!) and creates true non-privileged SQL
     roles via ``db.migrate`` on the direct URL.
  4. Verifies all Neon production guarantees end-to-end:
     - ``db.migrate.migrate`` refuses pooled (``-pooler.``) URLs.
     - ``db.migrate.migrate`` + SQL role provisioning succeeds on the direct URL.
     - Runtime ``-pooler.`` connections run repeated parameterized queries (10x,
       exercising ``prepare_threshold=None``) and ``pg_advisory_xact_lock`` cleanly.
     - Negative RBAC checks prove each role is denied unauthorized tables/writes.
  5. Optionally writes a ``0600`` shell env file (``--export-env-file``) containing
     the Neon URIs and generated role passwords for ``scripts/r45_exit_gate.sh``
     without ever printing secrets to stdout or stderr.

Usage:
    uv run --extra validator python -m scripts.check_neon --ensure-branch --ensure-roles --verbose
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import shlex
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import psycopg

from db import connection, migrate

NEON_API_BASE = "https://console.neon.tech/api/v2"
SERVICE_ROLES = (
    "radiant_api",
    "radiant_watcher",
    "radiant_worker",
    "radiant_round_worker",
    "radiant_weights",
    "radiant_readonly",
)
ROLE_PASSWORD_ENV = {
    "radiant_api": "RADIANT_DB_API_PASSWORD",
    "radiant_watcher": "RADIANT_DB_WATCHER_PASSWORD",
    "radiant_worker": "RADIANT_DB_WORKER_PASSWORD",
    "radiant_round_worker": "RADIANT_DB_ROUND_WORKER_PASSWORD",
    "radiant_weights": "RADIANT_DB_WEIGHTS_PASSWORD",
    "radiant_readonly": "RADIANT_DB_READONLY_PASSWORD",
}


_SENSITIVE_QUERY_KEYS = frozenset({"password", "passfile", "sslpassword"})
_CREDENTIAL_QUERY_KEYS = frozenset({"user", "password"})


def redact_url(url: str) -> str:
    parsed = urllib.parse.urlsplit(url)
    host = parsed.hostname or ""
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    port = f":{parsed.port}" if parsed.port else ""
    user = parsed.username or ""
    auth = f"{user}:***@" if user else ""
    if parsed.query:
        redacted_pairs = [
            (k, "***" if k.lower() in _SENSITIVE_QUERY_KEYS else v)
            for k, v in urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
        ]
        q = f"?{urllib.parse.urlencode(redacted_pairs, safe='*')}"
    else:
        q = ""
    return f"{parsed.scheme}://{auth}{host}{port}{parsed.path}{q}"


def _reject_query_credentials(url: str) -> None:
    parsed = urllib.parse.urlsplit(url)
    bad = sorted({
        k.lower()
        for k, _ in urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
        if k.lower() in _CREDENTIAL_QUERY_KEYS
    })
    if bad:
        raise ValueError(
            f"database URL must not specify {', '.join(bad)} in query parameters "
            f"(use URI userinfo instead): {redact_url(url)}"
        )


def enforce_verify_full(url: str) -> str:
    """Return ``url`` with ``sslmode=verify-full`` (and ``sslrootcert=system`` if unset).

    Preserves all non-``sslmode`` query segments verbatim so PostgreSQL URI encodings
    such as ``%20`` and literal ``+`` characters are never rewritten into form-encoding.
    """
    parsed = urllib.parse.urlsplit(url)
    kept: list[str] = []
    has_sslrootcert = False
    if parsed.query:
        for segment in parsed.query.split("&"):
            if not segment:
                continue
            raw_key = segment.split("=", 1)[0]
            key_lower = urllib.parse.unquote(raw_key).lower()
            if key_lower == "sslmode":
                continue
            if key_lower == "sslrootcert":
                has_sslrootcert = True
            kept.append(segment)
    kept.append("sslmode=verify-full")
    if not has_sslrootcert:
        kept.append("sslrootcert=system")
    query = "&".join(kept)
    return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, parsed.path, query, parsed.fragment))


def with_credentials(base_url: str, username: str, password: str) -> str:
    """Return ``base_url`` with its userinfo replaced by ``username:password``."""
    _reject_query_credentials(base_url)
    parsed = urllib.parse.urlsplit(base_url)
    host = parsed.hostname or ""
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    port = f":{parsed.port}" if parsed.port else ""
    u = urllib.parse.quote(username, safe="")
    p = urllib.parse.quote(password, safe="")
    netloc = f"{u}:{p}@{host}{port}"
    return urllib.parse.urlunsplit((parsed.scheme, netloc, parsed.path, parsed.query, parsed.fragment))


class NeonAPIError(RuntimeError):
    def __init__(self, status: int, path: str, body: str) -> None:
        super().__init__(f"Neon API {status} on {path}: {body[:500]}")
        self.status = status
        self.path = path
        self.body = body


class NeonClient:
    def __init__(self, api_key: str, base_url: str = NEON_API_BASE, timeout_s: float = 30.0) -> None:
        if not api_key:
            raise ValueError("NEON_API_KEY is not set")
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s

    def request(self, method: str, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        url = f"{self.base_url}/{path.lstrip('/')}"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Accept": "application/json",
            "User-Agent": "radiant-subnet-r45/1.0",
        }
        data = None
        if payload is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers=headers, method=method.upper())
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                return json.loads(raw) if raw.strip() else {}
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise NeonAPIError(exc.code, path, body) from None

    def list_branches(self, project_id: str) -> list[dict[str, Any]]:
        return self.request("GET", f"/projects/{project_id}/branches").get("branches", [])

    def create_branch(self, project_id: str, name: str, parent_id: str | None = None) -> dict[str, Any]:
        body: dict[str, Any] = {
            "branch": {"name": name},
            "endpoints": [{"type": "read_write"}],
        }
        if parent_id:
            body["branch"]["parent_id"] = parent_id
        return self.request("POST", f"/projects/{project_id}/branches", body)

    def ensure_branch(self, project_id: str, branch_name: str, create: bool = False, verbose: bool = False) -> dict[str, Any]:
        branches = self.list_branches(project_id)
        for b in branches:
            if b.get("name") == branch_name or b.get("id") == branch_name:
                if verbose:
                    print(f"[neon] using existing branch name={b['name']} id={b['id']}", flush=True)
                return b
        if not create:
            names = [b.get("name") for b in branches]
            raise RuntimeError(f"Neon branch {branch_name!r} not found (available: {names}); pass --ensure-branch to create it")
        parent = next((b for b in branches if b.get("default") or b.get("primary")), branches[0] if branches else None)
        parent_id = parent["id"] if parent else None
        if verbose:
            print(f"[neon] creating branch {branch_name!r} from parent={parent_id or 'default'}...", flush=True)
        resp = self.create_branch(project_id, branch_name, parent_id=parent_id)
        branch = resp["branch"]
        for _ in range(30):
            cur = self.request("GET", f"/projects/{project_id}/branches/{branch['id']}").get("branch", branch)
            if cur.get("current_state") in ("ready", "active", None):
                return cur
            time.sleep(2)
        return branch

    def delete_role(self, project_id: str, branch_id: str, role_name: str) -> None:
        self.request("DELETE", f"/projects/{project_id}/branches/{branch_id}/roles/{urllib.parse.quote(role_name, safe='')}")

    def restart_branch_endpoints(self, project_id: str, branch_id: str, verbose: bool = False) -> None:
        """Restart compute endpoints on ``branch_id`` to flush stale PgBouncer role-OID pools."""
        eps = self.request("GET", f"/projects/{project_id}/branches/{branch_id}/endpoints").get("endpoints", [])
        for ep in eps:
            ep_id = ep.get("id")
            if not ep_id:
                continue
            if verbose:
                print(f"[neon] restarting endpoint {ep_id} to flush PgBouncer role cache...", flush=True)
            self.request("POST", f"/projects/{project_id}/endpoints/{ep_id}/restart")
            for _ in range(30):
                cur = self.request("GET", f"/projects/{project_id}/endpoints/{ep_id}").get("endpoint", {})
                if cur.get("current_state") == "active":
                    break
                time.sleep(2)

    def connection_uri(
        self,
        project_id: str,
        *,
        branch_id: str,
        database_name: str,
        role_name: str,
        pooled: bool,
    ) -> str:
        qs = urllib.parse.urlencode({
            "branch_id": branch_id,
            "database_name": database_name,
            "role_name": role_name,
            "pooled": "true" if pooled else "false",
        })
        uri = self.request("GET", f"/projects/{project_id}/connection_uri?{qs}").get("uri", "")
        if not uri:
            raise RuntimeError(f"Neon did not return a connection_uri for role={role_name!r} pooled={pooled}")
        return enforce_verify_full(uri)


def drop_privileged_service_roles(
    *,
    owner_direct_url: str,
    role_names: tuple[str, ...],
    client: NeonClient | None = None,
    project_id: str = "",
    branch_id: str = "",
    verbose: bool = False,
) -> list[str]:
    """Remove any target role that inherited ``neon_superuser`` (e.g. created via Neon Console/API).

    Those roles cannot be made least-privilege via GRANT/REVOKE; deleting them lets
    ``db.migrate`` recreate them as standard non-privileged SQL roles.
    """
    dropped: list[str] = []
    with connection.connect(owner_direct_url) as conn:
        privileged = [r for r in role_names if migrate._is_privileged_role(conn, r)]
    if not privileged:
        return dropped
    for role in privileged:
        if verbose:
            print(
                f"[neon] role {role!r} has neon_superuser privileges (created via Neon API/Console); "
                f"removing so db.migrate can recreate it as a least-privilege SQL role...",
                flush=True,
            )
        if client and project_id and branch_id:
            try:
                client.delete_role(project_id, branch_id, role)
                dropped.append(role)
                continue
            except NeonAPIError:
                pass
        with connection.connect(owner_direct_url) as conn:
            conn.execute(psycopg.sql.SQL("DROP ROLE IF EXISTS {}").format(psycopg.sql.Identifier(role)))
        dropped.append(role)
    return dropped


def _expect_privilege_error(conn: psycopg.Connection, label: str, query: str) -> None:
    try:
        with conn.transaction():
            conn.execute(query)
    except psycopg.errors.InsufficientPrivilege:
        return
    except psycopg.errors.ReadOnlySqlTransaction:
        return
    except psycopg.Error as exc:
        raise AssertionError(f"{label}: expected InsufficientPrivilege, got {type(exc).__name__}: {exc}") from None
    raise AssertionError(f"{label}: query unexpectedly SUCCEEDED — least-privilege RBAC failed!")


def run_neon_checks(
    *,
    owner_direct_url: str,
    owner_pooled_url: str,
    role_passwords: dict[str, str],
    verbose: bool = False,
) -> tuple[dict[str, str], dict[str, Any]]:
    """Run all R4.5 real-credential Neon Postgres checks and return (role_urls, summary)."""
    def log(msg: str) -> None:
        if verbose:
            print(f"[check_neon] {msg}", flush=True)

    _reject_query_credentials(owner_direct_url)
    _reject_query_credentials(owner_pooled_url)

    # 1. Pooled URL must be rejected by db.migrate.
    log(f"1/4 verifying db.migrate rejects pooled URL ({redact_url(owner_pooled_url)})")
    if not connection.is_pooled_url(owner_pooled_url):
        raise AssertionError(f"expected pooled URL to contain '-pooler.': {redact_url(owner_pooled_url)}")
    try:
        migrate.migrate(owner_pooled_url)
    except migrate.MigrationError as exc:
        log(f"    OK: rejected pooled URL ({exc})")
    else:
        raise AssertionError("db.migrate unexpectedly accepted a pooled URL")

    # 2. Direct URL migrations + true least-privilege SQL role creation & grants.
    log(f"2/4 running db.migrate + SQL role provisioning on direct URL ({redact_url(owner_direct_url)})")
    if connection.is_pooled_url(owner_direct_url):
        raise AssertionError(f"direct URL must not contain '-pooler.': {redact_url(owner_direct_url)}")
    applied = migrate.migrate(owner_direct_url)
    migrate.ensure_readonly_role(owner_direct_url, "radiant_readonly", role_passwords["radiant_readonly"])
    svc_roles = migrate.ensure_service_roles(
        owner_direct_url,
        {
            "api": ("radiant_api", role_passwords["radiant_api"]),
            "watcher": ("radiant_watcher", role_passwords["radiant_watcher"]),
            "worker": ("radiant_worker", role_passwords["radiant_worker"]),
            "round_worker": ("radiant_round_worker", role_passwords["radiant_round_worker"]),
            "weights": ("radiant_weights", role_passwords["radiant_weights"]),
        },
    )
    log(f"    OK: applied={applied or 'none (up to date)'}, sql_roles={svc_roles + ['radiant_readonly']}")

    role_urls = {
        role: with_credentials(owner_pooled_url, role, role_passwords[role])
        for role in SERVICE_ROLES
    }

    # 3. Runtime -pooler. queries (10x parameterized loop -> exercises prepare_threshold=None) + xact advisory lock.
    log("3/4 verifying pooled runtime queries (10x parameterized loop) & pg_advisory_xact_lock on all 4 SQL roles")
    for role, url in role_urls.items():
        if not connection.is_pooled_url(url):
            raise AssertionError(f"role {role!r} URL is not pooled: {redact_url(url)}")
        # After dropping & recreating a role with the same name, PgBouncer can briefly
        # hand out a stale cached backend referencing the old OID ("invalid role OID");
        # retrying once or twice lets PgBouncer discard the stale backend cleanly.
        for attempt in range(4):
            try:
                with connection.connect(url) as conn:
                    who = conn.execute("SELECT current_user AS u, current_database() AS d").fetchone()
                    assert who and who["u"] == role, f"connected as {who!r}, expected role {role!r}"
                    for i in range(10):
                        row = conn.execute("SELECT count(*) AS n FROM campaigns WHERE id <> %s", (f"__probe_{i}",)).fetchone()
                        assert row is not None and row["n"] >= 0
                    conn.execute("SELECT pg_advisory_xact_lock(%s)", (0x5241_4545,))
                break
            except psycopg.Error as exc:
                if "invalid role OID" in str(exc) and attempt < 3:
                    log(f"    retrying {role} after stale PgBouncer pool entry ({exc})")
                    time.sleep(2)
                    continue
                raise
        log(f"    OK: {role} connected via {redact_url(url)} (10x parameterized queries + pg_advisory_xact_lock passed)")

    # 4. Negative least-privilege RBAC checks on every role.
    log("4/4 verifying least-privilege RBAC isolation on Neon")
    with connection.connect(role_urls["radiant_readonly"]) as conn:
        conn.execute("SELECT count(*) FROM campaigns").fetchone()
        conn.execute("SELECT count(*) FROM submissions").fetchone()
        _expect_privilege_error(conn, "radiant_readonly DELETE campaigns", "DELETE FROM campaigns WHERE id = '__ro_probe'")
        _expect_privilege_error(conn, "radiant_readonly CREATE TABLE", "CREATE TABLE __ro_should_fail (id int)")
    log("    OK: radiant_readonly SELECT allowed, DELETE/CREATE denied")

    with connection.connect(role_urls["radiant_api"]) as conn:
        conn.execute("SELECT count(*) FROM campaigns").fetchone()
        conn.execute("SELECT count(*) FROM upload_authorizations").fetchone()
        conn.execute("SELECT count(*) FROM round_evidence_items").fetchone()
        _expect_privilege_error(conn, "radiant_api SELECT round_data_items", "SELECT count(*) FROM round_data_items")
        _expect_privilege_error(conn, "radiant_api SELECT round_data_draws", "SELECT count(*) FROM round_data_draws")
        _expect_privilege_error(conn, "radiant_api DELETE campaigns", "DELETE FROM campaigns WHERE id = '__api_probe'")
        _expect_privilege_error(conn, "radiant_api UPDATE submissions", "UPDATE submissions SET state = 'rejected' WHERE id = -1")
        _expect_privilege_error(conn, "radiant_api DELETE upload_authorizations", "DELETE FROM upload_authorizations WHERE id = -1")
    log("    OK: radiant_api SELECT allowed (incl. round_evidence_items), raw round_data_* and unauthorized writes denied")

    with connection.connect(role_urls["radiant_watcher"]) as conn:
        conn.execute("SELECT count(*) FROM submissions").fetchone()
        _expect_privilege_error(conn, "radiant_watcher DELETE campaigns", "DELETE FROM campaigns WHERE id = '__w_probe'")
        _expect_privilege_error(conn, "radiant_watcher UPDATE submissions", "UPDATE submissions SET state = 'rejected' WHERE id = -1")
        _expect_privilege_error(conn, "radiant_watcher SELECT upload_authorizations", "SELECT count(*) FROM upload_authorizations")
    log("    OK: radiant_watcher SELECT submissions allowed, campaigns/UPDATE submissions/upload_authorizations denied")

    with connection.connect(role_urls["radiant_worker"]) as conn:
        conn.execute("SELECT count(*) FROM submissions").fetchone()
        conn.execute("SELECT count(*) FROM upload_authorizations").fetchone()
        _expect_privilege_error(conn, "radiant_worker DELETE campaigns", "DELETE FROM campaigns WHERE id = '__wk_probe'")
        _expect_privilege_error(conn, "radiant_worker DELETE submissions", "DELETE FROM submissions WHERE id = -1")
    log("    OK: radiant_worker SELECT allowed, DELETE campaigns / DELETE submissions denied")

    with connection.connect(role_urls["radiant_round_worker"]) as conn:
        conn.execute("SELECT count(*) FROM rounds").fetchone()
        conn.execute("SELECT count(*) FROM round_data_draws").fetchone()
        _expect_privilege_error(conn, "radiant_round_worker DELETE campaigns", "DELETE FROM campaigns WHERE id = '__rw_probe'")
        _expect_privilege_error(conn, "radiant_round_worker DELETE submissions", "DELETE FROM submissions WHERE id = -1")
        _expect_privilege_error(conn, "radiant_round_worker SELECT upload_authorizations", "SELECT count(*) FROM upload_authorizations")
    log("    OK: radiant_round_worker rounds/draws allowed, DELETE campaigns/submissions & upload_authorizations denied")

    with connection.connect(role_urls["radiant_weights"]) as conn:
        conn.execute("SELECT count(*) FROM weight_sets").fetchone()
        conn.execute("SELECT count(*) FROM leader_history").fetchone()
        _expect_privilege_error(conn, "radiant_weights DELETE campaigns", "DELETE FROM campaigns WHERE id = '__wt_probe'")
        _expect_privilege_error(conn, "radiant_weights UPDATE submissions", "UPDATE submissions SET state = 'rejected' WHERE id = -1")
        _expect_privilege_error(conn, "radiant_weights SELECT upload_authorizations", "SELECT count(*) FROM upload_authorizations")
    log("    OK: radiant_weights weight_sets/leader_history allowed, DELETE campaigns / UPDATE submissions / upload_authorizations denied")

    return role_urls, {
        "applied_migrations": applied,
        "service_roles": svc_roles,
        "roles_verified": list(role_urls.keys()),
    }


def write_exported_env(path: Path, values: dict[str, str]) -> None:
    lines = ["# Generated by scripts/check_neon.py (0600); do not commit."]
    for k, v in values.items():
        lines.append(f"{k}={shlex.quote(v)}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m scripts.check_neon")
    p.add_argument("--project-id", default=os.environ.get("NEON_PROJECT_ID", ""))
    p.add_argument("--branch", default=os.environ.get("NEON_BRANCH", "r45-testnet"))
    p.add_argument("--database", default=os.environ.get("NEON_DATABASE", "neondb"))
    p.add_argument("--owner-role", default=os.environ.get("NEON_OWNER_ROLE", "neondb_owner"))
    p.add_argument("--ensure-branch", action="store_true", help="create the branch from default if missing")
    p.add_argument("--ensure-roles", action="store_true", help="recreate any neon_superuser service roles as SQL roles")
    p.add_argument("--export-env-file", type=Path, default=None, help="write Neon URIs & role passwords to a 0600 env file")
    p.add_argument("--verbose", "-v", action="store_true")
    args = p.parse_args(argv)

    try:
        api_key = os.environ.get("NEON_API_KEY", "").strip()
        client: NeonClient | None = None
        branch_id = ""
        if api_key and args.project_id:
            client = NeonClient(api_key)
            branch = client.ensure_branch(args.project_id, args.branch, create=args.ensure_branch, verbose=args.verbose)
            branch_id = branch["id"]
            owner_direct_url = client.connection_uri(
                args.project_id, branch_id=branch_id, database_name=args.database, role_name=args.owner_role, pooled=False
            )
            owner_pooled_url = client.connection_uri(
                args.project_id, branch_id=branch_id, database_name=args.database, role_name=args.owner_role, pooled=True
            )
        else:
            owner_direct_url = os.environ.get("NEON_OWNER_DIRECT_URL", "").strip()
            owner_pooled_url = os.environ.get("NEON_OWNER_POOLED_URL", "").strip()
            if not owner_direct_url or not owner_pooled_url:
                raise RuntimeError(
                    "Set NEON_API_KEY + NEON_PROJECT_ID, or provide NEON_OWNER_DIRECT_URL and NEON_OWNER_POOLED_URL"
                )

        if args.ensure_roles:
            dropped = drop_privileged_service_roles(
                owner_direct_url=owner_direct_url,
                role_names=SERVICE_ROLES,
                client=client,
                project_id=args.project_id,
                branch_id=branch_id,
                verbose=args.verbose,
            )
            if dropped and client and args.project_id and branch_id:
                client.restart_branch_endpoints(args.project_id, branch_id, verbose=args.verbose)

        role_passwords = {
            role: os.environ.get(env_key, "").strip() or secrets.token_hex(24)
            for role, env_key in ROLE_PASSWORD_ENV.items()
        }

        role_urls, summary = run_neon_checks(
            owner_direct_url=owner_direct_url,
            owner_pooled_url=owner_pooled_url,
            role_passwords=role_passwords,
            verbose=args.verbose,
        )
        if args.export_env_file:
            write_exported_env(
                args.export_env_file,
                {
                    "NEON_OWNER_DIRECT_URL": owner_direct_url,
                    "NEON_OWNER_POOLED_URL": owner_pooled_url,
                    "NEON_API_DATABASE_URL": role_urls["radiant_api"],
                    "NEON_WATCHER_DATABASE_URL": role_urls["radiant_watcher"],
                    "NEON_WORKER_DATABASE_URL": role_urls["radiant_worker"],
                    "NEON_ROUND_WORKER_DATABASE_URL": role_urls["radiant_round_worker"],
                    "NEON_WEIGHTS_DATABASE_URL": role_urls["radiant_weights"],
                    "NEON_READONLY_DATABASE_URL": role_urls["radiant_readonly"],
                    "RADIANT_DB_API_PASSWORD": role_passwords["radiant_api"],
                    "RADIANT_DB_WATCHER_PASSWORD": role_passwords["radiant_watcher"],
                    "RADIANT_DB_WORKER_PASSWORD": role_passwords["radiant_worker"],
                    "RADIANT_DB_ROUND_WORKER_PASSWORD": role_passwords["radiant_round_worker"],
                    "RADIANT_DB_WEIGHTS_PASSWORD": role_passwords["radiant_weights"],
                    "RADIANT_DB_READONLY_PASSWORD": role_passwords["radiant_readonly"],
                },
            )
            if args.verbose:
                print(f"[check_neon] exported Neon URIs & SQL role passwords (0600) to {args.export_env_file}", flush=True)

        print(f"check_neon: PASSED ({json.dumps(summary)})")
        return 0
    except Exception as exc:
        print(f"check_neon: FAILED: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
