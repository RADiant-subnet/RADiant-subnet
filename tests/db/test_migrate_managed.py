"""Unit tests for managed Postgres (Neon) connection, --grants-only, and neon_superuser guards."""

from __future__ import annotations

import contextlib

import psycopg
import pytest

from db import connection, migrate


class _FakeCur:
    def __init__(self, row):
        self._row = row

    def fetchone(self):
        return self._row


class _FakeConn:
    def __init__(self, *, can_manage: bool, existing_roles: set[str], privileged_roles: set[str] | None = None):
        self.can_manage = can_manage
        self.existing_roles = existing_roles
        self.privileged_roles = privileged_roles or set()
        self.executed: list[str] = []

    def execute(self, query, params=()):
        text = query.as_string(None) if hasattr(query, "as_string") else str(query)
        self.executed.append(text)
        if "rolsuper OR r.rolcreaterole" in text:
            return _FakeCur({"ok": self.can_manage})
        if "AS privileged" in text:
            return _FakeCur({"privileged": params[0] in self.privileged_roles})
        if "FROM pg_roles WHERE rolname" in text:
            return _FakeCur({"?": 1} if params[0] in self.existing_roles else None)
        if "current_database()" in text:
            return _FakeCur({"d": "neondb"})
        return _FakeCur(None)


def test_connect_disables_prepared_statements_for_neon_pooler_urls(monkeypatch):
    seen: list[dict] = []

    class DummyConn:
        closed = False

        def commit(self):
            pass

        def rollback(self):
            pass

        def close(self):
            pass

    def fake_connect(url, **kwargs):
        seen.append({"url": url, **kwargs})
        return DummyConn()

    monkeypatch.setattr(psycopg, "connect", fake_connect)

    with connection.connect("postgresql://u:p@ep-cool-123-pooler.us-east-2.aws.neon.tech/neondb?sslmode=verify-full"):
        pass
    with connection.connect("postgresql://u:p@ep-cool-123.us-east-2.aws.neon.tech/neondb?sslmode=verify-full&sslrootcert=/custom/ca.pem"):
        pass
    # Legacy sslmode=require is transparently upgraded to verify-full + concrete CA bundle on connect().
    with connection.connect("postgresql://u:p@ep-cool-123.us-east-2.aws.neon.tech/neondb?sslmode=require"):
        pass

    assert seen[0].get("prepare_threshold") is None and "prepare_threshold" in seen[0]
    assert seen[0]["sslrootcert"] == connection.default_sslrootcert()
    assert "prepare_threshold" not in seen[1]
    assert "sslrootcert" not in seen[1]  # explicit custom sslrootcert preserved
    assert seen[2]["sslmode"] == "verify-full"
    assert seen[2]["sslrootcert"] == connection.default_sslrootcert()


@pytest.mark.parametrize(
    "bad_url,env",
    [
        ("postgresql://u:topsecretpw@ep-cool-123.us-east-2.aws.neon.tech/neondb", {}),
        ("postgresql://u:topsecretpw@ep-cool-123.us-east-2.aws.neon.tech/neondb?sslmode=disable", {}),
        ("postgresql://u:topsecretpw@ep-cool-123.us-east-2.aws.neon.tech/neondb?sslmode=prefer", {}),
        ("postgresql://u:topsecretpw@ep-cool-123.us-east-2.aws.neon.tech/neondb?sslmode=require", {}),
        ("postgresql://u:topsecretpw@ep-cool-123.us-east-2.aws.neon.tech/neondb?sslmode=verify-ca", {}),
        ("postgresql://u:topsecretpw@ep-cool-123.us-east-2.aws.neon.tech/neondb?sslmode=VERIFY-FULL", {}),
        ("postgresql://u:topsecretpw@203.0.113.10:5432/neondb?sslmode=require", {}),
        ("postgresql://u:topsecretpw@127.0.0.1:5432,ep-cool-123.us-east-2.aws.neon.tech:5432/neondb?sslmode=require", {}),
        ("host=ep-cool-123.us-east-2.aws.neon.tech dbname=neondb password=topsecretpw sslmode=require", {}),
        ("postgresql:///radiant", {"PGHOST": "db.example.net", "PGSSLMODE": "disable"}),
        ("postgresql:///radiant", {"PGHOSTADDR": "203.0.113.10"}),
        ("postgresql:///radiant?host=%40radiant&hostaddr=203.0.113.10", {}),
        ("postgresql:///radiant?service=prod", {}),
        ("postgresql:///radiant", {"PGSERVICE": "prod"}),
        ("not-a-dsn-topsecretpw", {}),
    ],
)
def test_validate_database_tls_rejects_unverified_remote_urls(bad_url: str, env: dict[str, str]):
    with pytest.raises(ValueError) as exc_info:
        connection.validate_database_tls(bad_url, env=env)
    assert "topsecretpw" not in str(exc_info.value)


def test_resolve_database_tls_kwargs_upgrades_legacy_require_and_resolves_system_rootcert(tmp_path):
    no_home_crt_env = {"HOME": str(tmp_path)}

    # Plaintext, unset, or noncanonical uppercase modes are rejected even with allow_upgrade=True.
    for bad in (
        "postgresql://u:p@ep-cool.us-east-2.aws.neon.tech/neondb",
        "postgresql://u:p@ep-cool.us-east-2.aws.neon.tech/neondb?sslmode=disable",
        "postgresql://u:p@ep-cool.us-east-2.aws.neon.tech/neondb?sslmode=prefer",
        "postgresql://u:p@ep-cool.us-east-2.aws.neon.tech/neondb?sslmode=VERIFY-FULL",
        "postgresql://u:p@ep-cool.us-east-2.aws.neon.tech/neondb?sslmode=REQUIRE",
    ):
        with pytest.raises(ValueError, match="sslmode=verify-full"):
            connection.resolve_database_tls_kwargs(bad, env=no_home_crt_env, allow_upgrade=True)

    # Legacy require -> upgraded to verify-full + readable CA bundle file when ~/.postgresql/root.crt is absent.
    upgraded = connection.resolve_database_tls_kwargs(
        "postgresql://u:p@ep-cool.us-east-2.aws.neon.tech/neondb?sslmode=require",
        env=no_home_crt_env,
        allow_upgrade=True,
    )
    assert upgraded["sslmode"] == "verify-full"
    assert upgraded["sslrootcert"] == connection.default_sslrootcert()

    # Existing ~/.postgresql/root.crt is preserved when sslrootcert is not configured.
    pg_dir = tmp_path / ".postgresql"
    pg_dir.mkdir()
    (pg_dir / "root.crt").write_text("-----BEGIN CERTIFICATE-----\n", encoding="utf-8")
    preserved = connection.resolve_database_tls_kwargs(
        "postgresql://u:p@ep-cool.us-east-2.aws.neon.tech/neondb?sslmode=verify-full",
        env=no_home_crt_env,
        allow_upgrade=True,
    )
    assert preserved == {}

    # Explicit sslrootcert=system is still mapped to concrete CA bundle even when ~/.postgresql/root.crt exists.
    sys_kw = connection.resolve_database_tls_kwargs(
        "postgresql://u:p@ep-cool.us-east-2.aws.neon.tech/neondb?sslmode=verify-full&sslrootcert=system",
        env=no_home_crt_env,
        allow_upgrade=True,
    )
    assert "sslmode" not in sys_kw
    assert sys_kw["sslrootcert"] == connection.default_sslrootcert()


@pytest.mark.parametrize(
    "ok_url,env",
    [
        ("postgresql://u:p@ep-cool-123.us-east-2.aws.neon.tech/neondb?sslmode=verify-full", {}),
        ("postgresql://u:p@ep-cool-123-pooler.us-east-2.aws.neon.tech/neondb?channel_binding=require&sslmode=verify-full&sslrootcert=system", {}),
        ("postgresql://u:p@ep-cool-123.us-east-2.aws.neon.tech/neondb", {"PGSSLMODE": "verify-full"}),
        ("host=ep-cool-123.us-east-2.aws.neon.tech dbname=neondb sslmode=verify-full", {}),
        ("postgresql://postgres:test@127.0.0.1:5432/postgres", {}),
        ("postgresql://postgres:test@localhost:5432/postgres", {}),
        ("postgresql://postgres:test@[::1]:5432/postgres", {}),
        ("postgresql://radiant:test@postgres:5432/radiant", {}),
        ("postgresql:///radiant", {}),
        ("postgresql:///radiant?host=/var/run/postgresql", {}),
        ("postgresql:///radiant?host=%40radiant", {}),
        ("postgresql:///radiant", {"PGHOST": "/var/run/postgresql"}),
        ("postgresql:///radiant", {"PGHOST": "@radiant"}),
    ],
)
def test_validate_database_tls_allows_verify_full_and_local_hosts(ok_url: str, env: dict[str, str]):
    connection.validate_database_tls(ok_url, env=env)


def test_grants_only_skips_create_alter_role_and_rejects_privileged(monkeypatch):
    conn = _FakeConn(
        can_manage=False,
        existing_roles={"radiant_api", "radiant_readonly", "radiant_watcher"},
        privileged_roles={"radiant_watcher"},
    )

    @contextlib.contextmanager
    def fake_connect(url, **kw):
        yield conn

    monkeypatch.setattr(migrate, "connect", fake_connect)

    # Non-privileged pre-created roles get GRANT/REVOKE without CREATE/ALTER ROLE.
    migrate.ensure_readonly_role("postgresql://neon/neondb", "radiant_readonly", "", grants_only=True)
    configured = migrate.ensure_service_roles("postgresql://neon/neondb", {"api": ("radiant_api", "")}, grants_only=True)
    assert configured == ["radiant_api"]
    assert not any("CREATE ROLE" in q or "ALTER ROLE" in q for q in conn.executed)
    assert any("GRANT SELECT ON ALL TABLES" in q for q in conn.executed)
    assert any("GRANT SELECT, INSERT ON TABLE" in q for q in conn.executed)

    # Missing role in managed mode raises a clear operator error.
    with pytest.raises(migrate.MigrationError, match="does not exist"):
        migrate.ensure_service_roles("postgresql://neon/neondb", {"worker": ("radiant_worker", "")}, grants_only=True)

    # Role that inherited neon_superuser / superuser is refused loud and clear.
    with pytest.raises(migrate.MigrationError, match="neon_superuser"):
        migrate.ensure_service_roles("postgresql://neon/neondb", {"watcher": ("radiant_watcher", "")}, grants_only=True)


def test_migrate_rejects_pooled_url():
    with pytest.raises(migrate.MigrationError, match="direct \\(unpooled\\)"):
        migrate.migrate("postgresql://neondb_owner:pw@ep-cool-123-pooler.us-east-2.aws.neon.tech/neondb?sslmode=require")
