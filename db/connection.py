"""Postgres connections (psycopg 3).

Writes run in one transaction that commits on success and rolls back on any
exception. Rows come back as dicts.
"""

from __future__ import annotations

import contextlib
import ipaddress
import os
from collections.abc import Iterator, Mapping

import psycopg
from psycopg.conninfo import conninfo_to_dict
from psycopg.rows import dict_row

import config

# Local / internal hosts exempt from mandatory remote sslmode=verify-full.
# Includes loopback (localhost / 127.0.0.0/8 / ::1), Unix sockets, and the
# internal Docker Compose service name (`postgres` in docker-compose.yml).
_LOCAL_PG_HOSTS = frozenset({"", "localhost", "postgres"})


def _is_local_pg_host(host: str) -> bool:
    h = host.strip().lower()
    if h in _LOCAL_PG_HOSTS or h.startswith("/"):
        return True
    try:
        return ipaddress.ip_address(h).is_loopback
    except ValueError:
        return False


def validate_database_tls(url: str, *, env: Mapping[str, str] | None = None) -> None:
    """Require verified TLS (``sslmode=verify-full``) for every non-local Postgres host.

    Protects remote database traffic (e.g. Hippius CVM <-> Neon Postgres) against
    active MITM interception, which ``sslmode=require`` alone does not prevent.
    """
    params = conninfo_to_dict(url)
    hosts: list[str] = []
    for key in ("host", "hostaddr"):
        raw = params.get(key)
        if raw is not None:
            for item in str(raw).split(","):
                item = item.strip()
                if item:
                    hosts.append(item)

    remote_hosts = [h for h in hosts if not _is_local_pg_host(h)]
    if not remote_hosts:
        return

    src_env = os.environ if env is None else env
    sslmode = str(params.get("sslmode") or src_env.get("PGSSLMODE", "")).strip().lower()
    if sslmode != "verify-full":
        raise ValueError(
            f"remote Postgres connection ({', '.join(remote_hosts)}) must use "
            f"sslmode=verify-full (got {sslmode or 'unset'!r}) to verify server TLS certificates"
        )


def is_pooled_url(url: str) -> bool:
    """True for transaction-pooled Postgres URLs (e.g. Neon's -pooler. endpoint / PgBouncer)."""
    return "-pooler." in url or "pgbouncer=true" in url.lower()


@contextlib.contextmanager
def connect(url: str | None = None, *, autocommit: bool = False) -> Iterator[psycopg.Connection]:
    target = url or config.settings().require_database()
    validate_database_tls(target)
    # Managed transaction poolers (e.g. Neon's -pooler. endpoint / PgBouncer)
    # cannot share server-side prepared statements across transactions.
    kwargs: dict = {"row_factory": dict_row, "autocommit": autocommit}
    if is_pooled_url(target):
        kwargs["prepare_threshold"] = None
    conn = psycopg.connect(target, **kwargs)
    try:
        yield conn
        if not autocommit:
            conn.commit()
    except Exception:
        if not autocommit and not conn.closed:
            conn.rollback()
        raise
    finally:
        conn.close()
