"""Postgres connections (psycopg 3).

Writes run in one transaction that commits on success and rolls back on any
exception. Rows come back as dicts.
"""

from __future__ import annotations

import contextlib
import ipaddress
import logging
import os
from collections.abc import Iterator, Mapping
from pathlib import Path

import certifi
import psycopg
from psycopg.conninfo import conninfo_to_dict
from psycopg.rows import dict_row

import config

logger = logging.getLogger(__name__)

# Local / internal hosts exempt from mandatory remote sslmode=verify-full.
# Includes loopback (localhost / 127.0.0.0/8 / ::1), Unix sockets, and the
# internal Docker Compose service name (`postgres` in docker-compose.yml).
_LOCAL_PG_HOSTS = frozenset({"", "localhost", "postgres"})

# Standard OS CA bundle paths checked before falling back to certifi.
# Necessary because psycopg-binary's bundled OpenSSL compiles OPENSSLDIR to a
# nonexistent path (/usr/lib/psycopg-openssl), and libpq without sslrootcert
# defaults only to ~/.postgresql/root.crt (absent on fresh hosts and HOME=/tmp).
_SYSTEM_CA_BUNDLES = (
    "/etc/ssl/certs/ca-certificates.crt",  # Debian / Ubuntu
    "/etc/pki/tls/certs/ca-bundle.crt",    # RHEL / Rocky / Alma / Fedora
    "/etc/ssl/cert.pem",                   # macOS / Alpine / FreeBSD
)


def default_sslrootcert() -> str:
    """Return a readable CA bundle path for libpq ``sslmode=verify-full``."""
    for path in _SYSTEM_CA_BUNDLES:
        if Path(path).is_file():
            return path
    return certifi.where()


def _is_local_pg_host(host: str) -> bool:
    h = host.strip().lower()
    if h in _LOCAL_PG_HOSTS or h.startswith("/"):
        return True
    try:
        return ipaddress.ip_address(h).is_loopback
    except ValueError:
        return False


def resolve_database_tls_kwargs(
    url: str,
    *,
    env: Mapping[str, str] | None = None,
    allow_upgrade: bool = True,
) -> dict[str, str]:
    """Validate remote Postgres TLS policy and return effective libpq TLS overrides.

    - Rejects libpq service-file indirection (``service``/``PGSERVICE``) so host/TLS
      settings cannot be hidden in external files.
    - Resolves effective hosts from both ``url`` and ``PGHOST``/``PGHOSTADDR`` before
      applying the local-host exemption.
    - For remote hosts, rejects plaintext/downgrade modes (``disable``, ``allow``,
      ``prefer``, or unset). When ``allow_upgrade=True`` (runtime ``connect()`` and
      ``backup_db``), legacy ``require``/``verify-ca`` URLs are transparently upgraded
      to ``verify-full`` with a verified CA bundle so existing deployments upgrade
      without downtime while immediately gaining MITM protection. When
      ``allow_upgrade=False`` (``preflight`` / strict validation), ``verify-full``
      must be configured explicitly.
    - When ``sslrootcert`` is unset or ``system``, supplies a concrete CA bundle file
      path (``default_sslrootcert()``) so ``psycopg-binary`` and older ``pg_dump``
      binaries work on fresh hosts and ``systemd`` units with ``HOME=/tmp``.
    """
    try:
        params = conninfo_to_dict(url)
    except psycopg.Error:
        raise ValueError("invalid Postgres connection string") from None

    src_env = os.environ if env is None else env

    if (
        str(params.get("service") or "").strip()
        or str(params.get("servicefile") or "").strip()
        or str(src_env.get("PGSERVICE") or "").strip()
        or str(src_env.get("PGSERVICEFILE") or "").strip()
    ):
        raise ValueError(
            "Postgres service-file indirection (service/PGSERVICE) is not permitted; "
            "specify host and sslmode=verify-full explicitly"
        )

    hosts: list[str] = []
    for key, env_key in (("host", "PGHOST"), ("hostaddr", "PGHOSTADDR")):
        raw = params.get(key)
        effective = str(raw) if raw is not None and str(raw).strip() else str(src_env.get(env_key, ""))
        if effective:
            for item in effective.split(","):
                item = item.strip()
                if item:
                    hosts.append(item)

    remote_hosts = [h for h in hosts if not _is_local_pg_host(h)]
    if not remote_hosts:
        return {}

    sslmode = str(params.get("sslmode") or src_env.get("PGSSLMODE", "")).strip().lower()
    tls_kwargs: dict[str, str] = {}
    if sslmode == "verify-full":
        pass
    elif allow_upgrade and sslmode in ("require", "verify-ca"):
        logger.warning(
            "upgrading remote Postgres sslmode=%s to verify-full for %s; "
            "update RADIANT_DATABASE_URL to sslmode=verify-full&sslrootcert=system",
            sslmode,
            ", ".join(remote_hosts),
        )
        tls_kwargs["sslmode"] = "verify-full"
    else:
        raise ValueError(
            f"remote Postgres connection ({', '.join(remote_hosts)}) must use "
            f"sslmode=verify-full (got {sslmode or 'unset'!r}) to verify server TLS certificates"
        )

    sslrootcert = str(params.get("sslrootcert") or src_env.get("PGSSLROOTCERT", "")).strip()
    if not sslrootcert or sslrootcert.lower() == "system":
        tls_kwargs["sslrootcert"] = default_sslrootcert()

    return tls_kwargs


def validate_database_tls(
    url: str,
    *,
    env: Mapping[str, str] | None = None,
    allow_upgrade: bool = False,
) -> None:
    """Validate that ``url`` satisfies remote verified-TLS policy (``sslmode=verify-full``)."""
    resolve_database_tls_kwargs(url, env=env, allow_upgrade=allow_upgrade)


def is_pooled_url(url: str) -> bool:
    """True for transaction-pooled Postgres URLs (e.g. Neon's -pooler. endpoint / PgBouncer)."""
    return "-pooler." in url or "pgbouncer=true" in url.lower()


@contextlib.contextmanager
def connect(url: str | None = None, *, autocommit: bool = False) -> Iterator[psycopg.Connection]:
    target = url or config.settings().require_database()
    tls_kwargs = resolve_database_tls_kwargs(target, allow_upgrade=True)
    # Managed transaction poolers (e.g. Neon's -pooler. endpoint / PgBouncer)
    # cannot share server-side prepared statements across transactions.
    kwargs: dict = {"row_factory": dict_row, "autocommit": autocommit, **tls_kwargs}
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
