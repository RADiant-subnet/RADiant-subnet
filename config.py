"""Environment-driven settings, in one place.

Every service reads its settings here. Values come from the process
environment (docker-compose passes each service only the variables it
needs), so nothing reads a .env file directly. ``settings()`` is re-read on
each call in tests via ``Settings.from_env(env)``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Mapping


def _int(env: Mapping[str, str], key: str, default: int) -> int:
    raw = env.get(key, "").strip()
    try:
        return int(raw) if raw else default
    except ValueError:
        raise ValueError(f"{key} must be an integer, got {raw!r}") from None


def _bool(env: Mapping[str, str], key: str, default: bool) -> bool:
    raw = env.get(key, "").strip().lower()
    if not raw:
        return default
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"{key} must be a boolean (0/1/true/false), got {raw!r}")


def _allowed_hosts(env: Mapping[str, str], key: str) -> tuple[str, ...]:
    raw = env.get(key, "")
    out: list[str] = []
    for entry in raw.split(","):
        raw_item = entry.strip().lower()
        if not raw_item:
            continue
        item = raw_item.rstrip(".")
        if not item or item in ("*", ".") or "*" in item or "/" in item or ":" in item:
            raise ValueError(
                f"invalid {key} entry {entry!r}; "
                "use exact host or leading-dot suffix (e.g. '.blob.core.windows.net')"
            )
        if item not in out:
            out.append(item)
    return tuple(out)


@dataclass(frozen=True)
class Settings:
    # chain. Fees are paid in the TAO of this network: testTAO on "test".
    network: str
    netuid: int
    # Postgres
    database_url: str
    readonly_role: str
    readonly_password: str
    api_db_role: str
    api_db_password: str
    watcher_db_role: str
    watcher_db_password: str
    worker_db_role: str
    worker_db_password: str
    round_worker_db_role: str
    round_worker_db_password: str
    weights_db_role: str
    weights_db_password: str
    # solution-zip bucket: MinIO locally, or Hippius / Backblaze by endpoint URL
    s3_endpoint_url: str
    s3_region: str
    s3_bucket: str
    s3_access_key: str
    s3_secret_key: str
    s3_prefix: str
    # Endpoint written into presigned URLs: what miners can reach. For a
    # local MinIO that is the host-published address, not the compose name.
    s3_presign_endpoint_url: str
    upload_auth_ttl_s: int
    presign_expires_s: int
    uploads_per_hotkey_per_hour: int
    # chain intake (R3)
    poll_interval_s: int
    fee_exempt_hotkeys: frozenset[str]
    max_payment_age_blocks: int
    # DataHive (R5)
    datahive_api_base: str
    datahive_api_key: str
    datahive_api_mode: str
    datahive_demo_api_base: str
    datahive_demo_api_key: str
    datahive_fetch_concurrency: int
    validator_egress_ip: str
    audit_hmac_secret: str
    shuffle_secret: str
    max_rounds_per_24h: int
    # gate worker (R4)
    sandbox_gpu_wait_s: int
    infra_retry_after_s: int
    infra_failed_retention_s: int
    worker_scratch: str
    modal_environment: str
    # Hugging Face pins (R4; worker only)
    hf_pin_org: str
    hf_pin_token: str
    # Emissions & weights (R7; weights service only)
    burn_uid: int
    burn_hotkey: str
    weights_interval_blocks: int
    validator_wallet_name: str
    validator_wallet_hotkey: str
    # API
    api_host: str
    api_port: int
    api_rate_limit_read_per_min: int = 600
    api_rate_limit_write_per_min: int = 30
    api_cache_enabled: bool = True
    api_cache_max_entries: int = 1024
    api_cache_max_bytes: int = 64 * 1024 * 1024
    api_cache_max_entry_bytes: int = 4 * 1024 * 1024
    api_cache_ttl_detail_s: int = 5
    api_cache_ttl_live_s: int = 10
    api_cache_ttl_short_s: int = 30
    api_cache_ttl_settled_s: int = 300
    datahive_max_rpm: int = 0
    datahive_allowed_blob_hosts: tuple[str, ...] = ()
    max_modal_builds_parallel: int = 5

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "Settings":
        e = os.environ if env is None else env
        s = cls(
            network=e.get("RADIANT_NETWORK", "test"),
            netuid=_int(e, "RADIANT_NETUID", 706 if e.get("RADIANT_NETWORK", "test") == "test" else 0),
            database_url=e.get("RADIANT_DATABASE_URL", ""),
            readonly_role=e.get("RADIANT_DB_READONLY_ROLE", "radiant_readonly"),
            readonly_password=e.get("RADIANT_DB_READONLY_PASSWORD", ""),
            api_db_role=e.get("RADIANT_DB_API_ROLE", "radiant_api"),
            api_db_password=e.get("RADIANT_DB_API_PASSWORD", ""),
            watcher_db_role=e.get("RADIANT_DB_WATCHER_ROLE", "radiant_watcher"),
            watcher_db_password=e.get("RADIANT_DB_WATCHER_PASSWORD", ""),
            worker_db_role=e.get("RADIANT_DB_WORKER_ROLE", "radiant_worker"),
            worker_db_password=e.get("RADIANT_DB_WORKER_PASSWORD", ""),
            round_worker_db_role=e.get("RADIANT_DB_ROUND_WORKER_ROLE", "radiant_round_worker"),
            round_worker_db_password=e.get("RADIANT_DB_ROUND_WORKER_PASSWORD", ""),
            weights_db_role=e.get("RADIANT_DB_WEIGHTS_ROLE", "radiant_weights"),
            weights_db_password=e.get("RADIANT_DB_WEIGHTS_PASSWORD", ""),
            s3_endpoint_url=e.get("RADIANT_S3_ENDPOINT_URL", ""),
            s3_region=e.get("RADIANT_S3_REGION", "us-east-1"),
            s3_bucket=e.get("RADIANT_S3_BUCKET", "radiant-solutions"),
            s3_access_key=e.get("RADIANT_S3_ACCESS_KEY", ""),
            s3_secret_key=e.get("RADIANT_S3_SECRET_KEY", ""),
            s3_prefix=e.get("RADIANT_S3_PREFIX", "radiant").strip("/"),
            s3_presign_endpoint_url=e.get("RADIANT_S3_PRESIGN_ENDPOINT_URL", "") or e.get("RADIANT_S3_ENDPOINT_URL", ""),
            upload_auth_ttl_s=_int(e, "RADIANT_UPLOAD_AUTH_TTL_S", 300),
            presign_expires_s=_int(e, "RADIANT_PRESIGN_EXPIRES_S", 600),
            uploads_per_hotkey_per_hour=_int(e, "RADIANT_UPLOADS_PER_HOTKEY_PER_HOUR", 10),
            poll_interval_s=_int(e, "RADIANT_POLL_INTERVAL_S", 30),
            fee_exempt_hotkeys=frozenset(h.strip() for h in e.get("RADIANT_FEE_EXEMPT_HOTKEYS", "").split(",")
                                         if h.strip()),
            max_payment_age_blocks=_int(e, "RADIANT_MAX_PAYMENT_AGE_BLOCKS", 7200),
            datahive_api_base=e.get("DATAHIVE_API_BASE", ""),
            datahive_api_key=e.get("DATAHIVE_API_KEY", ""),
            datahive_api_mode=e.get("DATAHIVE_API_MODE", "spec").strip().lower() or "spec",
            datahive_demo_api_base=e.get("DATAHIVE_DEMO_API_BASE", "https://demo-radiology-api-12345.azurewebsites.net/api"),
            datahive_demo_api_key=e.get("DATAHIVE_DEMO_API_KEY", ""),
            datahive_fetch_concurrency=_int(e, "DATAHIVE_FETCH_CONCURRENCY", 8),
            datahive_max_rpm=_int(e, "DATAHIVE_MAX_RPM", 0),
            datahive_allowed_blob_hosts=_allowed_hosts(e, "DATAHIVE_ALLOWED_BLOB_HOSTS"),
            validator_egress_ip=e.get("RADIANT_VALIDATOR_EGRESS_IP", "").strip(),
            audit_hmac_secret=e.get("RADIANT_AUDIT_HMAC_SECRET", ""),
            shuffle_secret=e.get("RADIANT_SHUFFLE_SECRET", ""),
            max_rounds_per_24h=_int(e, "MAX_ROUNDS_PER_24H", 1),
            sandbox_gpu_wait_s=_int(e, "SANDBOX_GPU_WAIT_S", 900),
            infra_retry_after_s=_int(e, "RADIANT_INFRA_RETRY_AFTER_S", 900),
            infra_failed_retention_s=_int(e, "RADIANT_INFRA_FAILED_RETENTION_S", 7 * 86400),
            worker_scratch=e.get("RADIANT_WORKER_SCRATCH", "/tmp/radiant-worker"),
            modal_environment=e.get("RADIANT_MODAL_ENVIRONMENT", ""),
            max_modal_builds_parallel=_int(e, "RADIANT_MAX_MODAL_BUILDS_PARALLEL", 5),
            hf_pin_org=e.get("HF_PIN_ORG", ""),
            hf_pin_token=e.get("HF_PIN_TOKEN", ""),
            burn_uid=_int(e, "RADIANT_BURN_UID", 0),
            burn_hotkey=e.get("RADIANT_BURN_HOTKEY", "").strip(),
            weights_interval_blocks=_int(e, "RADIANT_WEIGHTS_INTERVAL_BLOCKS", 360),
            validator_wallet_name=e.get("RADIANT_VALIDATOR_WALLET", ""),
            validator_wallet_hotkey=e.get("RADIANT_VALIDATOR_HOTKEY", ""),
            api_host=e.get("RADIANT_API_HOST", "0.0.0.0"),
            api_port=_int(e, "RADIANT_API_PORT", 8000),
            api_rate_limit_read_per_min=_int(e, "RADIANT_API_RATE_LIMIT_READ_PER_MIN", 600),
            api_rate_limit_write_per_min=_int(e, "RADIANT_API_RATE_LIMIT_WRITE_PER_MIN", 30),
            api_cache_enabled=_bool(e, "RADIANT_API_CACHE_ENABLED", True),
            api_cache_max_entries=_int(e, "RADIANT_API_CACHE_MAX_ENTRIES", 1024),
            api_cache_max_bytes=_int(e, "RADIANT_API_CACHE_MAX_BYTES", 64 * 1024 * 1024),
            api_cache_max_entry_bytes=_int(e, "RADIANT_API_CACHE_MAX_ENTRY_BYTES", 4 * 1024 * 1024),
            api_cache_ttl_detail_s=_int(e, "RADIANT_API_CACHE_TTL_DETAIL_S", 5),
            api_cache_ttl_live_s=_int(e, "RADIANT_API_CACHE_TTL_LIVE_S", 10),
            api_cache_ttl_short_s=_int(e, "RADIANT_API_CACHE_TTL_SHORT_S", 30),
            api_cache_ttl_settled_s=_int(e, "RADIANT_API_CACHE_TTL_SETTLED_S", 300),
        )
        if s.network not in ("local", "test", "finney"):
            raise ValueError("RADIANT_NETWORK must be local, test or finney")
        if s.network != "local" and s.netuid <= 0:
            raise ValueError("RADIANT_NETUID must be set for test and finney (testnet RADiant is 706)")
        if s.max_rounds_per_24h < 1:
            raise ValueError("MAX_ROUNDS_PER_24H must be at least 1")
        if s.datahive_api_mode not in ("spec", "demo"):
            raise ValueError("DATAHIVE_API_MODE must be 'spec' or 'demo'")
        if s.datahive_fetch_concurrency < 1:
            raise ValueError("DATAHIVE_FETCH_CONCURRENCY must be at least 1")
        if s.datahive_max_rpm < 0:
            raise ValueError("DATAHIVE_MAX_RPM must be non-negative")
        if s.max_payment_age_blocks < 0:
            raise ValueError("RADIANT_MAX_PAYMENT_AGE_BLOCKS must be non-negative")
        if s.infra_failed_retention_s < 0:
            raise ValueError("RADIANT_INFRA_FAILED_RETENTION_S must be non-negative")
        if s.max_modal_builds_parallel < 1:
            raise ValueError("RADIANT_MAX_MODAL_BUILDS_PARALLEL must be at least 1")
        if s.api_rate_limit_read_per_min < 0 or s.api_rate_limit_write_per_min < 0:
            raise ValueError("RADIANT_API_RATE_LIMIT_* must be non-negative")
        if s.api_cache_max_entries < 1 or s.api_cache_max_bytes < 1 or s.api_cache_max_entry_bytes < 1:
            raise ValueError("RADIANT_API_CACHE_MAX_* must be at least 1")
        if any(
            t < 0
            for t in (
                s.api_cache_ttl_detail_s,
                s.api_cache_ttl_live_s,
                s.api_cache_ttl_short_s,
                s.api_cache_ttl_settled_s,
            )
        ):
            raise ValueError("RADIANT_API_CACHE_TTL_* must be non-negative")
        return s

    def require_database(self) -> str:
        if not self.database_url:
            raise RuntimeError("RADIANT_DATABASE_URL is not set")
        return self.database_url


def settings() -> Settings:
    return Settings.from_env()
