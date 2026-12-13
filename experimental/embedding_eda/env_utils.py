"""Recycle the owner validator's `.env` file safely and enforce staging-only guards."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping
from urllib.parse import urlsplit

_NON_PROD_HOST_TOKENS = frozenset({"staging", "stage", "stg", "demo", "localhost", "dev", "test", "127.0.0.1"})


def parse_dotenv(path: Path) -> dict[str, str]:
    """Parse a standard shell-compatible `.env` file without extra dependencies."""
    out: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export ") and "=" in line:
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        if not key:
            continue
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        else:
            # Strip trailing inline comments when unquoted (`KEY=val  # comment`).
            hash_idx = val.find(" #")
            if hash_idx != -1:
                val = val[:hash_idx].rstrip()
        out[key] = val
    return out


def load_env_file(path: Path, *, override: bool = False) -> dict[str, str]:
    """Load key/value pairs from ``path`` into ``os.environ`` (recycling validator `.env`)."""
    if not path.is_file():
        raise FileNotFoundError(f".env file not found: {path}")
    parsed = parse_dotenv(path)
    loaded: dict[str, str] = {}
    for k, v in parsed.items():
        if override or not os.environ.get(k):
            os.environ[k] = v
            loaded[k] = v
    return loaded


def is_staging_or_local_url(url: str) -> bool:
    """True when ``url`` points to a staging, demo, dev, test, or loopback host."""
    host = (urlsplit(url).hostname or "").lower()
    if not host:
        return False
    if host in ("localhost", "127.0.0.1", "::1"):
        return True
    tokens = {tok for part in host.split(".") for tok in part.split("-") if tok}
    return bool(tokens & _NON_PROD_HOST_TOKENS)


def assert_staging_url(url: str, *, allow_non_staging: bool = False) -> None:
    """Guard against accidentally burning production DataHive quota during EDA."""
    if allow_non_staging:
        return
    if not is_staging_or_local_url(url):
        raise RuntimeError(
            f"Refusing to run experimental 3,000-study EDA against non-staging DataHive host {url!r}. "
            "Point DATAHIVE_API_BASE at staging (e.g. *-stg*), or pass --allow-non-staging explicitly."
        )


@dataclass(frozen=True)
class EdaRuntimeConfig:
    datahive_api_base: str
    datahive_api_key: str
    datahive_api_mode: str
    datahive_concurrency: int
    datahive_max_rpm: int
    modal_token_id: str
    modal_token_secret: str
    modal_environment: str
    hf_token: str
    chexzero_checkpoint: str
    mavl_checkpoint: str
    medgemma2_model: str

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "EdaRuntimeConfig":
        e = os.environ if env is None else env

        def _int(key: str, default: int) -> int:
            raw = e.get(key, "").strip()
            return int(raw) if raw else default

        return cls(
            datahive_api_base=e.get("DATAHIVE_API_BASE", "").strip(),
            datahive_api_key=e.get("DATAHIVE_API_KEY", "").strip(),
            datahive_api_mode=(e.get("DATAHIVE_API_MODE", "spec").strip().lower() or "spec"),
            datahive_concurrency=max(1, _int("DATAHIVE_FETCH_CONCURRENCY", 8)),
            datahive_max_rpm=max(0, _int("DATAHIVE_MAX_RPM", 0)),
            modal_token_id=e.get("MODAL_TOKEN_ID", "").strip(),
            modal_token_secret=e.get("MODAL_TOKEN_SECRET", "").strip(),
            modal_environment=e.get("RADIANT_MODAL_ENVIRONMENT", "").strip(),
            # Recycle HF_TOKEN or validator's HF_PIN_TOKEN for optional gated HF models (e.g. MedSigLIP, MedGemma 2).
            hf_token=(e.get("HF_TOKEN", "").strip() or e.get("HF_PIN_TOKEN", "").strip()),
            chexzero_checkpoint=e.get("EDA_CHEXZERO_CHECKPOINT", "").strip(),
            mavl_checkpoint=e.get("EDA_MAVL_CHECKPOINT", "").strip(),
            medgemma2_model=e.get("EDA_MEDGEMMA2_MODEL", "").strip(),
        )
