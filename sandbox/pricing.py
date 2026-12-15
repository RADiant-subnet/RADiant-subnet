"""Locked Modal Sandbox GPU/CPU/RAM pricing for deterministic round cost accounting.

Cost is computed from the host-requested Modal Sandbox hardware tier
(GPU + physical CPU cores + RAM in GiB), matching actual Modal Sandbox billing
(which applies a 3x multiplier to CPU and memory rates relative to regular
Modal Functions) and preventing sandbox code from spoofing a cheaper tier.
The sandbox-reported ``observed_gpu`` is normalized and recorded for reporting only.
Rates are locked in code (verified via ``modal billing rates --json``) so every
rerun and independent audit reproduces the exact same cost score.
"""

from __future__ import annotations

import copy
import re
from typing import Any

# Locked Modal list prices (USD per second) per GPU tier (`modal billing rates --json`, verified Dec 2026).
LOCKED_GPU_USD_PER_S: dict[str, float] = {
    "T4": 0.000150,
    "L4": 0.000206,
    "A10G": 0.000275,
    "L40S": 0.000553,
    "A100-40GB": 0.000608,
    "A100-80GB": 0.000747,
    "H100": 0.001192,
    "H200": 0.001386,
    "B200": 0.002081,
}

# Modal Sandbox CPU and memory rates include Modal's 3x Sandbox multiplier
# (`modal billing rates --json`, verified Dec 2026):
#   - Regular Function CPU:  $0.04730/core-hr  -> Sandbox CPU (3x):  $0.141900/core-hr = $0.00003942/core-s
#   - Regular Function RAM:  $0.00800/GiB-hr   -> Sandbox RAM (3x):  $0.024000/GiB-hr  = $0.00000667/GiB-s
SANDBOX_CPU_MEM_MULTIPLIER: float = 3.0
LOCKED_CPU_USD_PER_S: float = 0.00003942
LOCKED_MEMORY_USD_PER_GIB_S: float = 0.00000667

# Append-only versioned pricing schedules. When Modal changes rates in the future,
# add a new version entry and bump CURRENT_PRICING_VERSION without mutating prior
# versions so historical settled rounds remain bit-for-bit auditable forever.
CURRENT_PRICING_VERSION: str = "modal-sandbox-v2"
PRICING_FORMULA: str = (
    "sandbox_wall_s * (gpu_usd_per_s[gpu] "
    "+ cpus * cpu_usd_per_core_s "
    "+ (memory_mib / 1024) * memory_usd_per_gib_s)"
)
PRICING_SCHEDULES: dict[str, dict[str, Any]] = {
    "modal-sandbox-v2": {
        "pricing_version": "modal-sandbox-v2",
        "currency": "USD",
        "verified_at": "2026-12-13",
        "source": "modal billing rates --json",
        "sandbox_cpu_mem_multiplier": SANDBOX_CPU_MEM_MULTIPLIER,
        "cpu_usd_per_core_s": LOCKED_CPU_USD_PER_S,
        "memory_usd_per_gib_s": LOCKED_MEMORY_USD_PER_GIB_S,
        "gpu_usd_per_s": dict(LOCKED_GPU_USD_PER_S),
        "formula": PRICING_FORMULA,
    },
}


def get_pricing_schedule(version: str | None = None) -> dict[str, Any]:
    """Return a deep copy of the named locked pricing schedule (defaults to CURRENT_PRICING_VERSION)."""
    key = version or CURRENT_PRICING_VERSION
    sched = PRICING_SCHEDULES.get(key)
    if sched is None:
        raise ValueError(f"unknown pricing_version: {key!r} (known: {sorted(PRICING_SCHEDULES)})")
    return copy.deepcopy(sched)


def pricing_disclosure() -> dict[str, Any]:
    """Public payload for ``GET /v1/pricing`` disclosing active and historical locked schedules."""
    active = get_pricing_schedule(CURRENT_PRICING_VERSION)
    return {
        **active,
        "schedules": {k: copy.deepcopy(v) for k, v in sorted(PRICING_SCHEDULES.items())},
    }

_GPU_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bB200\b", re.I), "B200"),
    (re.compile(r"\bH200\b", re.I), "H200"),
    (re.compile(r"\bH100\b", re.I), "H100"),
    (re.compile(r"\bA100\b.*80", re.I), "A100-80GB"),
    (re.compile(r"\bA100\b.*40", re.I), "A100-40GB"),
    (re.compile(r"\bA100\b", re.I), "A100-40GB"),
    (re.compile(r"\bL40S\b", re.I), "L40S"),
    (re.compile(r"\bA10G?\b", re.I), "A10G"),
    (re.compile(r"\bL4\b", re.I), "L4"),
    (re.compile(r"\bT4\b", re.I), "T4"),
)


def normalize_observed_gpu(observed_name: str | None, fallback_gpu: str | None) -> str | None:
    """Map a CUDA device string (e.g. 'Tesla T4', 'NVIDIA L40S') to a locked Modal tier, or None for CPU-only."""
    if fallback_gpu is None:
        return None
    if observed_name:
        stripped = observed_name.strip()
        if stripped in LOCKED_GPU_USD_PER_S:
            return stripped
        for pat, tier in _GPU_PATTERNS:
            if pat.search(stripped):
                return tier
    return fallback_gpu


def compute_cost_usd(
    gpu_tier: str | None,
    wall_s: float,
    *,
    cpus: float = 0.0,
    memory_mib: float = 0.0,
    pricing_version: str | None = None,
) -> float:
    """Compute locked USD cost for a round entry from external wall time and host-requested Modal Sandbox resources."""
    if wall_s <= 0:
        return 0.0
    sched = PRICING_SCHEDULES.get(pricing_version or CURRENT_PRICING_VERSION)
    if sched is None:
        raise ValueError(f"unknown pricing_version for locked pricing: {pricing_version!r}")
    if gpu_tier is None:
        gpu_rate = 0.0
    else:
        gpu_rate = sched["gpu_usd_per_s"].get(gpu_tier)
        if gpu_rate is None:
            raise ValueError(f"unknown GPU tier for locked pricing: {gpu_tier!r}")
    mem_gib = max(0.0, float(memory_mib)) / 1024.0
    rate_per_s = (
        float(gpu_rate)
        + max(0.0, float(cpus)) * float(sched["cpu_usd_per_core_s"])
        + mem_gib * float(sched["memory_usd_per_gib_s"])
    )
    return round(wall_s * rate_per_s, 8)
