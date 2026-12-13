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

import re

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


def normalize_observed_gpu(observed_name: str | None, fallback_gpu: str) -> str:
    """Map a CUDA device string (e.g. 'Tesla T4', 'NVIDIA L40S') to a locked Modal tier."""
    if observed_name:
        stripped = observed_name.strip()
        if stripped in LOCKED_GPU_USD_PER_S:
            return stripped
        for pat, tier in _GPU_PATTERNS:
            if pat.search(stripped):
                return tier
    return fallback_gpu


def compute_cost_usd(
    gpu_tier: str,
    wall_s: float,
    *,
    cpus: float = 0.0,
    memory_mib: float = 0.0,
) -> float:
    """Compute locked USD cost for a round entry from external wall time and host-requested Modal Sandbox resources."""
    if wall_s <= 0:
        return 0.0
    gpu_rate = LOCKED_GPU_USD_PER_S.get(gpu_tier)
    if gpu_rate is None:
        raise ValueError(f"unknown GPU tier for locked pricing: {gpu_tier!r}")
    mem_gib = max(0.0, float(memory_mib)) / 1024.0
    rate_per_s = (
        gpu_rate
        + max(0.0, float(cpus)) * LOCKED_CPU_USD_PER_S
        + mem_gib * LOCKED_MEMORY_USD_PER_GIB_S
    )
    return round(wall_s * rate_per_s, 8)
