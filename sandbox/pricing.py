"""Locked Modal GPU/CPU pricing for deterministic round cost accounting.

Cost is computed from the host-requested Modal GPU tier (matching actual Modal
billing and preventing sandbox code from spoofing a cheaper GPU tier). The
sandbox-reported ``observed_gpu`` is normalized and recorded for reporting only.
Rates are locked in code so every rerun reproduces the exact same cost score.
"""

from __future__ import annotations

import re

# Locked Modal list prices (USD per second) per GPU tier (https://modal.com/pricing, verified Dec 2026).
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

# Locked Modal CPU rate (USD per physical-core-second, https://modal.com/pricing).
LOCKED_CPU_USD_PER_S: float = 0.0000131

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


def compute_cost_usd(gpu_tier: str, wall_s: float, *, cpus: float = 0.0) -> float:
    """Compute locked USD cost for a round entry from external wall time and host-requested GPU tier."""
    if wall_s <= 0:
        return 0.0
    gpu_rate = LOCKED_GPU_USD_PER_S.get(gpu_tier)
    if gpu_rate is None:
        raise ValueError(f"unknown GPU tier for locked pricing: {gpu_tier!r}")
    return round(wall_s * (gpu_rate + max(0.0, float(cpus)) * LOCKED_CPU_USD_PER_S), 8)
