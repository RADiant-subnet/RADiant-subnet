"""Relative speed, relative cost, and weighted composite round scoring (R6).

    S_i = min_j t_j / t_i
    C_i = min_j c_j / c_i
    score_i = w_q * Q_i + w_s * S_i + w_c * C_i

Surviving entries (status == 'scored') set the round's fastest time and lowest cost.
Failed entries (sandbox crash / timeout / bad output) score 0.0 across Q, S, C, and
final_score, and never distort min(t) or min(c) for surviving entries.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence


@dataclass(frozen=True)
class EntryMetrics:
    submission_id: int
    role: str  # 'leader' | 'challenger'
    status: str  # 'scored' | 'failed' | 'infra_failed'
    quality: float
    eval_s: float  # validator-measured total external sandbox wall time (started -> exit)
    cost_usd: float
    commit_block: int = 0


@dataclass(frozen=True)
class ScoredEntry:
    submission_id: int
    role: str
    status: str
    quality: float
    speed: float
    cost: float
    final_score: float


def score_round_entries(
    entries: Sequence[EntryMetrics],
    scoring_rule: Mapping[str, object],
) -> dict[int, ScoredEntry]:
    """Compute relative speed, relative cost, and composite final_score for every entry."""
    weights = scoring_rule["weights"]  # type: ignore[index]
    wq = float(weights["quality"])  # type: ignore[index]
    ws = float(weights["speed"])  # type: ignore[index]
    wc = float(weights["cost"])  # type: ignore[index]

    survivors = [e for e in entries if e.status == "scored"]
    pos_times = [e.eval_s for e in survivors if e.eval_s > 0]
    pos_costs = [e.cost_usd for e in survivors if e.cost_usd > 0]
    min_t = min(pos_times) if pos_times else None
    min_c = min(pos_costs) if pos_costs else None

    out: dict[int, ScoredEntry] = {}
    for e in entries:
        if e.status != "scored":
            out[e.submission_id] = ScoredEntry(
                submission_id=e.submission_id,
                role=e.role,
                status=e.status,
                quality=0.0,
                speed=0.0,
                cost=0.0,
                final_score=0.0,
            )
            continue

        s_val = (min_t / e.eval_s) if (min_t is not None and e.eval_s > 0) else 1.0
        c_val = (min_c / e.cost_usd) if (min_c is not None and e.cost_usd > 0) else 1.0
        q_val = max(0.0, min(1.0, float(e.quality)))
        s_val = max(0.0, min(1.0, float(s_val)))
        c_val = max(0.0, min(1.0, float(c_val)))
        final = wq * q_val + ws * s_val + wc * c_val
        out[e.submission_id] = ScoredEntry(
            submission_id=e.submission_id,
            role=e.role,
            status=e.status,
            quality=round(q_val, 6),
            speed=round(s_val, 6),
            cost=round(c_val, 6),
            final_score=round(final, 6),
        )
    return out
