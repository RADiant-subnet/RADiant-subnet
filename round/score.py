"""Relative speed, relative cost, and weighted composite round scoring (R6).

    v1 (``weighted_quality_speed_cost_v1``):
        S_i = min_j t_j / t_i
        C_i = min_j c_j / c_i
        score_i = w_q * Q_i + w_s * S_i + w_c * C_i

    v2 (``weighted_quality_speed_cost_v2``):
        Anchor pool for ``min_t`` / ``min_c``: survivors with ``Q_j >= min_crown_quality``
        (falling back to all survivors if none qualify). Individual ``S_i`` and ``C_i``
        are clamped to ``[0, 1]``.
        score_i = w_q * Q_i + Q_i * (w_s * S_i + w_c * C_i)

Surviving entries (status == 'scored') set the round's fastest time and lowest cost
(subject to the ``v2`` quality anchor gate). Failed entries (sandbox crash / timeout /
bad output) score 0.0 across Q, S, C, and final_score, and never distort min(t) or min(c)
for surviving entries.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class EntryMetrics:
    submission_id: int
    role: str  # 'leader' | 'challenger'
    status: str  # 'scored' | 'failed' | 'score_drift' | 'infra_failed'
    quality: float
    eval_s: float  # validator-measured total external sandbox wall time (started -> exit)
    cost_usd: float
    commit_block: int = 0
    mean_auroc: float | None = None
    label_aurocs: Mapping[str, float] | None = None
    label_qualities: Mapping[str, float] | None = None


@dataclass(frozen=True)
class ScoredEntry:
    submission_id: int
    role: str
    status: str
    quality: float
    speed: float
    cost: float
    final_score: float


SUPPORTED_SCORING_RULES: frozenset[str] = frozenset({
    "weighted_quality_speed_cost_v1",
    "weighted_quality_speed_cost_v2",
})
SUPPORTED_METRIC_AGGREGATIONS: frozenset[str] = frozenset({
    "arithmetic",
    "geometric",
})
SUPPORTED_LABEL_AGGREGATIONS: frozenset[str] = frozenset({
    "arithmetic",
    "geometric",
})
SUPPORTED_EFFICIENCY_SCALINGS: frozenset[str] = frozenset({
    "linear",
    "log_ratio",
})


def ensure_supported_scoring_rule(scoring_rule: Mapping[str, object]) -> str:
    """Return the validated ``scoring_rule['name']`` or raise ``ValueError`` if unsupported."""
    rule_name = str(scoring_rule.get("name") or "weighted_quality_speed_cost_v1")
    if rule_name not in SUPPORTED_SCORING_RULES:
        raise ValueError(f"unsupported scoring rule: {rule_name!r}")
    metric_agg = str(scoring_rule.get("metric_aggregation") or "arithmetic")
    if metric_agg not in SUPPORTED_METRIC_AGGREGATIONS:
        raise ValueError(f"unsupported metric_aggregation: {metric_agg!r}")
    label_agg = str(scoring_rule.get("label_aggregation") or "arithmetic")
    if label_agg not in SUPPORTED_LABEL_AGGREGATIONS:
        raise ValueError(f"unsupported label_aggregation: {label_agg!r}")
    eff_scaling = str(scoring_rule.get("efficiency_scaling") or "linear")
    if eff_scaling not in SUPPORTED_EFFICIENCY_SCALINGS:
        raise ValueError(f"unsupported efficiency_scaling: {eff_scaling!r}")
    return rule_name


def _efficiency_score(value: float, anchor: float | None, scaling: str) -> float:
    """Map an entry's time or cost relative to ``anchor`` into ``[0, 1]``."""
    if anchor is None or value <= 0.0 or anchor <= 0.0:
        return 1.0
    if scaling == "log_ratio":
        ratio = value / anchor
        if ratio <= 1.0:
            return 1.0
        return max(0.0, min(1.0, 1.0 / (1.0 + math.log(ratio))))
    return max(0.0, min(1.0, anchor / value))


def min_crown_quality_for(scoring_rule: Mapping[str, object]) -> float:
    """Return the manifest-pinned crown/anchor quality floor (``0.0`` for ``v1``)."""
    rule_name = ensure_supported_scoring_rule(scoring_rule)
    if rule_name != "weighted_quality_speed_cost_v2":
        return 0.0
    raw = scoring_rule.get("min_crown_quality", 0.0)
    return max(0.0, float(raw))  # type: ignore[arg-type]


def min_overtake_pauroc_gain_for(scoring_rule: Mapping[str, object]) -> float:
    """Return the manifest-pinned minimum mean AUROC/pAUROC gain required to overtake a surviving leader."""
    ensure_supported_scoring_rule(scoring_rule)
    raw = scoring_rule.get("min_overtake_pauroc_gain", 0.0)
    if raw is None:
        return 0.0
    return max(0.0, float(raw))  # type: ignore[arg-type]


def min_overtake_error_reduction_for(scoring_rule: Mapping[str, object]) -> float | None:
    """Return the manifest-pinned Path-1 relative error-reduction cap ``(0, 1]``, or ``None`` when unset."""
    ensure_supported_scoring_rule(scoring_rule)
    raw = scoring_rule.get("min_overtake_error_reduction")
    if raw is None:
        return None
    val = float(raw)  # type: ignore[arg-type]
    if val <= 0.0:
        return None
    return min(1.0, val)


def clinical_overtake_quality_only_for(scoring_rule: Mapping[str, object]) -> bool:
    """Return whether Path-1 clinical overtakes clear on ``challenger.Q > leader.Q`` without ``overtake_epsilon``."""
    rule_name = ensure_supported_scoring_rule(scoring_rule)
    if rule_name != "weighted_quality_speed_cost_v2":
        return False
    return bool(scoring_rule.get("clinical_overtake_quality_only", False))


def require_non_regressing_quality_for(scoring_rule: Mapping[str, object]) -> bool:
    """Return whether Path-1 overtakes require ``challenger.quality >= leader.quality`` on ``v2``."""
    rule_name = ensure_supported_scoring_rule(scoring_rule)
    if rule_name != "weighted_quality_speed_cost_v2":
        return False
    return bool(scoring_rule.get("require_non_regressing_quality", False))


def anchor_quality_margin_for(scoring_rule: Mapping[str, object]) -> float | None:
    """Return the manifest-pinned dynamic anchor quality margin (``None`` when unset or ``v1``)."""
    rule_name = ensure_supported_scoring_rule(scoring_rule)
    if rule_name != "weighted_quality_speed_cost_v2":
        return None
    raw = scoring_rule.get("anchor_quality_margin")
    if raw is None:
        return None
    return max(0.0, min(1.0, float(raw)))  # type: ignore[arg-type]


def efficiency_overtake_for(scoring_rule: Mapping[str, object]) -> dict[str, float] | None:
    """Return Path-2 efficiency-overtake thresholds when configured on ``v2``, else ``None``."""
    rule_name = ensure_supported_scoring_rule(scoring_rule)
    if rule_name != "weighted_quality_speed_cost_v2":
        return None
    raw = scoring_rule.get("efficiency_overtake")
    if not isinstance(raw, Mapping):
        return None
    out = {
        "min_speedup_ratio": float(raw["min_speedup_ratio"]),  # type: ignore[arg-type]
        "min_cost_reduction_ratio": float(raw["min_cost_reduction_ratio"]),  # type: ignore[arg-type]
        "max_quality_drop": max(0.0, float(raw.get("max_quality_drop", 0.0))),  # type: ignore[arg-type]
        "max_pauroc_drop": max(0.0, float(raw.get("max_pauroc_drop", 0.0))),  # type: ignore[arg-type]
    }
    raw_lbl_q = raw.get("max_label_q_drop")
    if raw_lbl_q is not None:
        out["max_label_q_drop"] = max(0.0, float(raw_lbl_q))  # type: ignore[arg-type]
    raw_lbl_auc = raw.get("max_label_pauroc_drop")
    if raw_lbl_auc is not None:
        out["max_label_pauroc_drop"] = max(0.0, float(raw_lbl_auc))  # type: ignore[arg-type]
    return out


def eligible_label_aurocs(
    per_label_metrics: Mapping[str, Mapping[str, object]] | None,
) -> dict[str, float] | None:
    """Extract included per-label AUROC/pAUROC values from ``per_label_metrics``."""
    if not per_label_metrics:
        return None
    out: dict[str, float] = {}
    for label, entry in per_label_metrics.items():
        if not isinstance(entry, Mapping) or not entry.get("included"):
            continue
        raw_val = entry.get("auroc")
        if raw_val is None and entry.get("metric") == "auroc":
            raw_val = entry.get("raw_metric")
        if raw_val is None or isinstance(raw_val, bool):
            continue
        fv = float(raw_val)  # type: ignore[arg-type]
        if math.isfinite(fv):
            out[str(label)] = fv
    return out or None


def eligible_label_qualities(
    per_label_metrics: Mapping[str, Mapping[str, object]] | None,
) -> dict[str, float] | None:
    """Extract included per-label quality ``q`` values from ``per_label_metrics``."""
    if not per_label_metrics:
        return None
    out: dict[str, float] = {}
    for label, entry in per_label_metrics.items():
        if not isinstance(entry, Mapping) or not entry.get("included"):
            continue
        raw_val = entry.get("q")
        if raw_val is None:
            raw_val = entry.get("quality")
        if raw_val is None or isinstance(raw_val, bool):
            continue
        fv = float(raw_val)  # type: ignore[arg-type]
        if math.isfinite(fv):
            out[str(label)] = fv
    return out or None


def mean_eligible_auroc(per_label_metrics: Mapping[str, Mapping[str, object]] | None) -> float | None:
    """Compute label-weighted mean AUROC/pAUROC across included labels from ``per_label_metrics``."""
    if not per_label_metrics:
        return None
    w_sum = 0.0
    v_sum = 0.0
    for entry in per_label_metrics.values():
        if not isinstance(entry, Mapping) or not entry.get("included"):
            continue
        raw_val = entry.get("auroc")
        if raw_val is None and entry.get("metric") == "auroc":
            raw_val = entry.get("raw_metric")
        if raw_val is None or isinstance(raw_val, bool):
            continue
        w_raw = entry.get("weight", 1.0)
        w = float(w_raw) if (w_raw is not None and not isinstance(w_raw, bool)) else 1.0
        if w <= 0.0:
            continue
        v_sum += w * float(raw_val)  # type: ignore[arg-type]
        w_sum += w
    if w_sum <= 0.0:
        return None
    return v_sum / w_sum


def overtake_path_for(
    candidate: EntryMetrics,
    leader: EntryMetrics,
    *,
    leader_quality: float,
    candidate_quality: float,
    min_overtake_pauroc_gain: float = 0.0,
    min_overtake_error_reduction: float | None = None,
    clinical_overtake_quality_only: bool = False,
    require_non_regressing_quality: bool = False,
    efficiency_overtake: Mapping[str, Any] | None = None,
) -> str | None:
    """Return which overtake path ``candidate`` clears against a scored ``leader``:

    - ``"clinical"``: Path 1 (Clinical Upgrade — strictly higher quality when
      ``clinical_overtake_quality_only`` is enabled with ``min_overtake_pauroc_gain > 0``,
      otherwise non-regressing quality, and ``delta_auroc > 0`` meeting
      ``effective_pauroc_gain``, where ``effective_pauroc_gain`` is
      ``min_overtake_pauroc_gain`` optionally capped by
      ``min_overtake_error_reduction * (1 - leader.mean_auroc)`` so near-ceiling
      leaders remain overtakable).
    - ``"efficiency"``: Path 2 (Quantization / Inference Efficiency Upgrade).
    - ``None``: Fails overtake clinical/efficiency guards.

    When neither ``min_overtake_pauroc_gain > 0`` nor ``require_non_regressing_quality``
    is configured, every scored candidate passes under ``"clinical"``.
    """
    min_pauroc_gain = max(0.0, float(min_overtake_pauroc_gain))
    enforce_pauroc_gain = min_pauroc_gain > 0.0
    enforce_non_regressing_q = bool(require_non_regressing_quality)
    if not (enforce_pauroc_gain or enforce_non_regressing_q):
        return "clinical"

    delta_auroc: float | None = (
        (candidate.mean_auroc - leader.mean_auroc)
        if (candidate.mean_auroc is not None and leader.mean_auroc is not None)
        else None
    )

    effective_pauroc_gain = min_pauroc_gain
    if (
        enforce_pauroc_gain
        and min_overtake_error_reduction is not None
        and leader.mean_auroc is not None
    ):
        err_red = max(0.0, min(1.0, float(min_overtake_error_reduction)))
        if err_red > 0.0:
            headroom = max(0.0, 1.0 - float(leader.mean_auroc))
            effective_pauroc_gain = min(min_pauroc_gain, err_red * headroom)

    # Path 1: Clinical Upgrade (fail-closed if mean_auroc is missing when required).
    # When clinical_overtake_quality_only is enabled, require strict Q > leader.Q here so
    # an equal-Q candidate falls through to Path 2 eligibility (and cannot poison anchor_pool).
    clinical_q_only = bool(clinical_overtake_quality_only) and enforce_pauroc_gain
    if clinical_q_only:
        q_ok = candidate_quality > leader_quality + 1e-9
    else:
        q_ok = (not enforce_non_regressing_q) or (candidate_quality >= leader_quality - 1e-9)
    pauroc_ok = (not enforce_pauroc_gain) or (
        delta_auroc is not None
        and delta_auroc > 0.0
        and delta_auroc >= (effective_pauroc_gain - 1e-9)
    )
    if q_ok and pauroc_ok:
        return "clinical"

    # Path 2: Quantization / Inference Efficiency Upgrade (when configured).
    if efficiency_overtake is not None:
        min_speedup = float(efficiency_overtake["min_speedup_ratio"])
        min_cost_red = float(efficiency_overtake["min_cost_reduction_ratio"])
        max_q_drop = max(0.0, float(efficiency_overtake.get("max_quality_drop", 0.0)))
        max_pauroc_drop = max(0.0, float(efficiency_overtake.get("max_pauroc_drop", 0.0)))
        raw_max_lbl_q_drop = efficiency_overtake.get("max_label_q_drop")
        raw_max_lbl_pauroc_drop = efficiency_overtake.get("max_label_pauroc_drop")
        has_any_auroc = (
            enforce_pauroc_gain
            or leader.mean_auroc is not None
            or candidate.mean_auroc is not None
        )
        eff_q_ok = candidate_quality >= leader_quality - max_q_drop - 1e-9
        eff_pauroc_ok = (delta_auroc is None and not has_any_auroc) or (
            delta_auroc is not None and delta_auroc >= -max_pauroc_drop - 1e-9
        )
        eff_lbl_q_ok = True
        if raw_max_lbl_q_drop is not None:
            max_lbl_q_drop = max(0.0, float(raw_max_lbl_q_drop))
            l_qs = leader.label_qualities
            c_qs = candidate.label_qualities
            if not l_qs or not c_qs:
                eff_lbl_q_ok = False
            else:
                eff_lbl_q_ok = all(
                    lbl in c_qs and float(c_qs[lbl]) >= float(l_q) - max_lbl_q_drop - 1e-9
                    for lbl, l_q in l_qs.items()
                )
        eff_lbl_pauroc_ok = True
        if raw_max_lbl_pauroc_drop is not None:
            max_lbl_pauroc_drop = max(0.0, float(raw_max_lbl_pauroc_drop))
            l_aucs = leader.label_aurocs
            c_aucs = candidate.label_aurocs
            if l_aucs is None and c_aucs is None and not has_any_auroc:
                eff_lbl_pauroc_ok = True
            elif not l_aucs or not c_aucs:
                eff_lbl_pauroc_ok = False
            else:
                eff_lbl_pauroc_ok = all(
                    lbl in c_aucs and float(c_aucs[lbl]) >= float(l_auc) - max_lbl_pauroc_drop - 1e-9
                    for lbl, l_auc in l_aucs.items()
                )
        if eff_q_ok and eff_pauroc_ok and eff_lbl_q_ok and eff_lbl_pauroc_ok:
            speedup_ok = (
                leader.eval_s > 0.0
                and candidate.eval_s > 0.0
                and candidate.eval_s <= (leader.eval_s / min_speedup) + 1e-9
            )
            cost_ok = (
                leader.cost_usd > 0.0
                and candidate.cost_usd > 0.0
                and candidate.cost_usd <= (leader.cost_usd / min_cost_red) + 1e-9
            )
            if speedup_ok or cost_ok:
                return "efficiency"
    return None


def score_round_entries(
    entries: Sequence[EntryMetrics],
    scoring_rule: Mapping[str, object],
) -> dict[int, ScoredEntry]:
    """Compute relative speed, relative cost, and composite final_score for every entry."""
    rule_name = ensure_supported_scoring_rule(scoring_rule)
    is_v2 = rule_name == "weighted_quality_speed_cost_v2"
    eff_scaling = str(scoring_rule.get("efficiency_scaling") or "linear")
    min_crown_q = min_crown_quality_for(scoring_rule)
    anchor_margin = anchor_quality_margin_for(scoring_rule)
    min_pauroc_gain = min_overtake_pauroc_gain_for(scoring_rule)
    min_err_red = min_overtake_error_reduction_for(scoring_rule)
    clinical_q_only = clinical_overtake_quality_only_for(scoring_rule)
    req_non_reg = require_non_regressing_quality_for(scoring_rule)
    eff_overtake = efficiency_overtake_for(scoring_rule)

    weights = scoring_rule["weights"]  # type: ignore[index]
    wq = float(weights["quality"])  # type: ignore[index]
    ws = float(weights["speed"])  # type: ignore[index]
    wc = float(weights["cost"])  # type: ignore[index]

    survivors = [e for e in entries if e.status == "scored"]
    if is_v2 and (min_crown_q > 0.0 or anchor_margin is not None):
        qualified = [e for e in survivors if max(0.0, min(1.0, float(e.quality))) >= min_crown_q]
        if qualified and anchor_margin is not None:
            leader_q_entry = next((e for e in qualified if e.role == "leader"), None)
            if leader_q_entry is not None:
                ref_q = max(0.0, min(1.0, float(leader_q_entry.quality)))
            else:
                ref_q = max(max(0.0, min(1.0, float(e.quality))) for e in qualified)
            anchor_floor = max(min_crown_q, ref_q - anchor_margin)
            competitive = [
                e for e in qualified if max(0.0, min(1.0, float(e.quality))) >= anchor_floor - 1e-12
            ]
            # P1-3 anti-spoiler guard: against an active scored leader with overtake gates,
            # only challengers that actually pass the overtake clinical/efficiency guards may
            # anchor round-wide speed/cost (preventing a fast spoiler that intentionally fails
            # a per-label guard from poisoning min_t/min_c for legitimate challengers).
            if leader_q_entry is not None and (min_pauroc_gain > 0.0 or req_non_reg):
                leader_q_clamped = max(0.0, min(1.0, float(leader_q_entry.quality)))
                competitive = [
                    e
                    for e in competitive
                    if e.role == "leader"
                    or overtake_path_for(
                        e,
                        leader_q_entry,
                        leader_quality=leader_q_clamped,
                        candidate_quality=max(0.0, min(1.0, float(e.quality))),
                        min_overtake_pauroc_gain=min_pauroc_gain,
                        min_overtake_error_reduction=min_err_red,
                        clinical_overtake_quality_only=clinical_q_only,
                        require_non_regressing_quality=req_non_reg,
                        efficiency_overtake=eff_overtake,
                    )
                    is not None
                ]
            anchor_pool = competitive if competitive else qualified
        else:
            anchor_pool = qualified if qualified else survivors
    else:
        anchor_pool = survivors
    pos_times = [e.eval_s for e in anchor_pool if e.eval_s > 0]
    if not pos_times and anchor_pool is not survivors:
        pos_times = [e.eval_s for e in survivors if e.eval_s > 0]
    pos_costs = [e.cost_usd for e in anchor_pool if e.cost_usd > 0]
    if not pos_costs and anchor_pool is not survivors:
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

        s_val = _efficiency_score(e.eval_s, min_t, eff_scaling)
        c_val = _efficiency_score(e.cost_usd, min_c, eff_scaling)
        q_val = max(0.0, min(1.0, float(e.quality)))
        if is_v2:
            final = wq * q_val + q_val * (ws * s_val + wc * c_val)
        else:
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
