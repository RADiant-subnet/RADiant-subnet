"""Crown decision and void rules for a scored round.

Rules:
  1. Leader ``infra_failed`` -> round is VOID (``void_leader_infra``); challengers
     are requeued without spending their infra retry.
  2. Zero evaluated challengers (all challengers hit ``infra_failed``) -> round is
     VOID (``void_no_challengers``).
  3. A challenger sandbox crash (``failed``) is scored as 0.0, NOT void: if at least
     one challenger was evaluated (``scored`` or ``failed``), the round settles.
  4. Crown overtake: with an existing leader, the best surviving challenger
     meeting ``quality >= min_crown_quality`` takes the crown iff
     ``best.final_score > leader.final_score * (1 + overtake_epsilon)``.
     Ties go to earlier ``commit_block``, then lower ``submission_id``.
  5. Vacant crown (no existing leader): the best surviving challenger meeting
     ``quality >= min_crown_quality`` with ``final_score > 0`` takes the crown.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from .score import EntryMetrics, ScoredEntry


@dataclass(frozen=True)
class RankDecision:
    status: str  # 'completed' | 'void'
    void_reason: str | None
    winner_submission_id: int | None
    overtaken: bool
    leader_quality: float | None


def rank_round(
    entries: Sequence[EntryMetrics],
    scored: Mapping[int, ScoredEntry],
    *,
    overtake_epsilon: float = 0.01,
    min_crown_quality: float = 0.0,
    min_overtake_pauroc_gain: float = 0.0,
    require_non_regressing_quality: bool = False,
    efficiency_overtake: Mapping[str, Any] | None = None,
) -> RankDecision:
    leader_entry = next((e for e in entries if e.role == "leader"), None)
    challengers = [e for e in entries if e.role == "challenger"]
    min_crown_q = max(0.0, float(min_crown_quality))
    min_pauroc_gain = max(0.0, float(min_overtake_pauroc_gain))

    # 1. Leader infra failure always voids the round without penalising challengers.
    if leader_entry is not None and leader_entry.status == "infra_failed":
        return RankDecision(
            status="void",
            void_reason="void_leader_infra",
            winner_submission_id=leader_entry.submission_id,
            overtaken=False,
            leader_quality=None,
        )

    # 2. If no challenger even ran past infra startup, void the round.
    evaluated_challengers = [e for e in challengers if e.status in ("scored", "failed", "score_drift")]
    if not evaluated_challengers:
        return RankDecision(
            status="void",
            void_reason="void_no_challengers",
            winner_submission_id=leader_entry.submission_id if leader_entry else None,
            overtaken=False,
            leader_quality=scored[leader_entry.submission_id].quality if leader_entry else None,
        )

    # 3. Pick best surviving challenger meeting min_crown_quality and (against a surviving leader
    #    when min_overtake_pauroc_gain > 0 or require_non_regressing_quality is pinned) at least one
    #    of the two overtake paths:
    #      Path 1 (Clinical Upgrade): non-regressing quality (when require_non_regressing_quality is
    #          pinned) AND mean AUROC/pAUROC gain >= min_overtake_pauroc_gain (strictly > 0, when pinned).
    #      Path 2 (Quantization / Efficiency Upgrade, when efficiency_overtake is configured):
    #          quality drop <= max_quality_drop AND mean pAUROC drop <= max_pauroc_drop (when applicable)
    #          AND (>= min_speedup_ratio faster OR >= min_cost_reduction_ratio cheaper).
    #    Deterministic tie-break: higher final_score, earlier commit_block, lower submission_id.
    has_scored_leader = leader_entry is not None and leader_entry.status == "scored"
    enforce_pauroc_gain = (
        has_scored_leader
        and min_pauroc_gain > 0.0
        and leader_entry is not None
        and leader_entry.mean_auroc is not None
    )
    enforce_non_regressing_q = has_scored_leader and bool(require_non_regressing_quality)
    enforce_overtake_gate = enforce_pauroc_gain or enforce_non_regressing_q

    def _passes_overtake_gate(e: EntryMetrics) -> bool:
        if not enforce_overtake_gate:
            return True
        assert leader_entry is not None
        leader_q = scored[leader_entry.submission_id].quality
        cand_q = scored[e.submission_id].quality
        delta_auroc: float | None = (
            (e.mean_auroc - leader_entry.mean_auroc)
            if (e.mean_auroc is not None and leader_entry.mean_auroc is not None)
            else None
        )

        # Path 1: Clinical Upgrade.
        q_ok = (not enforce_non_regressing_q) or (cand_q >= leader_q - 1e-9)
        pauroc_ok = (not enforce_pauroc_gain) or (
            delta_auroc is not None
            and delta_auroc > 0.0
            and delta_auroc >= (min_pauroc_gain - 1e-9)
        )
        if q_ok and pauroc_ok:
            return True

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
                or leader_entry.mean_auroc is not None
                or e.mean_auroc is not None
            )
            eff_q_ok = cand_q >= leader_q - max_q_drop - 1e-9
            eff_pauroc_ok = (delta_auroc is None and not has_any_auroc) or (
                delta_auroc is not None and delta_auroc >= -max_pauroc_drop - 1e-9
            )
            eff_lbl_q_ok = True
            if raw_max_lbl_q_drop is not None:
                max_lbl_q_drop = max(0.0, float(raw_max_lbl_q_drop))
                l_qs = leader_entry.label_qualities
                c_qs = e.label_qualities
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
                l_aucs = leader_entry.label_aurocs
                c_aucs = e.label_aurocs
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
                    leader_entry.eval_s > 0.0
                    and e.eval_s > 0.0
                    and e.eval_s <= (leader_entry.eval_s / min_speedup) + 1e-9
                )
                cost_ok = (
                    leader_entry.cost_usd > 0.0
                    and e.cost_usd > 0.0
                    and e.cost_usd <= (leader_entry.cost_usd / min_cost_red) + 1e-9
                )
                if speedup_ok or cost_ok:
                    return True
        return False

    surviving_challengers = [
        e for e in challengers
        if e.status == "scored"
        and scored[e.submission_id].quality >= min_crown_q
        and _passes_overtake_gate(e)
    ]
    best_challenger = (
        min(
            surviving_challengers,
            key=lambda e: (-scored[e.submission_id].final_score, e.commit_block, e.submission_id),
        )
        if surviving_challengers
        else None
    )

    if leader_entry is None:
        if best_challenger is not None and scored[best_challenger.submission_id].final_score > 0:
            bs = scored[best_challenger.submission_id]
            return RankDecision(
                status="completed",
                void_reason=None,
                winner_submission_id=best_challenger.submission_id,
                overtaken=True,
                leader_quality=bs.quality,
            )
        return RankDecision(
            status="completed",
            void_reason=None,
            winner_submission_id=None,
            overtaken=False,
            # Preserve 0.0 for historical v1 (min_crown_quality == 0.0) replay,
            # and record None under v2 floors so vacancy is never mistaken for a
            # measured low-quality leader.
            leader_quality=None if min_crown_q > 0.0 else 0.0,
        )

    leader_scored = scored[leader_entry.submission_id]
    threshold = leader_scored.final_score * (1.0 + overtake_epsilon)

    if best_challenger is not None:
        best_scored = scored[best_challenger.submission_id]
        # When the leader crashed (score 0.0), any surviving challenger with score > 0 overtakes.
        if best_scored.final_score > threshold and best_scored.final_score > 0:
            return RankDecision(
                status="completed",
                void_reason=None,
                winner_submission_id=best_challenger.submission_id,
                overtaken=True,
                leader_quality=best_scored.quality,
            )

    return RankDecision(
        status="completed",
        void_reason=None,
        winner_submission_id=leader_entry.submission_id,
        overtaken=False,
        leader_quality=leader_scored.quality,
    )
