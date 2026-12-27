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

from .score import EntryMetrics, ScoredEntry, overtake_path_for


@dataclass(frozen=True)
class RankDecision:
    status: str  # 'completed' | 'void'
    void_reason: str | None
    winner_submission_id: int | None
    overtaken: bool
    leader_quality: float | None
    overtake_path: str | None = None  # 'vacant' | 'clinical' | 'efficiency' | 'leader_failed' | 'vacated' | None


def rank_round(
    entries: Sequence[EntryMetrics],
    scored: Mapping[int, ScoredEntry],
    *,
    overtake_epsilon: float = 0.01,
    min_crown_quality: float = 0.0,
    min_overtake_pauroc_gain: float = 0.0,
    min_overtake_error_reduction: float | None = None,
    clinical_overtake_quality_only: bool = False,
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
    enforce_pauroc_gain = has_scored_leader and min_pauroc_gain > 0.0
    enforce_non_regressing_q = has_scored_leader and bool(require_non_regressing_quality)
    enforce_overtake_gate = enforce_pauroc_gain or enforce_non_regressing_q

    def _candidate_overtake_path(e: EntryMetrics) -> str | None:
        if leader_entry is None:
            return "vacant"
        if not has_scored_leader:
            return "leader_failed"
        if not enforce_overtake_gate:
            return "clinical"
        return overtake_path_for(
            e,
            leader_entry,
            leader_quality=scored[leader_entry.submission_id].quality,
            candidate_quality=scored[e.submission_id].quality,
            min_overtake_pauroc_gain=min_pauroc_gain if enforce_pauroc_gain else 0.0,
            min_overtake_error_reduction=min_overtake_error_reduction if enforce_pauroc_gain else None,
            clinical_overtake_quality_only=bool(clinical_overtake_quality_only) and enforce_pauroc_gain,
            require_non_regressing_quality=enforce_non_regressing_q,
            efficiency_overtake=efficiency_overtake,
        )

    surviving_with_path: list[tuple[EntryMetrics, str]] = []
    for e in challengers:
        if e.status != "scored" or scored[e.submission_id].quality < min_crown_q:
            continue
        path = _candidate_overtake_path(e)
        if path is not None:
            surviving_with_path.append((e, path))

    if leader_entry is None:
        best_pair = (
            min(
                surviving_with_path,
                key=lambda pair: (-scored[pair[0].submission_id].final_score, pair[0].commit_block, pair[0].submission_id),
            )
            if surviving_with_path
            else None
        )
        best_challenger = best_pair[0] if best_pair is not None else None
        if best_challenger is not None and scored[best_challenger.submission_id].final_score > 0:
            bs = scored[best_challenger.submission_id]
            return RankDecision(
                status="completed",
                void_reason=None,
                winner_submission_id=best_challenger.submission_id,
                overtaken=True,
                leader_quality=bs.quality,
                overtake_path="vacant",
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
            overtake_path=None,
        )

    leader_scored = scored[leader_entry.submission_id]
    threshold = leader_scored.final_score * (1.0 + overtake_epsilon)
    clinical_q_only = bool(clinical_overtake_quality_only) and enforce_pauroc_gain

    # Filter overtake margin before selecting the winning challenger so a Path-2 candidate
    # that fails overtake_epsilon cannot shadow a Path-1 clinical upgrade on heavier hardware.
    def _clears_overtake_margin(e: EntryMetrics, path: str) -> bool:
        es = scored[e.submission_id]
        if es.final_score <= 0.0:
            return False
        if path == "clinical" and clinical_q_only:
            return es.quality > leader_scored.quality + 1e-9
        return es.final_score > threshold

    winning_pairs = [(e, p) for e, p in surviving_with_path if _clears_overtake_margin(e, p)]
    if winning_pairs:
        best_challenger, best_path = min(
            winning_pairs,
            key=lambda pair: (
                0 if (clinical_q_only and pair[1] == "clinical") else 1,
                -scored[pair[0].submission_id].final_score,
                pair[0].commit_block,
                pair[0].submission_id,
            ),
        )
        best_scored = scored[best_challenger.submission_id]
        return RankDecision(
            status="completed",
            void_reason=None,
            winner_submission_id=best_challenger.submission_id,
            overtaken=True,
            leader_quality=best_scored.quality,
            overtake_path=best_path,
        )

    # P1-6: A leader that triggered SCORE_DRIFT (or crashed under v2 min_crown_quality > 0)
    # must vacate the crown rather than retaining it and continuing to collect emissions
    # when no challenger clears min_crown_quality. Preserves historical v1 (min_crown_q == 0) replay.
    if leader_entry.status == "score_drift" or (leader_entry.status == "failed" and min_crown_q > 0.0):
        return RankDecision(
            status="completed",
            void_reason=None,
            winner_submission_id=None,
            overtaken=False,
            leader_quality=None,
            overtake_path="vacated",
        )

    return RankDecision(
        status="completed",
        void_reason=None,
        winner_submission_id=leader_entry.submission_id,
        overtaken=False,
        leader_quality=leader_scored.quality,
        overtake_path=None,
    )
