"""Unit tests for R6 rounds, quality curve, class imbalance, scoring, crown/void rules, and pricing."""

from __future__ import annotations

import pytest

from campaign.models import quality_curve
from round.quality import binary_auroc, binary_fbeta, compute_entry_quality
from round.rank import rank_round
from round.score import EntryMetrics, score_round_entries
from sandbox.pricing import compute_cost_usd, normalize_observed_gpu

DEFAULT_CURVE = {"chance": 0.5, "knee": 0.8, "knee_value": 0.8, "curvature": 2.0}
DEFAULT_SCORING = {
    "name": "weighted_quality_speed_cost_v1",
    "metric": "auroc",
    "curve": DEFAULT_CURVE,
    "weights": {"quality": 0.7, "speed": 0.15, "cost": 0.15},
    "label_weights": {"tuberculosis": 1.0, "silicosis": 1.0},
    "overtake_epsilon": 0.01,
}


# ── 1. Quality curve exact test table (matches docs/implementation/R6.md) ────


@pytest.mark.parametrize(
    "auroc,expected_q",
    [
        (0.00, 0.000000),
        (0.50, 0.000000),
        (0.60, 0.266667),
        (0.70, 0.533333),
        (0.75, 0.666667),
        (0.80, 0.800000),
        (0.85, 0.887500),
        (0.90, 0.950000),
        (0.95, 0.987500),
        (1.00, 1.000000),
    ],
)
def test_quality_curve_matches_r6_table(auroc: float, expected_q: float):
    assert round(quality_curve(auroc, DEFAULT_CURVE), 6) == expected_q


# ── 2. AUROC, ties, F-beta, and maximally-wrong failed items ─────────────────


def test_binary_auroc_and_fbeta():
    # Perfect separation
    assert binary_auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)
    # Inverted separation
    assert binary_auroc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == pytest.approx(0.0)
    # All-tied (constant all-negative model) -> exactly 0.5 (chance) -> Q = 0
    assert binary_auroc([0, 0, 0, 1, 1], [0.0, 0.0, 0.0, 0.0, 0.0]) == pytest.approx(0.5)
    # Mixed ties: 1 pos (0.5) vs 2 neg (0.2, 0.5) -> beats 0.2 (1.0) and ties 0.5 (0.5) -> 0.75
    assert binary_auroc([0, 0, 1], [0.2, 0.5, 0.5]) == pytest.approx(0.75)
    # Single class -> None
    assert binary_auroc([0, 0, 0], [0.1, 0.2, 0.3]) is None

    # F1 (beta=1, threshold=0.5): 2 TP, 1 FP, 1 FN -> F1 = 4 / (4+1+1) = 2/3
    assert binary_fbeta([1, 1, 1, 0, 0], [0.9, 0.8, 0.2, 0.7, 0.1], beta=1.0, threshold=0.5) == pytest.approx(2.0 / 3.0)


def test_failed_items_scored_maximally_wrong_never_skipped():
    manifest = {
        "labels": ["tuberculosis"],
        "harness": {"prediction_decimals": 3},
        "scoring_rule": {
            **DEFAULT_SCORING,
            "label_weights": {"tuberculosis": 1.0},
        },
    }
    items = [
        {"opaque_item_id": f"item-{i}", "labels_json": {"tuberculosis": 1 if i < 5 else 0}}
        for i in range(10)
    ]
    # Perfect on items 1..9, failed (None) on positive item-0 -> gets 0.0 instead of being skipped!
    preds_with_failure = {
        f"item-{i}": (None if i == 0 else {"tuberculosis": 0.9 if i < 5 else 0.1})
        for i in range(10)
    }
    rep_fail = compute_entry_quality(items=items, predictions_by_key=preds_with_failure, key_field="opaque_item_id", manifest=manifest)
    assert rep_fail.failed_items == 1
    # item-0 (pos) got 0.0 < all 5 negatives (0.1), so 4 of 5 positives beat all 5 negatives -> AUROC = 0.80
    assert rep_fail.per_label["tuberculosis"]["raw_metric"] == pytest.approx(0.8)
    assert rep_fail.quality == pytest.approx(0.8)


# ── 3. Class imbalance fairness: 5% prevalence moves Q as much as 50% ────────


def test_rare_5pct_label_moves_q_equally_to_50pct_label():
    manifest = {
        "labels": ["rare_5pct", "common_50pct"],
        "harness": {"prediction_decimals": 3},
        "scoring_rule": {
            **DEFAULT_SCORING,
            "label_weights": {"rare_5pct": 1.0, "common_50pct": 1.0},
        },
    }
    # 100 items: rare_5pct has 5 positives (5%), common_50pct has 50 positives (50%).
    items = [
        {
            "opaque_item_id": f"id-{i}",
            "labels_json": {
                "rare_5pct": 1 if i < 5 else 0,
                "common_50pct": 1 if i < 50 else 0,
            },
        }
        for i in range(100)
    ]

    # Baseline: both labels at chance (AUROC 0.5 -> q=0.0).
    base_preds = {f"id-{i}": {"rare_5pct": 0.5, "common_50pct": 0.5} for i in range(100)}
    q_base = compute_entry_quality(items=items, predictions_by_key=base_preds, key_field="opaque_item_id", manifest=manifest).quality
    assert q_base == 0.0

    # Lift ONLY rare_5pct to AUROC 1.0 (q=1.0), leaving common_50pct at 0.5.
    lift_rare = {
        f"id-{i}": {"rare_5pct": 0.9 if i < 5 else 0.1, "common_50pct": 0.5}
        for i in range(100)
    }
    q_rare = compute_entry_quality(items=items, predictions_by_key=lift_rare, key_field="opaque_item_id", manifest=manifest).quality

    # Lift ONLY common_50pct to AUROC 1.0 (q=1.0), leaving rare_5pct at 0.5.
    lift_common = {
        f"id-{i}": {"rare_5pct": 0.5, "common_50pct": 0.9 if i < 50 else 0.1}
        for i in range(100)
    }
    q_common = compute_entry_quality(items=items, predictions_by_key=lift_common, key_field="opaque_item_id", manifest=manifest).quality

    assert q_rare == pytest.approx(0.5)
    assert q_common == pytest.approx(0.5)
    assert q_rare == q_common


# ── 4. Quality-heavy weights: faster/cheaper but worse does NOT overtake ─────


def test_faster_cheaper_worse_model_does_not_take_crown():
    entries = [
        EntryMetrics(submission_id=1, role="leader", status="scored", quality=0.90, eval_s=20.0, cost_usd=0.020, commit_block=100),
        # 10x faster and 10x cheaper, but noticeably worse quality (0.50 vs 0.90):
        EntryMetrics(submission_id=2, role="challenger", status="scored", quality=0.50, eval_s=2.0, cost_usd=0.002, commit_block=101),
    ]
    scored = score_round_entries(entries, DEFAULT_SCORING)
    decision = rank_round(entries, scored, overtake_epsilon=0.01)
    assert scored[1].final_score == pytest.approx(0.7 * 0.90 + 0.15 * 0.1 + 0.15 * 0.1, abs=1e-5)  # 0.66
    assert scored[2].final_score == pytest.approx(0.7 * 0.50 + 0.15 * 1.0 + 0.15 * 1.0, abs=1e-5)  # 0.65
    assert decision.status == "completed"
    assert not decision.overtaken
    assert decision.winner_submission_id == 1


# ── 5. Sandbox crash scores 0.0 (not void), crown overtake, & void rules ─────


def test_sandbox_crash_scores_zero_not_void_and_does_not_skew_speed():
    entries = [
        EntryMetrics(submission_id=1, role="leader", status="scored", quality=0.80, eval_s=10.0, cost_usd=0.010, commit_block=100),
        # Crashed in 0.1s — must score 0.0 and NOT become min_t=0.1 for others!
        EntryMetrics(submission_id=2, role="challenger", status="failed", quality=0.0, eval_s=0.1, cost_usd=0.0001, commit_block=101),
        EntryMetrics(submission_id=3, role="challenger", status="scored", quality=0.95, eval_s=10.0, cost_usd=0.010, commit_block=102),
    ]
    scored = score_round_entries(entries, DEFAULT_SCORING)
    assert scored[2].final_score == 0.0 and scored[2].speed == 0.0
    assert scored[1].speed == pytest.approx(1.0)
    assert scored[3].speed == pytest.approx(1.0)
    decision = rank_round(entries, scored, overtake_epsilon=0.01)
    assert decision.status == "completed"
    assert decision.overtaken
    assert decision.winner_submission_id == 3


def test_leader_infra_failure_voids_round_and_all_challenger_infra_voids_round():
    # Leader infra failure -> void_leader_infra
    entries_l = [
        EntryMetrics(submission_id=1, role="leader", status="infra_failed", quality=0.0, eval_s=0.0, cost_usd=0.0),
        EntryMetrics(submission_id=2, role="challenger", status="scored", quality=0.9, eval_s=5.0, cost_usd=0.005),
    ]
    d_l = rank_round(entries_l, score_round_entries(entries_l, DEFAULT_SCORING), overtake_epsilon=0.01)
    assert d_l.status == "void" and d_l.void_reason == "void_leader_infra"

    # All challengers infra_failed -> void_no_challengers
    entries_c = [
        EntryMetrics(submission_id=1, role="leader", status="scored", quality=0.8, eval_s=5.0, cost_usd=0.005),
        EntryMetrics(submission_id=2, role="challenger", status="infra_failed", quality=0.0, eval_s=0.0, cost_usd=0.0),
    ]
    d_c = rank_round(entries_c, score_round_entries(entries_c, DEFAULT_SCORING), overtake_epsilon=0.01)
    assert d_c.status == "void" and d_c.void_reason == "void_no_challengers"


# ── 6. Locked GPU pricing normalization ──────────────────────────────────────


def test_locked_gpu_pricing():
    assert normalize_observed_gpu("Tesla T4", "L40S") == "T4"
    assert normalize_observed_gpu("NVIDIA L40S", "T4") == "L40S"
    assert normalize_observed_gpu("NVIDIA A100-SXM4-80GB", "T4") == "A100-80GB"
    assert normalize_observed_gpu(None, "T4") == "T4"
    assert compute_cost_usd("T4", 100.0) == pytest.approx(0.0164)
    assert compute_cost_usd("L40S", 100.0) > compute_cost_usd("T4", 100.0)


# ── 7. 5-challenger round reproduces scores bit-for-bit from stored evidence ─


def test_five_challenger_round_reproduces_from_evidence():
    manifest = {
        "labels": ["tuberculosis", "silicosis"],
        "harness": {"prediction_decimals": 3},
        "scoring_rule": DEFAULT_SCORING,
    }
    items = [
        {
            "opaque_item_id": f"opaque-{i:02d}",
            "labels_json": {
                "tuberculosis": 1 if i < 10 else 0,
                "silicosis": 1 if i % 2 == 0 else 0,
            },
        }
        for i in range(20)
    ]

    # Build 5 distinct challengers with deterministic rounded predictions.
    evidence: dict[int, dict[str, dict[str, float]]] = {}
    timings = {10: (12.0, 0.012), 11: (8.0, 0.008), 12: (10.0, 0.010), 13: (6.0, 0.006), 14: (15.0, 0.015)}
    for sid, quality_bias in ((10, 0.5), (11, 0.7), (12, 0.9), (13, 0.6), (14, 0.95)):
        evidence[sid] = {
            it["opaque_item_id"]: {
                lbl: round(quality_bias if it["labels_json"][lbl] else (1.0 - quality_bias), 3)
                for lbl in manifest["labels"]
            }
            for it in items
        }

    def _run_score() -> tuple[dict[int, object], object]:
        ms = []
        for sid, (t, c) in timings.items():
            qr = compute_entry_quality(
                items=items,
                predictions_by_key=evidence[sid],
                key_field="opaque_item_id",
                manifest=manifest,
            )
            ms.append(EntryMetrics(submission_id=sid, role="challenger", status="scored", quality=qr.quality,
                                   eval_s=t, cost_usd=c, commit_block=1000 + sid))
        sc = score_round_entries(ms, manifest["scoring_rule"])
        dec = rank_round(ms, sc, overtake_epsilon=0.01)
        return sc, dec

    sc1, dec1 = _run_score()
    sc2, dec2 = _run_score()
    assert sc1 == sc2
    assert dec1 == dec2
    assert dec1.status == "completed" and dec1.overtaken
    assert dec1.winner_submission_id in (11, 12, 13, 14)
