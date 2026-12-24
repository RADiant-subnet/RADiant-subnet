"""Unit tests for R6 rounds, quality curve, class imbalance, scoring, crown/void rules, and pricing."""

from __future__ import annotations

import pytest

from campaign.models import quality_curve
from round.quality import (
    binary_auroc,
    binary_fbeta,
    chance_adjusted_fbeta,
    compute_entry_quality,
    fbeta_all_positive_baseline,
)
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


@pytest.mark.parametrize(
    "auroc,expected_q",
    [
        (0.50, 0.000000),
        (0.60, 0.050000),
        (0.70, 0.200000),
        (0.80, 0.450000),
        (0.90, 0.800000),
        (0.95, 0.950000),
        (1.00, 1.000000),
    ],
)
def test_parabolic_scurve_values(auroc: float, expected_q: float):
    parabolic = {"chance": 0.5, "knee": 0.9, "knee_value": 0.8, "lower_curvature": 2.0, "curvature": 2.0}
    assert round(quality_curve(auroc, parabolic), 6) == expected_q


def test_geometric_label_aggregation_penalizes_specialist_and_zeroes_ignored_label():
    # Two labels, 4 items each with 2 positives and 2 negatives.
    items = [
        {"opaque_item_id": "i0", "labels_json": {"tb": 1, "silicosis": 1}},
        {"opaque_item_id": "i1", "labels_json": {"tb": 1, "silicosis": 0}},
        {"opaque_item_id": "i2", "labels_json": {"tb": 0, "silicosis": 1}},
        {"opaque_item_id": "i3", "labels_json": {"tb": 0, "silicosis": 0}},
    ]
    base_rule = {
        "name": "weighted_quality_speed_cost_v2",
        "metric": "auroc",
        "curve": {"chance": 0.5, "knee": 0.9, "knee_value": 0.8, "lower_curvature": 2.0, "curvature": 2.0},
        "weights": {"quality": 0.7, "speed": 0.15, "cost": 0.15},
        "label_weights": {"tb": 1.0, "silicosis": 1.0},
        "overtake_epsilon": 0.01,
        "min_crown_quality": 0.4,
    }
    geom_manifest = {
        "labels": ["tb", "silicosis"],
        "harness": {"prediction_decimals": 3},
        "scoring_rule": {**base_rule, "label_aggregation": "geometric"},
    }
    arith_manifest = {
        "labels": ["tb", "silicosis"],
        "harness": {"prediction_decimals": 3},
        "scoring_rule": {**base_rule, "label_aggregation": "arithmetic"},
    }

    # Specialist: perfect on tb (AUROC=1.0 -> q=1.0), constant/chance on silicosis (AUROC=0.5 -> q=0.0).
    specialist = {
        "i0": {"tb": 0.9, "silicosis": 0.0},
        "i1": {"tb": 0.9, "silicosis": 0.0},
        "i2": {"tb": 0.1, "silicosis": 0.0},
        "i3": {"tb": 0.1, "silicosis": 0.0},
    }
    # Balanced: AUROC=0.75 on both labels -> q(0.75) = 0.8 * (0.25/0.4)^2 = 0.3125.
    balanced = {
        "i0": {"tb": 0.9, "silicosis": 0.9},
        "i1": {"tb": 0.4, "silicosis": 0.6},
        "i2": {"tb": 0.6, "silicosis": 0.4},
        "i3": {"tb": 0.1, "silicosis": 0.1},
    }

    # Under arithmetic mean, specialist (0.5) beats balanced (0.3125) due to convexity.
    assert compute_entry_quality(items=items, predictions_by_key=specialist, key_field="opaque_item_id", manifest=arith_manifest).quality == 0.5
    assert compute_entry_quality(items=items, predictions_by_key=balanced, key_field="opaque_item_id", manifest=arith_manifest).quality == 0.3125

    # Under geometric mean, specialist gets 0.0 and balanced keeps 0.3125.
    assert compute_entry_quality(items=items, predictions_by_key=specialist, key_field="opaque_item_id", manifest=geom_manifest).quality == 0.0
    assert compute_entry_quality(items=items, predictions_by_key=balanced, key_field="opaque_item_id", manifest=geom_manifest).quality == 0.3125


@pytest.mark.parametrize("const_val", [0.0, 0.199, 0.2, 0.5, 1.0])
def test_f2_at_0_2_parabolic_geometric_zeroes_all_constant_predictors(const_val: float):
    """Red-team G1 regression check: constant outputs at/below/above 0.2 always score Q=0."""
    manifest = {
        "labels": ["tuberculosis", "silicosis"],
        "harness": {"prediction_decimals": 3},
        "scoring_rule": {
            "name": "weighted_quality_speed_cost_v2",
            "metric": "auroc_fbeta",
            "label_aggregation": "geometric",
            "auroc": {
                "weight": 0.6,
                "curve": {"chance": 0.5, "knee": 0.9, "knee_value": 0.8, "lower_curvature": 2.0, "curvature": 2.0},
            },
            "fbeta": {
                "weight": 0.4,
                "beta": 2.0,
                "threshold": 0.2,
                "curve": {"chance": 0.0, "knee": 0.8, "knee_value": 0.8, "lower_curvature": 2.0, "curvature": 2.0},
            },
            "weights": {"quality": 0.7, "speed": 0.15, "cost": 0.15},
            "label_weights": {"tuberculosis": 1.0, "silicosis": 1.0},
            "overtake_epsilon": 0.01,
            "min_crown_quality": 0.4,
        },
    }
    items = [
        {"opaque_item_id": f"i{i}", "labels_json": {"tuberculosis": 1 if i < 20 else 0, "silicosis": 1 if i % 5 == 0 else 0}}
        for i in range(100)
    ]
    preds = {f"i{i}": {"tuberculosis": const_val, "silicosis": const_val} for i in range(100)}
    rep = compute_entry_quality(items=items, predictions_by_key=preds, key_field="opaque_item_id", manifest=manifest)
    assert rep.quality == 0.0
    for lbl in ("tuberculosis", "silicosis"):
        assert rep.per_label[lbl]["q_auroc"] == 0.0
        assert rep.per_label[lbl]["q_fbeta"] == 0.0


def test_partial_auroc_mcclish_standardization_and_low_fpr_discrimination():
    # Perfect separation -> 1.0; constant -> 0.5; inverted -> < 0.5 (clamped to q=0).
    assert binary_auroc([0, 0, 0, 1, 1], [0.1, 0.2, 0.3, 0.8, 0.9], max_fpr=0.3) == pytest.approx(1.0)
    assert binary_auroc([0, 0, 0, 1, 1], [0.5, 0.5, 0.5, 0.5, 0.5], max_fpr=0.3) == pytest.approx(0.5)
    inv = binary_auroc([0, 0, 0, 1, 1], [0.9, 0.8, 0.7, 0.2, 0.1], max_fpr=0.3)
    assert inv is not None and inv < 0.5

    # Two models with identical full AUROC (0.70) on 2 pos + 10 neg:
    # Model A puts 1 positive above ALL negatives (50% TPR across FPR <= 0.30).
    # Model B puts BOTH positives below the top 30% of negatives (0% TPR across FPR <= 0.30).
    y_true = [1, 1] + [0] * 10
    scores_a = [0.99, 0.35] + [0.90, 0.80, 0.70, 0.60, 0.50, 0.40, 0.30, 0.20, 0.10, 0.05]
    scores_b = [0.75, 0.70] + [0.95, 0.90, 0.80, 0.60, 0.50, 0.40, 0.30, 0.20, 0.10, 0.05]
    assert binary_auroc(y_true, scores_a, max_fpr=1.0) == pytest.approx(0.70)
    assert binary_auroc(y_true, scores_b, max_fpr=1.0) == pytest.approx(0.70)
    pauc_a = binary_auroc(y_true, scores_a, max_fpr=0.3)
    pauc_b = binary_auroc(y_true, scores_b, max_fpr=0.3)
    assert pauc_a is not None and pauc_b is not None
    # Model A has 50% TPR across [0, 0.3] -> area=0.15 -> McClish 0.5*(1 + (0.15-0.045)/0.255) = 0.705882
    assert pauc_a == pytest.approx(0.5 * (1.0 + (0.15 - 0.045) / 0.255), abs=1e-6)
    # Model B has 0% TPR across [0, 0.3] -> area=0.0 -> McClish 0.5*(1 - 0.045/0.255) = 0.411765 < 0.5 (scores q=0)
    assert pauc_b == pytest.approx(0.5 * (1.0 - 0.045 / 0.255), abs=1e-6)
    assert pauc_a > pauc_b


def test_prevalence_adjusted_fbeta_and_healthy_stratified_negative_weighting():
    # 1) Exact identity: target_prevalence == empirical P/(P+N) reproduces raw binary_fbeta.
    y_true = [1] * 15 + [0] * 85
    # 100% sensitivity, 30% FPR (25.5 -> 26 FPs out of 85)
    overflag_scores = [0.8] * 15 + [0.3] * 26 + [0.05] * 59
    emp_fb = binary_fbeta(y_true, overflag_scores, beta=2.0, threshold=0.2)
    same_prev_fb = binary_fbeta(y_true, overflag_scores, beta=2.0, threshold=0.2, target_prevalence=15.0 / 100.0)
    assert emp_fb is not None and same_prev_fb == pytest.approx(emp_fb, abs=1e-9)

    # 2) At target_prevalence=0.05, a sloppy 100%-sens / ~30%-FPR overflagger drops sharply
    #    while a strong 90%-sens / ~5%-FPR screener stays high.
    adj_overflag = binary_fbeta(y_true, overflag_scores, beta=2.0, threshold=0.2, target_prevalence=0.05)
    assert emp_fb > 0.74
    assert adj_overflag is not None and adj_overflag < 0.48
    # Strong screener: 14/15 TP (~93.3% sens), 4/85 FP (~4.7% FPR)
    strong_scores = [0.8] * 14 + [0.05] + [0.3] * 4 + [0.05] * 81
    adj_strong = binary_fbeta(y_true, strong_scores, beta=2.0, threshold=0.2, target_prevalence=0.05)
    assert adj_strong is not None and adj_strong > 0.78

    # 3) All-positive chance baseline matches target_prevalence=0.05 -> 5*0.05 / (5*0.05 + 0.95) = 0.208333
    c0_05 = fbeta_all_positive_baseline(15, 85, beta=2.0, target_prevalence=0.05)
    assert c0_05 == pytest.approx(0.25 / 1.20, abs=1e-9)
    all_pos_fb = binary_fbeta(y_true, [0.9] * 100, beta=2.0, threshold=0.2, target_prevalence=0.05)
    assert all_pos_fb == pytest.approx(c0_05, abs=1e-9)
    assert chance_adjusted_fbeta(all_pos_fb, 15, 85, beta=2.0, target_prevalence=0.05) == 0.0
    assert chance_adjusted_fbeta(0.0, 15, 85, beta=2.0, target_prevalence=0.05) == 0.0
    assert chance_adjusted_fbeta(1.0, 15, 85, beta=2.0, target_prevalence=0.05) == 1.0
    # Extreme high target_prevalence where 1 - c0 < 1e-12: perfect score still gets 1.0 while all-positive gets 0.0.
    ext_pi = 0.999999999999
    ext_all_pos = binary_fbeta([1, 0], [1.0, 1.0], beta=2.0, threshold=0.5, target_prevalence=ext_pi)
    assert ext_all_pos is not None
    assert chance_adjusted_fbeta(ext_all_pos, 1, 1, beta=2.0, target_prevalence=ext_pi) == 0.0
    assert chance_adjusted_fbeta(1.0, 1, 1, beta=2.0, target_prevalence=ext_pi) == 1.0

    # 4) Weighted pAUROC(0.30) + healthy-stratified F2 penalize healthy-lung false positives
    #    far more heavily than identical-count cross-pathology false positives.
    manifest = {
        "labels": ["tuberculosis", "pneumonia"],
        "harness": {"prediction_decimals": 3},
        "scoring_rule": {
            "name": "weighted_quality_speed_cost_v2",
            "metric": "auroc_fbeta",
            "label_aggregation": "geometric",
            "healthy_negative_weight": 0.85,
            "auroc": {
                "weight": 0.6,
                "max_fpr": 0.3,
                "curve": {"chance": 0.5, "knee": 0.85, "knee_value": 0.7, "lower_curvature": 2.0, "curvature": 2.0},
            },
            "fbeta": {
                "weight": 0.4,
                "beta": 2.0,
                "threshold": 0.2,
                "target_prevalence": 0.05,
                "curve": {"chance": 0.0, "knee": 0.8, "knee_value": 0.8, "lower_curvature": 2.0, "curvature": 2.0},
            },
            "weights": {"quality": 0.7, "speed": 0.15, "cost": 0.15},
            "label_weights": {"tuberculosis": 1.0, "pneumonia": 1.0},
            "overtake_epsilon": 0.01,
            "min_crown_quality": 0.4,
        },
    }
    # 20 TB-only, 30 pneumonia-only, 50 healthy (all-zero)
    items = []
    for i in range(20):
        items.append({"opaque_item_id": f"tb{i}", "labels_json": {"tuberculosis": 1, "pneumonia": 0}})
    for i in range(30):
        items.append({"opaque_item_id": f"pn{i}", "labels_json": {"tuberculosis": 0, "pneumonia": 1}})
    for i in range(50):
        items.append({"opaque_item_id": f"ok{i}", "labels_json": {"tuberculosis": 0, "pneumonia": 0}})

    # Model A: 10 FPs on healthy lungs (0 FPs on pneumonia) for TB head.
    # Model B: 10 FPs on pneumonia lungs (0 FPs on healthy) for TB head.
    # Both have identical unweighted TB metrics (10/80 FPs), but Model A overflags healthy lungs!
    preds_healthy_fp: dict[str, dict[str, float]] = {}
    preds_other_fp: dict[str, dict[str, float]] = {}
    for i in range(20):
        preds_healthy_fp[f"tb{i}"] = {"tuberculosis": 0.8, "pneumonia": 0.05}
        preds_other_fp[f"tb{i}"] = {"tuberculosis": 0.8, "pneumonia": 0.05}
    for i in range(30):
        preds_healthy_fp[f"pn{i}"] = {"tuberculosis": 0.05, "pneumonia": 0.85}
        preds_other_fp[f"pn{i}"] = {"tuberculosis": 0.9 if i < 10 else 0.05, "pneumonia": 0.85}
    for i in range(50):
        preds_healthy_fp[f"ok{i}"] = {"tuberculosis": 0.9 if i < 10 else 0.05, "pneumonia": 0.05}
        preds_other_fp[f"ok{i}"] = {"tuberculosis": 0.05, "pneumonia": 0.05}

    rep_healthy_fp = compute_entry_quality(
        items=items, predictions_by_key=preds_healthy_fp, key_field="opaque_item_id", manifest=manifest
    )
    rep_other_fp = compute_entry_quality(
        items=items, predictions_by_key=preds_other_fp, key_field="opaque_item_id", manifest=manifest
    )
    tb_h = rep_healthy_fp.per_label["tuberculosis"]
    tb_o = rep_other_fp.per_label["tuberculosis"]
    assert tb_h["healthy_negatives"] == 50
    assert tb_h["other_disease_negatives"] == 30
    assert tb_h["healthy_negative_weight"] == 0.85
    assert tb_h["target_prevalence"] == 0.05
    # Healthy FP rate = 10/50 = 0.20 * 0.85 = 0.17 vs Other-disease FP rate = 10/30 = 0.333 * 0.15 = 0.05
    assert tb_h["auroc"] < tb_o["auroc"]
    assert tb_h["fbeta"] < tb_o["fbeta"]
    assert rep_healthy_fp.quality < rep_other_fp.quality

    # Constant predictor on this exact clinical manifest still scores Q = 0.0 (G1 invariant).
    for c in (0.0, 0.199, 0.2, 0.5, 1.0):
        const_preds = {it["opaque_item_id"]: {"tuberculosis": c, "pneumonia": c} for it in items}
        rep_c = compute_entry_quality(
            items=items, predictions_by_key=const_preds, key_field="opaque_item_id", manifest=manifest
        )
        assert rep_c.quality == 0.0

    # Single-label campaign (0 other-disease negatives) falls back cleanly to uniform negative weights.
    single_mf = {
        "labels": ["tuberculosis"],
        "harness": {"prediction_decimals": 3},
        "scoring_rule": {
            **manifest["scoring_rule"],
            "label_weights": {"tuberculosis": 1.0},
        },
    }
    single_items = [{"opaque_item_id": f"s{i}", "labels_json": {"tuberculosis": 1 if i < 15 else 0}} for i in range(100)]
    single_preds = {f"s{i}": {"tuberculosis": 0.9 if i < 15 else 0.05} for i in range(100)}
    rep_single = compute_entry_quality(
        items=single_items, predictions_by_key=single_preds, key_field="opaque_item_id", manifest=single_mf
    )
    assert rep_single.quality == 1.0
    assert rep_single.per_label["tuberculosis"]["healthy_negatives"] == 85
    assert rep_single.per_label["tuberculosis"]["other_disease_negatives"] == 0


def test_abnormal_only_single_head_exploit_blocked_below_crown_floor_on_testnet_manifest():
    """Review 3 M10 & Review 4 H1/H5: on testnet-cxr-002 (healthy_negative_weight=0.55),
    an oracle normal-vs-abnormal binary detector, an oracle Hybrid A (2/4 specialist + abnormal-only),
    and an oracle single-head cardinality/severity detector on a multi-label-heavy 35N/25S/40M round
    must all stay strictly below min_crown_quality=0.40."""
    import json
    from pathlib import Path
    from campaign.manifest import build_manifest

    raw = json.loads((Path(__file__).resolve().parents[2] / "campaign" / "fixtures" / "testnet-cxr-002.json").read_text())
    raw["submission_fee"]["recipient"] = "5GYfPfFRQPaLytjCyT78X769ZU9xm5tL43dN11sknTiZx34a"
    manifest = build_manifest(raw).pinned
    labels = tuple(manifest["labels"])
    crown_floor = manifest["scoring_rule"]["min_crown_quality"]

    items = []
    idx = 0
    for _ in range(50):
        items.append({"opaque_item_id": f"i{idx}", "labels_json": {l: 0 for l in labels}})
        idx += 1
    for lbl in labels:
        for _ in range(10):
            items.append({"opaque_item_id": f"i{idx}", "labels_json": {l: (1 if l == lbl else 0) for l in labels}})
            idx += 1
    for pair in (("tuberculosis", "silicosis"), ("pneumonia", "fibrosis")):
        for _ in range(5):
            items.append({"opaque_item_id": f"i{idx}", "labels_json": {l: (1 if l in pair else 0) for l in labels}})
            idx += 1

    oracle_abn_only = {
        it["opaque_item_id"]: {l: (0.9 if any(it["labels_json"].values()) else 0.05) for l in labels}
        for it in items
    }
    rep = compute_entry_quality(items=items, predictions_by_key=oracle_abn_only, key_field="opaque_item_id", manifest=manifest)
    assert rep.quality < 0.10 < crown_floor

    # Review 4 H1: even an oracle 2/4 specialist + oracle abnormal-only on the other 2 stays far below 0.40
    oracle_hybrid_a = {
        it["opaque_item_id"]: {
            l: ((0.9 if it["labels_json"][l] else 0.05) if l in ("pneumonia", "fibrosis")
                else (0.9 if any(it["labels_json"].values()) else 0.05))
            for l in labels
        }
        for it in items
    }
    rep_ha = compute_entry_quality(items=items, predictions_by_key=oracle_hybrid_a, key_field="opaque_item_id", manifest=manifest)
    assert rep_ha.quality < 0.30 < crown_floor

    # Review 4 H5: pure single-head cardinality/severity detector on a multi-label-heavy 35N/25S/40M round
    items_40m = []
    idx = 0
    for _ in range(35):
        items_40m.append({"opaque_item_id": f"m{idx}", "labels_json": {l: 0 for l in labels}})
        idx += 1
    for lbl, cnt in zip(labels, (7, 6, 6, 6)):
        for _ in range(cnt):
            items_40m.append({"opaque_item_id": f"m{idx}", "labels_json": {l: int(l == lbl) for l in labels}})
            idx += 1
    pairs6 = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    triples4 = [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)]
    for k in range(28):
        a, b = pairs6[k % 6]
        items_40m.append({"opaque_item_id": f"m{idx}", "labels_json": {l: int(j in (a, b)) for j, l in enumerate(labels)}})
        idx += 1
    for k in range(12):
        t = triples4[k % 4]
        items_40m.append({"opaque_item_id": f"m{idx}", "labels_json": {l: int(j in t) for j, l in enumerate(labels)}})
        idx += 1

    for mapping in (
        {0: 0.05, 1: 0.50, 2: 0.75, 3: 0.90, 4: 0.98},
        {0: 0.05, 1: 0.15, 2: 0.75, 3: 0.90, 4: 0.98},
    ):
        card_preds = {
            it["opaque_item_id"]: {l: mapping[sum(it["labels_json"].values())] for l in labels}
            for it in items_40m
        }
        rep_card = compute_entry_quality(items=items_40m, predictions_by_key=card_preds, key_field="opaque_item_id", manifest=manifest)
        assert rep_card.quality < 0.30 < crown_floor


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

    # All-positive baseline c0 = (1 + beta^2) * P / ((1 + beta^2) * P + N)
    assert fbeta_all_positive_baseline(20, 80, beta=1.0) == pytest.approx(40.0 / 120.0)
    assert fbeta_all_positive_baseline(20, 80, beta=2.0) == pytest.approx(100.0 / 180.0)
    assert fbeta_all_positive_baseline(0, 10, beta=1.0) is None
    assert fbeta_all_positive_baseline(10, 0, beta=1.0) is None
    with pytest.raises(ValueError, match="beta"):
        fbeta_all_positive_baseline(10, 10, beta=0.0)

    # Chance-adjusted F-beta maps all-negative (0), all-positive (c0), and perfect (1) to 0, 0, 1.
    c0_f2 = fbeta_all_positive_baseline(20, 80, beta=2.0)
    assert c0_f2 is not None
    assert chance_adjusted_fbeta(0.0, 20, 80, beta=2.0) == 0.0
    assert chance_adjusted_fbeta(c0_f2, 20, 80, beta=2.0) == 0.0
    assert chance_adjusted_fbeta(1.0, 20, 80, beta=2.0) == 1.0
    assert chance_adjusted_fbeta(0.8, 20, 80, beta=1.0) == pytest.approx((0.8 - 1.0 / 3.0) / (2.0 / 3.0))


@pytest.mark.parametrize("beta", [1.0, 2.0])
@pytest.mark.parametrize("positives", [15, 20, 50])
def test_fbeta_chance_baseline_zeroes_all_positive_and_all_negative_miners(beta: float, positives: int):
    fbeta_scoring = {
        "name": "weighted_quality_speed_cost_v1",
        "metric": "fbeta",
        "fbeta": {"beta": beta, "threshold": 0.5},
        "curve": {"chance": 0.0, "knee": 0.6, "knee_value": 0.8, "curvature": 2.0},
        "weights": {"quality": 0.7, "speed": 0.15, "cost": 0.15},
        "label_weights": {"tuberculosis": 1.0},
        "overtake_epsilon": 0.01,
    }
    manifest = {
        "labels": ["tuberculosis"],
        "harness": {"prediction_decimals": 3},
        "scoring_rule": fbeta_scoring,
    }
    n = 100
    negatives = n - positives
    items = [
        {"opaque_item_id": f"item-{i:03d}", "labels_json": {"tuberculosis": 1 if i < positives else 0}}
        for i in range(n)
    ]

    # Zero-intelligence all-positive miner must score Q = 0.0 (not inflated by raw F-beta).
    all_pos = {f"item-{i:03d}": {"tuberculosis": 1.0} for i in range(n)}
    rep_pos = compute_entry_quality(items=items, predictions_by_key=all_pos, key_field="opaque_item_id", manifest=manifest)
    expected_c0 = fbeta_all_positive_baseline(positives, negatives, beta=beta)
    assert expected_c0 is not None
    assert rep_pos.quality == 0.0
    assert rep_pos.per_label["tuberculosis"]["raw_metric"] == pytest.approx(expected_c0, abs=1e-6)
    assert rep_pos.per_label["tuberculosis"]["chance_baseline"] == pytest.approx(expected_c0, abs=1e-6)
    assert rep_pos.per_label["tuberculosis"]["adjusted_metric"] == 0.0
    assert rep_pos.per_label["tuberculosis"]["q"] == 0.0

    # Zero-intelligence all-negative miner also scores Q = 0.0.
    all_neg = {f"item-{i:03d}": {"tuberculosis": 0.0} for i in range(n)}
    rep_neg = compute_entry_quality(items=items, predictions_by_key=all_neg, key_field="opaque_item_id", manifest=manifest)
    assert rep_neg.quality == 0.0

    # Perfect miner scores Q = 1.0.
    perfect = {f"item-{i:03d}": {"tuberculosis": 0.9 if i < positives else 0.1} for i in range(n)}
    rep_perf = compute_entry_quality(items=items, predictions_by_key=perfect, key_field="opaque_item_id", manifest=manifest)
    assert rep_perf.quality == 1.0
    assert rep_perf.per_label["tuberculosis"]["adjusted_metric"] == 1.0

    # Working miner (90% recall, ~90% specificity) beats a 100x faster/cheaper all-positive miner.
    tp_cut = max(1, int(round(0.9 * positives)))
    fp_cut = positives + max(1, int(round(0.1 * negatives)))
    working = {
        f"item-{i:03d}": {"tuberculosis": 0.8 if (i < tp_cut or positives <= i < fp_cut) else 0.2}
        for i in range(n)
    }
    rep_work = compute_entry_quality(items=items, predictions_by_key=working, key_field="opaque_item_id", manifest=manifest)
    assert rep_work.per_label["tuberculosis"]["adjusted_metric"] > 0.0
    assert rep_work.quality > 0.5

    entries = [
        EntryMetrics(submission_id=1, role="leader", status="scored", quality=rep_work.quality, eval_s=20.0, cost_usd=0.020, commit_block=100),
        EntryMetrics(submission_id=2, role="challenger", status="scored", quality=rep_pos.quality, eval_s=0.2, cost_usd=0.0002, commit_block=101),
    ]
    scored = score_round_entries(entries, fbeta_scoring)
    decision = rank_round(entries, scored, overtake_epsilon=0.01)
    assert scored[1].final_score > scored[2].final_score
    assert not decision.overtaken
    assert decision.winner_submission_id == 1


def test_auroc_fbeta_hybrid_penalizes_uncalibrated_and_zeroes_trivial_miners():
    hybrid_scoring = {
        "name": "weighted_quality_speed_cost_v1",
        "metric": "auroc_fbeta",
        "auroc": {
            "weight": 0.8,
            "curve": DEFAULT_CURVE,
        },
        "fbeta": {
            "weight": 0.2,
            "beta": 2.0,
            "threshold": 0.5,
            "curve": {"chance": 0.0, "knee": 0.6, "knee_value": 0.8, "curvature": 2.0},
        },
        "weights": {"quality": 0.7, "speed": 0.15, "cost": 0.15},
        "label_weights": {"tuberculosis": 1.0},
        "overtake_epsilon": 0.01,
    }
    manifest = {
        "labels": ["tuberculosis"],
        "harness": {"prediction_decimals": 3},
        "scoring_rule": hybrid_scoring,
    }
    items = [
        {"opaque_item_id": f"item-{i:03d}", "labels_json": {"tuberculosis": 1 if i < 20 else 0}}
        for i in range(100)
    ]

    # Constant all-positive and all-negative miners both score Q = 0.0.
    for const_val in (0.0, 1.0):
        rep = compute_entry_quality(
            items=items,
            predictions_by_key={f"item-{i:03d}": {"tuberculosis": const_val} for i in range(100)},
            key_field="opaque_item_id",
            manifest=manifest,
        )
        assert rep.quality == 0.0
        assert rep.per_label["tuberculosis"]["q_auroc"] == 0.0
        assert rep.per_label["tuberculosis"]["q_fbeta"] == 0.0

    # Rank-perfect but uncalibrated (all scores below threshold 0.5): AUROC=1.0, F2=0.0 -> Q = 0.80.
    uncal = {f"item-{i:03d}": {"tuberculosis": 0.002 if i < 20 else 0.001} for i in range(100)}
    rep_uncal = compute_entry_quality(items=items, predictions_by_key=uncal, key_field="opaque_item_id", manifest=manifest)
    assert rep_uncal.per_label["tuberculosis"]["auroc"] == 1.0
    assert rep_uncal.per_label["tuberculosis"]["fbeta"] == 0.0
    assert rep_uncal.quality == pytest.approx(0.8)

    # Calibrated perfect miner beats uncalibrated rank-perfect miner by full 0.20 quality margin.
    cal = {f"item-{i:03d}": {"tuberculosis": 0.8 if i < 20 else 0.05} for i in range(100)}
    rep_cal = compute_entry_quality(items=items, predictions_by_key=cal, key_field="opaque_item_id", manifest=manifest)
    assert rep_cal.quality == 1.0

    # Realistic model (90% recall, 90% specificity): verify exact 80/20 curve blend.
    realistic = {
        f"item-{i:03d}": {"tuberculosis": 0.7 if (i < 18 or 20 <= i < 28) else 0.1}
        for i in range(100)
    }
    rep_real = compute_entry_quality(items=items, predictions_by_key=realistic, key_field="opaque_item_id", manifest=manifest)
    lbl_rep = rep_real.per_label["tuberculosis"]
    expected_q = 0.8 * lbl_rep["q_auroc"] + 0.2 * lbl_rep["q_fbeta"]
    assert rep_real.quality == pytest.approx(expected_q, abs=1e-5)
    assert lbl_rep["adjusted_fbeta"] > 0.6


def test_geometric_metric_aggregation_blocks_zero_sensitivity_and_uncalibrated_crowns():
    """Review 4 H6: geometric intra-label blending (metric_aggregation='geometric') zeroes out
    0%-sensitivity (< threshold), 100%-FPR (>= threshold), and single-dead-label models while
    matching q_auroc**w_auroc * q_fbeta**w_fbeta on calibrated clinical models."""
    import json
    from pathlib import Path
    from campaign.manifest import build_manifest

    raw = json.loads((Path(__file__).resolve().parents[2] / "campaign" / "fixtures" / "testnet-cxr-002.json").read_text())
    raw["submission_fee"]["recipient"] = "5GYfPfFRQPaLytjCyT78X769ZU9xm5tL43dN11sknTiZx34a"
    manifest_geom = build_manifest(raw).pinned
    assert manifest_geom["scoring_rule"]["metric_aggregation"] == "geometric"

    raw_arith = json.loads(json.dumps(raw))
    raw_arith["scoring_rule"]["metric_aggregation"] = "arithmetic"
    manifest_arith = build_manifest(raw_arith).pinned
    assert "metric_aggregation" not in manifest_arith["scoring_rule"]

    labels = tuple(manifest_geom["labels"])
    items = []
    idx = 0
    for _ in range(50):
        items.append({"opaque_item_id": f"g{idx}", "labels_json": {l: 0 for l in labels}})
        idx += 1
    for lbl in labels:
        for _ in range(10):
            items.append({"opaque_item_id": f"g{idx}", "labels_json": {l: int(l == lbl) for l in labels}})
            idx += 1
    for pair in (("tuberculosis", "silicosis"), ("pneumonia", "fibrosis")):
        for _ in range(5):
            items.append({"opaque_item_id": f"g{idx}", "labels_json": {l: int(l in pair) for l in labels}})
            idx += 1

    # 1. Rank-perfect but 0%-sensitivity at threshold 0.20 (all probs in [0.001, 0.199]):
    #    arithmetic scores 0.60 (> 0.40 crown floor!), geometric scores 0.0.
    dead_below = {
        it["opaque_item_id"]: {l: (0.199 if it["labels_json"][l] else 0.001) for l in labels}
        for it in items
    }
    rep_dead_arith = compute_entry_quality(items=items, predictions_by_key=dead_below, key_field="opaque_item_id", manifest=manifest_arith)
    rep_dead_geom = compute_entry_quality(items=items, predictions_by_key=dead_below, key_field="opaque_item_id", manifest=manifest_geom)
    assert rep_dead_arith.quality == pytest.approx(0.6)
    assert rep_dead_geom.quality == 0.0
    for l in labels:
        assert rep_dead_geom.per_label[l]["q_auroc"] == 1.0
        assert rep_dead_geom.per_label[l]["q_fbeta"] == 0.0
        assert rep_dead_geom.per_label[l]["q"] == 0.0

    # 2. Symmetric 100%-FPR overflagger (all probs in [0.201, 0.999]): F2 = c0 -> q_fbeta = 0 -> Q = 0.0.
    all_above = {
        it["opaque_item_id"]: {l: (0.999 if it["labels_json"][l] else 0.201) for l in labels}
        for it in items
    }
    rep_above_geom = compute_entry_quality(items=items, predictions_by_key=all_above, key_field="opaque_item_id", manifest=manifest_geom)
    assert rep_above_geom.quality == 0.0

    # 3. Single dead head (3 calibrated perfect labels + 1 uncalibrated < 0.20 label):
    #    arithmetic allows Q = 0.6^(1/4) ~ 0.88; geometric zeroes overall Q = 0.0.
    one_dead = {
        it["opaque_item_id"]: {
            l: ((0.199 if it["labels_json"][l] else 0.001) if l == "tuberculosis" else (0.9 if it["labels_json"][l] else 0.05))
            for l in labels
        }
        for it in items
    }
    rep_one_arith = compute_entry_quality(items=items, predictions_by_key=one_dead, key_field="opaque_item_id", manifest=manifest_arith)
    rep_one_geom = compute_entry_quality(items=items, predictions_by_key=one_dead, key_field="opaque_item_id", manifest=manifest_geom)
    assert rep_one_arith.quality > 0.85
    assert rep_one_geom.quality == 0.0

    # 4. Realistic calibrated model (93.3% sensitivity, ~94% specificity on each label):
    #    exact match to q_auroc**0.6 * q_fbeta**0.4 and clears min_crown_quality = 0.40 cleanly.
    pos_seen = {l: 0 for l in labels}
    neg_seen = {l: 0 for l in labels}
    calibrated: dict[str, dict[str, float]] = {}
    for it in items:
        row: dict[str, float] = {}
        for l in labels:
            if it["labels_json"][l]:
                pos_seen[l] += 1
                row[l] = 0.10 if pos_seen[l] == 1 else 0.85
            else:
                neg_seen[l] += 1
                row[l] = 0.35 if neg_seen[l] <= 4 else 0.04
        calibrated[it["opaque_item_id"]] = row

    rep_cal = compute_entry_quality(items=items, predictions_by_key=calibrated, key_field="opaque_item_id", manifest=manifest_geom)
    assert rep_cal.quality > manifest_geom["scoring_rule"]["min_crown_quality"]
    for l in labels:
        d = rep_cal.per_label[l]
        assert 0.0 < d["q_auroc"] < 1.0
        assert 0.0 < d["q_fbeta"] < 1.0
        assert d["q"] == pytest.approx((d["q_auroc"] ** 0.6) * (d["q_fbeta"] ** 0.4), abs=1e-5)

    # 5. Round admission guard rejects unsupported metric_aggregation / label_aggregation fail-closed.
    from round.score import ensure_supported_scoring_rule

    assert ensure_supported_scoring_rule(manifest_geom["scoring_rule"]) == "weighted_quality_speed_cost_v2"
    with pytest.raises(ValueError, match="unsupported metric_aggregation"):
        ensure_supported_scoring_rule({**manifest_geom["scoring_rule"], "metric_aggregation": "harmonic"})
    with pytest.raises(ValueError, match="unsupported label_aggregation"):
        ensure_supported_scoring_rule({**manifest_geom["scoring_rule"], "label_aggregation": "harmonic"})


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
    from campaign.models import KNOWN_GPUS
    from radiant_sdk.validate import (
        APPROX_CPU_USD_PER_S,
        APPROX_MEMORY_USD_PER_GIB_S,
        APPROX_USD_PER_S,
        approx_sandbox_cost_usd,
    )
    from sandbox.pricing import (
        LOCKED_CPU_USD_PER_S,
        LOCKED_GPU_USD_PER_S,
        LOCKED_MEMORY_USD_PER_GIB_S,
        SANDBOX_CPU_MEM_MULTIPLIER,
    )

    assert normalize_observed_gpu("Tesla T4", "L40S") == "T4"
    assert normalize_observed_gpu("NVIDIA L40S", "T4") == "L40S"
    assert normalize_observed_gpu("NVIDIA A10", "T4") == "A10G"
    assert normalize_observed_gpu("NVIDIA A10G", "T4") == "A10G"
    assert normalize_observed_gpu("NVIDIA A100-SXM4-80GB", "T4") == "A100-80GB"
    assert normalize_observed_gpu(None, "T4") == "T4"
    assert normalize_observed_gpu(None, None) is None
    assert normalize_observed_gpu("Tesla T4", None) is None
    assert set(LOCKED_GPU_USD_PER_S) == set(KNOWN_GPUS)
    assert APPROX_USD_PER_S == LOCKED_GPU_USD_PER_S
    assert APPROX_CPU_USD_PER_S == LOCKED_CPU_USD_PER_S == 0.00003942
    assert APPROX_MEMORY_USD_PER_GIB_S == LOCKED_MEMORY_USD_PER_GIB_S == 0.00000667
    assert SANDBOX_CPU_MEM_MULTIPLIER == 3.0
    assert compute_cost_usd("T4", 100.0) == pytest.approx(0.0150)
    assert compute_cost_usd("L40S", 100.0) == pytest.approx(0.0553)
    assert compute_cost_usd("L40S", 100.0) > compute_cost_usd("T4", 100.0)
    # CPU-only (gpu=None) prices CPU + RAM only without modifying modal-sandbox-v2 gpu_usd_per_s.
    cpu_2c_2g = compute_cost_usd(None, 100.0, cpus=2, memory_mib=2048)
    assert cpu_2c_2g == approx_sandbox_cost_usd(None, 100.0, cpus=2, memory_mib=2048)
    assert cpu_2c_2g == pytest.approx(100.0 * (2 * 0.00003942 + 2 * 0.00000667))
    with pytest.raises(ValueError, match="unknown GPU tier"):
        compute_cost_usd("", 100.0, cpus=2, memory_mib=2048)
    # 3x Sandbox CPU and RAM materially affect cost and match SDK helper bit-for-bit.
    t4_4c_4g = compute_cost_usd("T4", 100.0, cpus=4, memory_mib=4096)
    t4_4c_32g = compute_cost_usd("T4", 100.0, cpus=4, memory_mib=32768)
    t4_8c_4g = compute_cost_usd("T4", 100.0, cpus=8, memory_mib=4096)
    assert t4_4c_4g == approx_sandbox_cost_usd("T4", 100.0, cpus=4, memory_mib=4096)
    assert t4_4c_4g == pytest.approx(100.0 * (0.000150 + 4 * 0.00003942 + 4 * 0.00000667))
    assert t4_4c_32g > t4_4c_4g
    assert t4_8c_4g > t4_4c_4g
    # Lower RAM yields a strictly higher relative cost_score for identical wall time and GPU/CPU.
    scored_ram = score_round_entries(
        [
            EntryMetrics(1, "leader", "scored", 0.8, 100.0, t4_4c_32g),
            EntryMetrics(2, "challenger", "scored", 0.8, 100.0, t4_4c_4g),
        ],
        DEFAULT_SCORING,
    )
    assert scored_ram[2].cost == pytest.approx(1.0)
    assert scored_ram[1].cost < 0.70
    assert scored_ram[2].final_score > scored_ram[1].final_score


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
    assert dec1.winner_submission_id == 13


# ── 8. Scoring v2: quality-gated S/C, spoiler protection, & min_crown_quality ─

V2_SCORING = {
    "name": "weighted_quality_speed_cost_v2",
    "metric": "auroc_fbeta",
    "weights": {"quality": 0.7, "speed": 0.15, "cost": 0.15},
    "overtake_epsilon": 0.01,
    "min_crown_quality": 0.25,
}


def test_v2_null_submission_scores_zero_and_does_not_spoil_gpu_leader():
    """G1 + spoiler regression: a Q=0 CPU null entry scores 0.0 and cannot crush a T4 leader's S/C."""
    entries = [
        # T4 GPU leader at Q=0.35 (which a null entry would dethrone under v1).
        EntryMetrics(submission_id=1, role="leader", status="scored", quality=0.35, eval_s=51.11, cost_usd=0.02663, commit_block=100),
        # Fast, ultra-cheap Q=0 null challenger (gpu=None, 1 CPU, 128 MiB).
        EntryMetrics(submission_id=2, role="challenger", status="scored", quality=0.0, eval_s=2.0, cost_usd=0.00008, commit_block=101),
    ]
    scored = score_round_entries(entries, V2_SCORING)
    # Null challenger gets final=0.0 and does not set min_t/min_c for qualified models.
    assert scored[2].final_score == 0.0
    assert scored[1].speed == pytest.approx(1.0)
    assert scored[1].cost == pytest.approx(1.0)
    assert scored[1].final_score == pytest.approx(0.35, abs=1e-6)

    decision = rank_round(entries, scored, overtake_epsilon=0.01, min_crown_quality=0.25)
    assert decision.status == "completed"
    assert not decision.overtaken
    assert decision.winner_submission_id == 1


def test_v2_null_and_subfloor_challengers_cannot_claim_vacant_or_crashed_crown():
    """Below-floor challengers cannot capture a vacant crown or overtake a crashed leader."""
    # Vacant crown with Q=0 null and Q=0.213 classical-CV (G2) challengers.
    vacant_entries = [
        EntryMetrics(submission_id=10, role="challenger", status="scored", quality=0.0, eval_s=2.0, cost_usd=0.00008, commit_block=100),
        EntryMetrics(submission_id=11, role="challenger", status="scored", quality=0.2133, eval_s=5.0, cost_usd=0.00020, commit_block=101),
    ]
    vacant_scored = score_round_entries(vacant_entries, V2_SCORING)
    assert vacant_scored[10].final_score == 0.0
    assert vacant_scored[11].final_score == pytest.approx(0.2133 * (0.7 + 0.15 * 0.4 + 0.15 * 0.4), abs=1e-5)
    vacant_dec = rank_round(vacant_entries, vacant_scored, overtake_epsilon=0.01, min_crown_quality=0.25)
    assert vacant_dec.status == "completed"
    assert not vacant_dec.overtaken
    assert vacant_dec.winner_submission_id is None
    assert vacant_dec.leader_quality is None

    # Historical v1 vacant (min_crown_quality=0.0) retains leader_quality=0.0 for R8 replay parity.
    v1_vacant_entries = [
        EntryMetrics(submission_id=12, role="challenger", status="failed", quality=0.0, eval_s=0.0, cost_usd=0.0, commit_block=100),
    ]
    v1_vacant_scored = score_round_entries(v1_vacant_entries, DEFAULT_SCORING)
    v1_vacant_dec = rank_round(v1_vacant_entries, v1_vacant_scored, overtake_epsilon=0.01)
    assert v1_vacant_dec.winner_submission_id is None
    assert v1_vacant_dec.leader_quality == 0.0

    # P1-6: Crashed or SCORE_DRIFT leader with only a sub-floor challenger -> junk does NOT take
    # the crown AND the crashed/drifting leader vacates the crown instead of retaining emissions.
    for bad_status in ("failed", "score_drift"):
        crashed_entries = [
            EntryMetrics(submission_id=20, role="leader", status=bad_status, quality=0.0, eval_s=5.0, cost_usd=0.005, commit_block=50),
            EntryMetrics(submission_id=21, role="challenger", status="scored", quality=0.20, eval_s=2.0, cost_usd=0.0001, commit_block=100),
        ]
        crashed_scored = score_round_entries(crashed_entries, V2_SCORING)
        crashed_dec = rank_round(crashed_entries, crashed_scored, overtake_epsilon=0.01, min_crown_quality=0.25)
        assert crashed_dec.status == "completed"
        assert not crashed_dec.overtaken
        assert crashed_dec.winner_submission_id is None
        assert crashed_dec.leader_quality is None
        assert crashed_dec.overtake_path == "vacated"

    # Crashed leader with a qualified challenger (Q >= 0.25) -> qualified challenger overtakes.
    crashed_entries.append(
        EntryMetrics(submission_id=22, role="challenger", status="scored", quality=0.40, eval_s=20.0, cost_usd=0.01, commit_block=101)
    )
    crashed_scored2 = score_round_entries(crashed_entries, V2_SCORING)
    crashed_dec2 = rank_round(crashed_entries, crashed_scored2, overtake_epsilon=0.01, min_crown_quality=0.25)
    assert crashed_dec2.status == "completed"
    assert crashed_dec2.overtaken
    assert crashed_dec2.winner_submission_id == 22


def test_v2_minimal_cv_at_floor_cannot_beat_modest_gpu_leader_while_strong_efficiency_still_wins():
    """G2 boundary & strong-model efficiency preservation under v2."""
    # Even a fast/cheap G2 entry barely clearing the 0.25 floor (final=0.250) loses to a Q=0.36 GPU leader.
    g2_entries = [
        EntryMetrics(submission_id=1, role="leader", status="scored", quality=0.36, eval_s=51.11, cost_usd=0.02663, commit_block=100),
        EntryMetrics(submission_id=2, role="challenger", status="scored", quality=0.25, eval_s=5.0, cost_usd=0.00020, commit_block=101),
    ]
    g2_scored = score_round_entries(g2_entries, V2_SCORING)
    assert g2_scored[2].final_score == pytest.approx(0.25, abs=1e-6)
    assert g2_scored[1].final_score > g2_scored[2].final_score
    g2_dec = rank_round(g2_entries, g2_scored, overtake_epsilon=0.01, min_crown_quality=0.25)
    assert not g2_dec.overtaken and g2_dec.winner_submission_id == 1

    # Among strong clinical models (Q=0.80 vs Q=0.82), 5x faster & cheaper still overtakes cleanly.
    strong_entries = [
        EntryMetrics(submission_id=10, role="leader", status="scored", quality=0.82, eval_s=50.0, cost_usd=0.025, commit_block=100),
        EntryMetrics(submission_id=11, role="challenger", status="scored", quality=0.80, eval_s=10.0, cost_usd=0.005, commit_block=101),
    ]
    strong_scored = score_round_entries(strong_entries, V2_SCORING)
    assert strong_scored[10].final_score == pytest.approx(0.82 * (0.7 + 0.15 * 0.2 + 0.15 * 0.2), abs=1e-5)
    assert strong_scored[11].final_score == pytest.approx(0.80 * 1.0, abs=1e-5)
    strong_dec = rank_round(strong_entries, strong_scored, overtake_epsilon=0.01, min_crown_quality=0.25)
    assert strong_dec.overtaken and strong_dec.winner_submission_id == 11


def test_score_round_entries_rejects_unknown_scoring_rule_name():
    from round.create import trigger_round

    entries = [EntryMetrics(submission_id=1, role="challenger", status="scored", quality=0.5, eval_s=5.0, cost_usd=0.01)]
    with pytest.raises(ValueError, match="unsupported scoring rule"):
        score_round_entries(entries, {"name": "weighted_quality_speed_cost_v99", "weights": {"quality": 0.7, "speed": 0.15, "cost": 0.15}})

    # trigger_round must also fail closed BEFORE claiming challengers or starting a round.
    class _StubConn:
        def __init__(self) -> None:
            self.queries: list[str] = []

        def execute(self, sql: str, params=()):
            self.queries.append(" ".join(sql.split()))
            class _C:
                def fetchone(self_inner):
                    if "FROM campaigns" in sql:
                        return {
                            "id": "cxr-v99",
                            "status": "open",
                            "manifest": {"scoring_rule": {"name": "weighted_quality_speed_cost_v99"}},
                        }
                    return None
            return _C()

    stub = _StubConn()
    with pytest.raises(ValueError, match="unsupported scoring rule"):
        trigger_round(stub, "cxr-v99", max_rounds_per_24h=1, seed_block=100, seed_block_hash="0x" + "a" * 64)
    assert not any("INSERT INTO rounds" in q for q in stub.queries)


def test_min_overtake_pauroc_gain_blocks_threshold_clone_without_shadowing_genuine_winner():
    from campaign.manifest import build_manifest
    from campaign.models import ManifestError
    from round.score import mean_eligible_auroc, min_overtake_pauroc_gain_for

    # fbeta-only manifests reject min_overtake_pauroc_gain; 0.0 is omitted from canonical manifest.
    base = {
        "campaign_id": "cxr-gate-test",
        "labels": ["tuberculosis"],
        "submission_fee": {"amount_tao": "0.01", "recipient": "5Dest"},
    }
    with pytest.raises(ManifestError, match="min_overtake_pauroc_gain"):
        build_manifest({**base, "scoring_rule": {"metric": "fbeta", "min_overtake_pauroc_gain": 0.01}})
    b_zero = build_manifest({**base, "scoring_rule": {"min_overtake_pauroc_gain": 0.0}})
    assert "min_overtake_pauroc_gain" not in b_zero.pinned["scoring_rule"]
    assert min_overtake_pauroc_gain_for(b_zero.pinned["scoring_rule"]) == 0.0

    # Weighted mean_eligible_auroc helper ignores excluded labels and respects weights.
    assert mean_eligible_auroc({
        "a": {"included": True, "auroc": 0.80, "weight": 1.0},
        "b": {"included": True, "auroc": 0.90, "weight": 3.0},
        "c": {"included": False, "auroc": 0.10, "weight": 1.0},
    }) == pytest.approx(0.875)

    rule = {
        "name": "weighted_quality_speed_cost_v2",
        "weights": {"quality": 0.7, "speed": 0.15, "cost": 0.15},
        "min_crown_quality": 0.4,
        "overtake_epsilon": 0.05,
        "min_overtake_pauroc_gain": 0.01,
    }
    leader = EntryMetrics(submission_id=1, role="leader", status="scored", quality=0.65, eval_s=10.0, cost_usd=0.01, commit_block=100, mean_auroc=0.85)
    # Threshold-jitter clone: higher Q & final_score (>1.05x) from threshold luck, but identical pAUROC (delta=0.000).
    clone = EntryMetrics(submission_id=2, role="challenger", status="scored", quality=0.73, eval_s=10.0, cost_usd=0.01, commit_block=110, mean_auroc=0.85)
    scored_clone_only = score_round_entries([leader, clone], rule)
    dec_blocked = rank_round(
        [leader, clone],
        scored_clone_only,
        overtake_epsilon=0.05,
        min_crown_quality=0.4,
        min_overtake_pauroc_gain=0.01,
    )
    assert dec_blocked.overtaken is False
    assert dec_blocked.winner_submission_id == 1

    # Even tiny positive settings (e.g. 1e-9) must still reject equal-AUROC clones (delta == 0.0),
    # while 0.0 preserves the bypass.
    dec_tiny_pos = rank_round(
        [leader, clone],
        scored_clone_only,
        overtake_epsilon=0.05,
        min_crown_quality=0.4,
        min_overtake_pauroc_gain=1e-9,
    )
    assert dec_tiny_pos.overtaken is False
    assert dec_tiny_pos.winner_submission_id == 1
    dec_zero_gate = rank_round(
        [leader, clone],
        scored_clone_only,
        overtake_epsilon=0.05,
        min_crown_quality=0.4,
        min_overtake_pauroc_gain=0.0,
    )
    assert dec_zero_gate.overtaken is True
    assert dec_zero_gate.winner_submission_id == 2

    # Adding a genuine challenger (slightly lower final_score than clone, but >1.05x leader AND delta pAUROC=+0.015):
    # clone must NOT shadow the genuine challenger.
    genuine = EntryMetrics(submission_id=3, role="challenger", status="scored", quality=0.70, eval_s=10.0, cost_usd=0.01, commit_block=120, mean_auroc=0.865)
    scored_both = score_round_entries([leader, clone, genuine], rule)
    dec_genuine = rank_round(
        [leader, clone, genuine],
        scored_both,
        overtake_epsilon=0.05,
        min_crown_quality=0.4,
        min_overtake_pauroc_gain=0.01,
    )
    assert dec_genuine.overtaken is True
    assert dec_genuine.winner_submission_id == 3

    # Vacant crown and crashed leader still allow overtaking without a leader pAUROC baseline.
    crashed_leader = EntryMetrics(submission_id=1, role="leader", status="failed", quality=0.0, eval_s=0.0, cost_usd=0.0, commit_block=100, mean_auroc=None)
    scored_crash = score_round_entries([crashed_leader, clone], rule)
    dec_crash = rank_round(
        [crashed_leader, clone],
        scored_crash,
        overtake_epsilon=0.05,
        min_crown_quality=0.4,
        min_overtake_pauroc_gain=0.01,
    )
    assert dec_crash.overtaken is True
    assert dec_crash.winner_submission_id == 2


def test_log_ratio_efficiency_scaling_compresses_extreme_cost_gaps_and_guards_unknown():
    import math
    from round.score import ensure_supported_scoring_rule

    rule_log = {
        "name": "weighted_quality_speed_cost_v2",
        "efficiency_scaling": "log_ratio",
        "min_crown_quality": 0.4,
        "weights": {"quality": 0.70, "speed": 0.15, "cost": 0.15},
    }
    rule_lin = {
        "name": "weighted_quality_speed_cost_v2",
        "min_crown_quality": 0.4,
        "weights": {"quality": 0.70, "speed": 0.15, "cost": 0.15},
    }

    # Fast CPU model (Q=0.48, 4.8s, $0.00022) vs much stronger GPU model (Q=0.65, 25s, $0.017)
    cpu_entry = EntryMetrics(submission_id=1, role="leader", status="scored", quality=0.48, eval_s=4.8, cost_usd=0.00022)
    gpu_entry = EntryMetrics(submission_id=2, role="challenger", status="scored", quality=0.65, eval_s=25.0, cost_usd=0.017)
    # Sub-floor fast entry (Q=0.20 < 0.40) faster than anchor should clamp to S=1.0, C=1.0 without becoming anchor
    sub_floor = EntryMetrics(submission_id=3, role="challenger", status="scored", quality=0.20, eval_s=1.0, cost_usd=0.00005)

    scored_log = score_round_entries([cpu_entry, gpu_entry, sub_floor], rule_log)
    scored_lin = score_round_entries([cpu_entry, gpu_entry, sub_floor], rule_lin)

    # Anchor gets S=1.0, C=1.0; sub-floor faster entry clamps at 1.0
    assert scored_log[1].speed == 1.0 and scored_log[1].cost == 1.0
    assert scored_log[3].speed == 1.0 and scored_log[3].cost == 1.0

    expected_s = 1.0 / (1.0 + math.log(25.0 / 4.8))
    expected_c = 1.0 / (1.0 + math.log(0.017 / 0.00022))
    assert scored_log[2].speed == pytest.approx(expected_s, abs=1e-5)
    assert scored_log[2].cost == pytest.approx(expected_c, abs=1e-5)

    # Under linear scaling, CPU (0.480) beats GPU (0.475); under log_ratio, GPU (0.511) cleanly beats CPU (0.480)
    assert scored_lin[2].final_score < scored_lin[1].final_score
    assert scored_log[2].final_score > scored_log[1].final_score * 1.05

    # Unknown efficiency_scaling fails closed
    assert ensure_supported_scoring_rule(rule_log) == "weighted_quality_speed_cost_v2"
    with pytest.raises(ValueError, match="unsupported efficiency_scaling"):
        ensure_supported_scoring_rule({**rule_log, "efficiency_scaling": "harmonic"})

