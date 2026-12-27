"""P1 clinical overtake hardening, dynamic anchor pool, and manifest validation tests."""

from __future__ import annotations

import copy
import hashlib
from pathlib import Path
from typing import Any

import pytest

from campaign import store as campaign_store
from campaign.manifest import build_manifest, load_manifest_file
from campaign.models import ManifestError
from round.quality import compute_entry_quality
from round.rank import rank_round
from round.score import (
    EntryMetrics,
    anchor_quality_margin_for,
    clinical_overtake_quality_only_for,
    efficiency_overtake_for,
    eligible_label_aurocs,
    eligible_label_qualities,
    mean_eligible_auroc,
    min_crown_quality_for,
    min_overtake_error_reduction_for,
    min_overtake_pauroc_gain_for,
    require_non_regressing_quality_for,
    score_round_entries,
)
from sandbox.pricing import CURRENT_PRICING_VERSION, compute_cost_usd
from scripts import auditor

REPO = Path(__file__).resolve().parents[2]
FIXTURE_002 = REPO / "campaign" / "fixtures" / "testnet-cxr-002.json"


def _minimal_manifest(**scoring_overrides: Any) -> dict[str, Any]:
    return {
        "campaign_id": "cxr-p1-test",
        "labels": ["tuberculosis", "pneumonia"],
        "scoring_rule": scoring_overrides,
        "submission_fee": {"amount_tao": "0.01", "recipient": "5Dest"},
    }


def test_manifest_validation_for_anchor_quality_margin_and_efficiency_overtake():
    # Omitted by default on v2 so legacy hashes stay intact.
    base = build_manifest(_minimal_manifest())
    assert "require_non_regressing_quality" not in base.pinned["scoring_rule"]
    assert "anchor_quality_margin" not in base.pinned["scoring_rule"]
    assert "efficiency_overtake" not in base.pinned["scoring_rule"]
    assert require_non_regressing_quality_for(base.pinned["scoring_rule"]) is False
    assert anchor_quality_margin_for(base.pinned["scoring_rule"]) is None
    assert efficiency_overtake_for(base.pinned["scoring_rule"]) is None

    # Explicit false is also omitted from canonical manifest.
    base_false = build_manifest(_minimal_manifest(require_non_regressing_quality=False))
    assert base_false.manifest_hash == base.manifest_hash

    # Valid v2 configuration with all options.
    built = build_manifest(
        _minimal_manifest(
            min_overtake_pauroc_gain=0.025,
            require_non_regressing_quality=True,
            anchor_quality_margin=0.05,
            efficiency_overtake={
                "min_speedup_ratio": 2.0,
                "min_cost_reduction_ratio": 2.0,
                "max_quality_drop": 0.003,
                "max_pauroc_drop": 0.003,
            },
        )
    )
    sr = built.pinned["scoring_rule"]
    assert sr["require_non_regressing_quality"] is True
    assert sr["anchor_quality_margin"] == 0.05
    assert sr["efficiency_overtake"] == {
        "min_speedup_ratio": 2.0,
        "min_cost_reduction_ratio": 2.0,
        "max_quality_drop": 0.003,
        "max_pauroc_drop": 0.003,
    }
    assert built.manifest_hash != base.manifest_hash

    # Rejected on v1 or non-boolean.
    with pytest.raises(ManifestError, match="require_non_regressing_quality"):
        build_manifest(_minimal_manifest(name="weighted_quality_speed_cost_v1", require_non_regressing_quality=True))
    with pytest.raises(ManifestError, match="require_non_regressing_quality"):
        build_manifest(_minimal_manifest(require_non_regressing_quality="yes"))

    # Rejected on v1.
    with pytest.raises(ManifestError, match="anchor_quality_margin"):
        build_manifest(_minimal_manifest(name="weighted_quality_speed_cost_v1", anchor_quality_margin=0.05))
    with pytest.raises(ManifestError, match="efficiency_overtake"):
        build_manifest(
            _minimal_manifest(
                name="weighted_quality_speed_cost_v1",
                min_overtake_pauroc_gain=0.025,
                efficiency_overtake={"min_speedup_ratio": 2.0, "min_cost_reduction_ratio": 2.0},
            )
        )

    # efficiency_overtake requires min_overtake_pauroc_gain > 0 and both ratios > 1.
    with pytest.raises(ManifestError, match="min_overtake_pauroc_gain"):
        build_manifest(
            _minimal_manifest(
                efficiency_overtake={"min_speedup_ratio": 2.0, "min_cost_reduction_ratio": 2.0}
            )
        )
    with pytest.raises(ManifestError, match="requires both"):
        build_manifest(
            _minimal_manifest(
                min_overtake_pauroc_gain=0.025,
                efficiency_overtake={"min_speedup_ratio": 2.0},
            )
        )
    for bad_ratio in (1.0, 0.5, 101.0, True):
        with pytest.raises(ManifestError, match="min_speedup_ratio"):
            build_manifest(
                _minimal_manifest(
                    min_overtake_pauroc_gain=0.025,
                    efficiency_overtake={"min_speedup_ratio": bad_ratio, "min_cost_reduction_ratio": 2.0},
                )
            )
    for bad_drop in (-0.001, 0.06, True):
        with pytest.raises(ManifestError, match="max_quality_drop"):
            build_manifest(
                _minimal_manifest(
                    min_overtake_pauroc_gain=0.025,
                    efficiency_overtake={
                        "min_speedup_ratio": 2.0,
                        "min_cost_reduction_ratio": 2.0,
                        "max_quality_drop": bad_drop,
                    },
                )
            )
    for bad_drop in (-0.001, 0.11, True):
        with pytest.raises(ManifestError, match="max_label_pauroc_drop"):
            build_manifest(
                _minimal_manifest(
                    min_overtake_pauroc_gain=0.025,
                    efficiency_overtake={
                        "min_speedup_ratio": 2.0,
                        "min_cost_reduction_ratio": 2.0,
                        "max_label_pauroc_drop": bad_drop,
                    },
                )
            )
        with pytest.raises(ManifestError, match="max_label_q_drop"):
            build_manifest(
                _minimal_manifest(
                    min_overtake_pauroc_gain=0.025,
                    efficiency_overtake={
                        "min_speedup_ratio": 2.0,
                        "min_cost_reduction_ratio": 2.0,
                        "max_label_q_drop": bad_drop,
                    },
                )
            )
    built_per_lbl = build_manifest(
        _minimal_manifest(
            min_overtake_pauroc_gain=0.025,
            efficiency_overtake={
                "min_speedup_ratio": 2.0,
                "min_cost_reduction_ratio": 2.0,
                "max_quality_drop": 0.003,
                "max_pauroc_drop": 0.003,
                "max_label_pauroc_drop": 0.005,
                "max_label_q_drop": 0.015,
            },
        )
    )
    assert built_per_lbl.pinned["scoring_rule"]["efficiency_overtake"]["max_label_pauroc_drop"] == 0.005
    assert built_per_lbl.pinned["scoring_rule"]["efficiency_overtake"]["max_label_q_drop"] == 0.015

    for bad_margin in (-0.01, 1.01, True, "0.05"):
        with pytest.raises(ManifestError, match="anchor_quality_margin"):
            build_manifest(_minimal_manifest(anchor_quality_margin=bad_margin))


def test_dynamic_anchor_pool_blocks_low_quality_fast_cpu_decoy():
    rule = load_manifest_file(FIXTURE_002).pinned["scoring_rule"]
    assert rule["anchor_quality_margin"] == 0.003
    assert rule["weights"] == {"quality": 0.9, "speed": 0.05, "cost": 0.05}
    assert rule["overtake_epsilon"] == 0.03

    # Case 1: Active leader (Q=0.72, L40S 25s, $0.017) + decoy fast CPU (Q=0.405, 1.5s, $0.0001).
    # Anchor floor = max(0.40, 0.72 - 0.003) = 0.717 -> decoy is excluded from anchor pool!
    leader = EntryMetrics(1, "leader", "scored", quality=0.72, eval_s=25.0, cost_usd=0.017, commit_block=100, mean_auroc=0.86)
    decoy = EntryMetrics(2, "challenger", "scored", quality=0.405, eval_s=1.5, cost_usd=0.0001, commit_block=110, mean_auroc=0.75)
    scored = score_round_entries([leader, decoy], rule)
    assert scored[1].speed == pytest.approx(1.0)
    assert scored[1].cost == pytest.approx(1.0)
    assert scored[1].final_score == pytest.approx(0.72)
    # Decoy is faster than anchor, so S and C clamp at 1.0 rather than >1.0.
    assert scored[2].speed == pytest.approx(1.0)
    assert scored[2].cost == pytest.approx(1.0)
    assert scored[2].final_score == pytest.approx(0.405)

    # Case 2: Vacant crown — strong L40S (Q=0.72, 25s, $0.017) vs weaker fast CPU (Q=0.58, 2s, $0.0002).
    # ref_Q = max(qualified Q) = 0.72 -> anchor_floor = 0.67 -> Q=0.58 is excluded from anchor pool,
    # AND even if margin were wide (0.20), 0.85/0.075/0.075 + log_ratio ensures Q=0.72 still wins!
    c_strong = EntryMetrics(10, "challenger", "scored", quality=0.72, eval_s=25.0, cost_usd=0.017, commit_block=200, mean_auroc=0.86)
    c_fast_weak = EntryMetrics(11, "challenger", "scored", quality=0.58, eval_s=2.0, cost_usd=0.0002, commit_block=201, mean_auroc=0.81)
    vacant_scored = score_round_entries([c_strong, c_fast_weak], rule)
    assert vacant_scored[10].speed == pytest.approx(1.0)
    assert vacant_scored[10].cost == pytest.approx(1.0)
    assert vacant_scored[10].final_score == pytest.approx(0.72)
    vacant_dec = rank_round(
        [c_strong, c_fast_weak],
        vacant_scored,
        overtake_epsilon=rule["overtake_epsilon"],
        min_crown_quality=min_crown_quality_for(rule),
        min_overtake_pauroc_gain=min_overtake_pauroc_gain_for(rule),
        efficiency_overtake=efficiency_overtake_for(rule),
    )
    assert vacant_dec.overtaken is True
    assert vacant_dec.winner_submission_id == 10

    # Even with a wide margin that includes c_fast_weak in the anchor pool, 0.90/0.05/0.05 keeps Q=0.72 ahead.
    wide_rule = {**rule, "anchor_quality_margin": 0.20}
    wide_scored = score_round_entries([c_strong, c_fast_weak], wide_rule)
    assert wide_scored[10].final_score > wide_scored[11].final_score


def test_tight_anchor_margin_blocks_sybil_spoiler_while_preserving_path2_quantization():
    """P1/HIGH-1 regression: tightening anchor_quality_margin to 0.003 (matching
    efficiency_overtake.max_quality_drop) prevents a weaker fast-CPU companion
    spoiler (e.g. Q=0.651 vs leader Q=0.70) from collapsing leader S/C anchors
    to help a slower challenger overtake, while still allowing a legitimate
    Path-2 quantized challenger (Q=0.697, 2x faster & 2x cheaper) to anchor and win.
    """
    rule = load_manifest_file(FIXTURE_002).pinned["scoring_rule"]
    assert rule["anchor_quality_margin"] == 0.003
    lbls = ("fibrosis", "pneumonia", "silicosis", "tuberculosis")

    leader = EntryMetrics(
        1, "leader", "scored", quality=0.70, eval_s=10.0, cost_usd=0.005, commit_block=100,
        mean_auroc=0.85, label_aurocs={l: 0.85 for l in lbls}, label_qualities={l: 0.70 for l in lbls},
    )
    slow_challenger = EntryMetrics(
        2, "challenger", "scored", quality=0.73, eval_s=40.0, cost_usd=0.030, commit_block=101,
        mean_auroc=0.88, label_aurocs={l: 0.88 for l in lbls}, label_qualities={l: 0.73 for l in lbls},
    )
    sybil_spoiler = EntryMetrics(
        3, "challenger", "scored", quality=0.651, eval_s=0.5, cost_usd=0.0001, commit_block=102,
        mean_auroc=0.82, label_aurocs={l: 0.82 for l in lbls}, label_qualities={l: 0.651 for l in lbls},
    )

    # 1) Under testnet-cxr-002 (margin=0.003), spoiler Q=0.651 is excluded from anchor_pool
    #    (anchor_floor = 0.697), so leader retains S=1.0, C=1.0 and defends cleanly.
    entries_with_spoiler = [leader, slow_challenger, sybil_spoiler]
    scored = score_round_entries(entries_with_spoiler, rule)
    assert scored[1].speed == pytest.approx(1.0)
    assert scored[1].cost == pytest.approx(1.0)
    dec = rank_round(
        entries_with_spoiler,
        scored,
        overtake_epsilon=rule["overtake_epsilon"],
        min_crown_quality=min_crown_quality_for(rule),
        min_overtake_pauroc_gain=min_overtake_pauroc_gain_for(rule),
        require_non_regressing_quality=require_non_regressing_quality_for(rule),
        efficiency_overtake=efficiency_overtake_for(rule),
    )
    assert dec.overtaken is False
    assert dec.winner_submission_id == 1

    # 2) Structural P1-3 guard: even under a wider margin (0.05), overtake-ineligible spoilers
    #    cannot enter anchor_pool and poison leader S/C anchors.
    old_wide = {**rule, "anchor_quality_margin": 0.05}
    old_scored = score_round_entries(entries_with_spoiler, old_wide)
    assert old_scored[1].speed == pytest.approx(1.0)
    assert old_scored[1].cost == pytest.approx(1.0)
    old_dec = rank_round(
        entries_with_spoiler,
        old_scored,
        overtake_epsilon=old_wide["overtake_epsilon"],
        min_crown_quality=min_crown_quality_for(old_wide),
        min_overtake_pauroc_gain=min_overtake_pauroc_gain_for(old_wide),
        require_non_regressing_quality=require_non_regressing_quality_for(old_wide),
        efficiency_overtake=efficiency_overtake_for(old_wide),
    )
    assert old_dec.overtaken is False
    assert old_dec.winner_submission_id == 1

    # 2b) P1-3 within-0.003 per-label-guard spoiler defense: a fast spoiler within 0.003 of leader Q
    #     that intentionally drops one label's pAUROC beyond max_label_pauroc_drop (0.005) cannot win
    #     itself and MUST NOT poison anchor_pool to block a legitimate 2x Path-2 or Path-1 challenger.
    legit_p2 = EntryMetrics(
        5, "challenger", "scored", quality=0.70, eval_s=5.0, cost_usd=0.0025, commit_block=104,
        mean_auroc=0.85, label_aurocs={l: 0.85 for l in lbls}, label_qualities={l: 0.70 for l in lbls},
    )
    bad_lbl_aucs = {l: 0.852 for l in lbls}
    bad_lbl_aucs["tuberculosis"] = 0.840  # drops -0.010 > max_label_pauroc_drop (0.005)
    tight_spoiler = EntryMetrics(
        6, "challenger", "scored", quality=0.6971, eval_s=0.5, cost_usd=0.0001, commit_block=105,
        mean_auroc=0.849, label_aurocs=bad_lbl_aucs, label_qualities={l: 0.6971 for l in lbls},
    )
    p2_scored = score_round_entries([leader, legit_p2, tight_spoiler], rule)
    assert p2_scored[5].speed == pytest.approx(1.0)
    assert p2_scored[5].cost == pytest.approx(1.0)
    p2_dec = rank_round(
        [leader, legit_p2, tight_spoiler],
        p2_scored,
        overtake_epsilon=rule["overtake_epsilon"],
        min_crown_quality=min_crown_quality_for(rule),
        min_overtake_pauroc_gain=min_overtake_pauroc_gain_for(rule),
        require_non_regressing_quality=require_non_regressing_quality_for(rule),
        efficiency_overtake=efficiency_overtake_for(rule),
    )
    assert p2_dec.overtaken is True
    assert p2_dec.winner_submission_id == 5
    assert p2_dec.overtake_path == "efficiency"

    # 3) Legitimate Path-2 quantization upgrade at the max allowed quality drop (Q=0.697 = 0.70 - 0.003,
    #    2x faster & 2x cheaper) stays inside anchor_pool and overtakes cleanly.
    quantized = EntryMetrics(
        4, "challenger", "scored", quality=0.697, eval_s=5.0, cost_usd=0.0025, commit_block=103,
        mean_auroc=0.848, label_aurocs={l: 0.848 for l in lbls}, label_qualities={l: 0.697 for l in lbls},
    )
    q_scored = score_round_entries([leader, quantized], rule)
    assert q_scored[4].speed == pytest.approx(1.0)
    assert q_scored[4].cost == pytest.approx(1.0)
    assert q_scored[1].speed < 0.60
    q_dec = rank_round(
        [leader, quantized],
        q_scored,
        overtake_epsilon=rule["overtake_epsilon"],
        min_crown_quality=min_crown_quality_for(rule),
        min_overtake_pauroc_gain=min_overtake_pauroc_gain_for(rule),
        require_non_regressing_quality=require_non_regressing_quality_for(rule),
        efficiency_overtake=efficiency_overtake_for(rule),
    )
    assert q_dec.overtaken is True
    assert q_dec.winner_submission_id == 4


def test_two_path_overtake_blocks_broken_f2_fast_challenger_and_allows_clinical_or_quantized():
    rule = load_manifest_file(FIXTURE_002).pinned["scoring_rule"]
    eps = float(rule["overtake_epsilon"])
    min_q = min_crown_quality_for(rule)
    min_pauroc = min_overtake_pauroc_gain_for(rule)
    min_err_red = min_overtake_error_reduction_for(rule)
    clin_q_only = clinical_overtake_quality_only_for(rule)
    req_non_reg = require_non_regressing_quality_for(rule)
    eff_ot = efficiency_overtake_for(rule)
    assert min_pauroc == 0.05
    assert min_err_red == 0.7
    assert clin_q_only is True
    assert req_non_reg is True
    assert eff_ot is not None

    base_lbl_aucs = {"fibrosis": 0.86, "pneumonia": 0.86, "silicosis": 0.86, "tuberculosis": 0.86}
    base_lbl_qs = {"fibrosis": 0.72, "pneumonia": 0.72, "silicosis": 0.72, "tuberculosis": 0.72}
    leader = EntryMetrics(
        submission_id=1,
        role="leader",
        status="scored",
        quality=0.72,
        eval_s=30.0,
        cost_usd=0.020,
        commit_block=100,
        mean_auroc=0.86,
        label_aurocs=base_lbl_aucs,
        label_qualities=base_lbl_qs,
    )

    # 1. Broken-F2 fast challenger: higher pAUROC (+0.06 >= 0.05) and 10x faster/100x cheaper,
    #    but regresses overall clinical quality Q (0.68 < 0.72). MUST be blocked on BOTH paths!
    broken_f2 = EntryMetrics(
        submission_id=2,
        role="challenger",
        status="scored",
        quality=0.68,
        eval_s=3.0,
        cost_usd=0.0002,
        commit_block=110,
        mean_auroc=0.92,
    )
    # Even under aggressive v2 weights and wide anchor margin, P1-3 excludes broken_f2 from
    # anchor_pool because it fails both Path 1 (Q < leader.Q) and Path 2 (Q < leader.Q - 0.003).
    agg_rule = {**rule, "weights": {"quality": 0.70, "speed": 0.15, "cost": 0.15}, "anchor_quality_margin": 0.10}
    sc_broken = score_round_entries([leader, broken_f2], agg_rule)
    assert sc_broken[1].speed == pytest.approx(1.0)
    assert sc_broken[1].cost == pytest.approx(1.0)
    dec_broken = rank_round(
        [leader, broken_f2],
        sc_broken,
        overtake_epsilon=eps,
        min_crown_quality=min_q,
        min_overtake_pauroc_gain=min_pauroc,
        require_non_regressing_quality=req_non_reg,
        efficiency_overtake=eff_ot,
    )
    assert dec_broken.overtaken is False
    assert dec_broken.winner_submission_id == 1

    # Frozen pre-PR#87 manifests (min_overtake_pauroc_gain > 0 WITHOUT require_non_regressing_quality
    # or clinical_overtake_quality_only) preserve exact historical replay semantics.
    legacy_rule = {
        **agg_rule,
        "require_non_regressing_quality": False,
        "clinical_overtake_quality_only": False,
        "min_overtake_error_reduction": None,
        "min_overtake_pauroc_gain": 0.01,
        "efficiency_overtake": None,
    }
    sc_legacy = score_round_entries([leader, broken_f2], legacy_rule)
    assert sc_legacy[2].final_score > sc_legacy[1].final_score * (1.0 + eps)
    dec_legacy_replay = rank_round(
        [leader, broken_f2],
        sc_legacy,
        overtake_epsilon=eps,
        min_crown_quality=min_q,
        min_overtake_pauroc_gain=0.01,
        require_non_regressing_quality=False,
        efficiency_overtake=None,
    )
    assert dec_legacy_replay.overtaken is True
    assert dec_legacy_replay.winner_submission_id == 2

    # 2. Path 1 — Clinical Upgrade: at leader pAUROC=0.86, min(0.05, 0.70*0.14)=0.05, so
    #    delta pAUROC = +0.049 (< 0.05) is blocked while +0.05 with Q > leader.Q overtakes!
    near_miss = EntryMetrics(3, "challenger", "scored", quality=0.77, eval_s=30.0, cost_usd=0.020, commit_block=111, mean_auroc=0.909)
    sc_near = score_round_entries([leader, near_miss], rule)
    dec_near = rank_round(
        [leader, near_miss],
        sc_near,
        overtake_epsilon=eps,
        min_crown_quality=min_q,
        min_overtake_pauroc_gain=min_pauroc,
        min_overtake_error_reduction=min_err_red,
        clinical_overtake_quality_only=clin_q_only,
        require_non_regressing_quality=req_non_reg,
        efficiency_overtake=eff_ot,
    )
    assert dec_near.overtaken is False

    genuine = EntryMetrics(4, "challenger", "scored", quality=0.77, eval_s=30.0, cost_usd=0.020, commit_block=112, mean_auroc=0.91)
    sc_gen = score_round_entries([leader, genuine], rule)
    dec_gen = rank_round(
        [leader, genuine],
        sc_gen,
        overtake_epsilon=eps,
        min_crown_quality=min_q,
        min_overtake_pauroc_gain=min_pauroc,
        min_overtake_error_reduction=min_err_red,
        clinical_overtake_quality_only=clin_q_only,
        require_non_regressing_quality=req_non_reg,
        efficiency_overtake=eff_ot,
    )
    assert dec_gen.overtaken is True
    assert dec_gen.winner_submission_id == 4

    # 3. Path 2 — Quantization / Efficiency Upgrade:
    #    FP8/TensorRT optimized leader: 3x faster (10s vs 30s) & 6.7x cheaper ($0.003 vs $0.020),
    #    tiny quantization noise (delta Q = -0.002, delta pAUROC = -0.002, per-label drops within guard).
    quantized = EntryMetrics(
        5,
        "challenger",
        "scored",
        quality=0.718,
        eval_s=10.0,
        cost_usd=0.003,
        commit_block=115,
        mean_auroc=0.858,
        label_aurocs={"fibrosis": 0.858, "pneumonia": 0.859, "silicosis": 0.857, "tuberculosis": 0.858},
        label_qualities={"fibrosis": 0.718, "pneumonia": 0.720, "silicosis": 0.716, "tuberculosis": 0.718},
    )
    sc_quant = score_round_entries([leader, quantized], rule)
    assert sc_quant[5].final_score > sc_quant[1].final_score * (1.0 + eps)
    dec_quant = rank_round(
        [leader, quantized],
        sc_quant,
        overtake_epsilon=eps,
        min_crown_quality=min_q,
        min_overtake_pauroc_gain=min_pauroc,
        require_non_regressing_quality=req_non_reg,
        efficiency_overtake=eff_ot,
    )
    assert dec_quant.overtaken is True
    assert dec_quant.winner_submission_id == 5

    # Path 2 per-label regression guard: noisy clone that masks a -0.02 pAUROC drop on TB behind
    # +0.02 on pneumonia (same aggregate Q & mean pAUROC!) MUST be blocked.
    masked_pauroc = EntryMetrics(
        51,
        "challenger",
        "scored",
        quality=0.720,
        eval_s=10.0,
        cost_usd=0.003,
        commit_block=115,
        mean_auroc=0.860,
        label_aurocs={"fibrosis": 0.860, "pneumonia": 0.880, "silicosis": 0.860, "tuberculosis": 0.840},
        label_qualities=base_lbl_qs,
    )
    sc_mp = score_round_entries([leader, masked_pauroc], rule)
    dec_mp = rank_round(
        [leader, masked_pauroc],
        sc_mp,
        overtake_epsilon=eps,
        min_crown_quality=min_q,
        min_overtake_pauroc_gain=min_pauroc,
        require_non_regressing_quality=req_non_reg,
        efficiency_overtake=eff_ot,
    )
    assert dec_mp.overtaken is False

    # Path 2 per-label q guard: masking a -0.025 q drop on silicosis behind +0.025 on fibrosis MUST be blocked.
    masked_q = EntryMetrics(
        52,
        "challenger",
        "scored",
        quality=0.720,
        eval_s=10.0,
        cost_usd=0.003,
        commit_block=115,
        mean_auroc=0.860,
        label_aurocs=base_lbl_aucs,
        label_qualities={"fibrosis": 0.745, "pneumonia": 0.720, "silicosis": 0.695, "tuberculosis": 0.720},
    )
    sc_mq = score_round_entries([leader, masked_q], rule)
    dec_mq = rank_round(
        [leader, masked_q],
        sc_mq,
        overtake_epsilon=eps,
        min_crown_quality=min_q,
        min_overtake_pauroc_gain=min_pauroc,
        require_non_regressing_quality=req_non_reg,
        efficiency_overtake=eff_ot,
    )
    assert dec_mq.overtaken is False

    # Missing per-label metrics on challenger must fail closed when per-label guards are configured.
    missing_lbl = EntryMetrics(
        53, "challenger", "scored", quality=0.720, eval_s=10.0, cost_usd=0.003, commit_block=115, mean_auroc=0.860
    )
    sc_ml = score_round_entries([leader, missing_lbl], rule)
    dec_ml = rank_round(
        [leader, missing_lbl],
        sc_ml,
        overtake_epsilon=eps,
        min_crown_quality=min_q,
        min_overtake_pauroc_gain=min_pauroc,
        require_non_regressing_quality=req_non_reg,
        efficiency_overtake=eff_ot,
    )
    assert dec_ml.overtaken is False

    # Path 2 must reject if speedup & cost reduction are < 2.0x (e.g. 1.8x faster, 1.8x cheaper).
    too_small_speedup = EntryMetrics(6, "challenger", "scored", quality=0.72, eval_s=16.7, cost_usd=0.0112, commit_block=116, mean_auroc=0.86)
    sc_small = score_round_entries([leader, too_small_speedup], rule)
    dec_small = rank_round(
        [leader, too_small_speedup],
        sc_small,
        overtake_epsilon=eps,
        min_crown_quality=min_q,
        min_overtake_pauroc_gain=min_pauroc,
        require_non_regressing_quality=req_non_reg,
        efficiency_overtake=eff_ot,
    )
    assert dec_small.overtaken is False

    # Path 2 must reject if quality drops beyond max_quality_drop (0.005 > 0.003) even with 5x speedup.
    too_much_drop = EntryMetrics(7, "challenger", "scored", quality=0.715, eval_s=6.0, cost_usd=0.002, commit_block=117, mean_auroc=0.859)
    sc_drop = score_round_entries([leader, too_much_drop], rule)
    dec_drop = rank_round(
        [leader, too_much_drop],
        sc_drop,
        overtake_epsilon=eps,
        min_crown_quality=min_q,
        min_overtake_pauroc_gain=min_pauroc,
        require_non_regressing_quality=req_non_reg,
        efficiency_overtake=eff_ot,
    )
    assert dec_drop.overtaken is False

    # Path 2 must reject if pAUROC drops beyond max_pauroc_drop (0.005 > 0.003) even if Q stayed equal.
    pauroc_drop = EntryMetrics(8, "challenger", "scored", quality=0.72, eval_s=6.0, cost_usd=0.002, commit_block=118, mean_auroc=0.855)
    sc_pdrop = score_round_entries([leader, pauroc_drop], rule)
    dec_pdrop = rank_round(
        [leader, pauroc_drop],
        sc_pdrop,
        overtake_epsilon=eps,
        min_crown_quality=min_q,
        min_overtake_pauroc_gain=min_pauroc,
        require_non_regressing_quality=req_non_reg,
        efficiency_overtake=eff_ot,
    )
    assert dec_pdrop.overtaken is False

    # Even when min_overtake_pauroc_gain == 0.0 (with require_non_regressing_quality=True and
    # efficiency_overtake configured), Path 2 MUST still enforce max_pauroc_drop whenever both
    # entries have mean_auroc values (e.g. leader 0.86 vs challenger 0.80 -> drop 0.06 > 0.003).
    pauroc_drop_no_gain = EntryMetrics(
        9, "challenger", "scored", quality=0.718, eval_s=10.0, cost_usd=0.003, commit_block=119, mean_auroc=0.80
    )
    sc_pdrop_ng = score_round_entries([leader, pauroc_drop_no_gain], rule)
    dec_pdrop_ng = rank_round(
        [leader, pauroc_drop_no_gain],
        sc_pdrop_ng,
        overtake_epsilon=eps,
        min_crown_quality=min_q,
        min_overtake_pauroc_gain=0.0,
        require_non_regressing_quality=True,
        efficiency_overtake=eff_ot,
    )
    assert dec_pdrop_ng.overtaken is False

    # Missing per-label aurocs when mean_auroc IS present must fail closed on Path 2
    # even if min_overtake_pauroc_gain == 0.0 (quality=0.718 < 0.72 blocks Path 1).
    l_no_lbl_auc = EntryMetrics(
        54, "leader", "scored", quality=0.72, eval_s=30.0, cost_usd=0.020, commit_block=100,
        mean_auroc=0.86, label_qualities=base_lbl_qs,
    )
    c_no_lbl_auc = EntryMetrics(
        55, "challenger", "scored", quality=0.718, eval_s=10.0, cost_usd=0.003, commit_block=115,
        mean_auroc=0.86, label_qualities={k: 0.718 for k in base_lbl_qs},
    )
    sc_nla = score_round_entries([l_no_lbl_auc, c_no_lbl_auc], rule)
    dec_nla = rank_round(
        [l_no_lbl_auc, c_no_lbl_auc],
        sc_nla,
        overtake_epsilon=eps,
        min_crown_quality=min_q,
        min_overtake_pauroc_gain=0.0,
        require_non_regressing_quality=True,
        efficiency_overtake=eff_ot,
    )
    assert dec_nla.overtaken is False

    # And on an fbeta-only campaign (mean_auroc=None and label_aurocs=None on both entries, min_overtake_pauroc_gain=0.0),
    # Path 2 skips the unmeasurable pAUROC drop checks while still honoring per-label q_drop.
    leader_fb = EntryMetrics(
        10, "leader", "scored", quality=0.72, eval_s=30.0, cost_usd=0.020, commit_block=100,
        mean_auroc=None, label_qualities=base_lbl_qs,
    )
    quant_fb = EntryMetrics(
        11, "challenger", "scored", quality=0.718, eval_s=10.0, cost_usd=0.003, commit_block=120,
        mean_auroc=None, label_qualities=base_lbl_qs,
    )
    fb_rule = {**rule, "min_overtake_pauroc_gain": 0.0}
    sc_fb = score_round_entries([leader_fb, quant_fb], fb_rule)
    dec_fb = rank_round(
        [leader_fb, quant_fb],
        sc_fb,
        overtake_epsilon=eps,
        min_crown_quality=min_q,
        min_overtake_pauroc_gain=0.0,
        require_non_regressing_quality=True,
        efficiency_overtake=eff_ot,
    )
    assert dec_fb.overtaken is True
    assert dec_fb.winner_submission_id == 11


def test_auditor_verifies_path2_quantized_overtake_and_dynamic_anchor_on_testnet_002():
    """R8 auditor reproduces Path 2 efficiency overtake and dynamic anchor pool bit-for-bit."""
    built = load_manifest_file(FIXTURE_002)
    manifest, mhash = built.pinned, built.manifest_hash
    labels = tuple(manifest["labels"])

    items_db: list[dict[str, Any]] = []
    idx = 0
    for _ in range(50):
        items_db.append({"opaque_item_id": hashlib.sha256(f"p1-q-{idx}".encode()).hexdigest(), "labels": {l: 0 for l in labels}})
        idx += 1
    for lbl in labels:
        for _ in range(15):
            items_db.append({"opaque_item_id": hashlib.sha256(f"p1-q-{idx}".encode()).hexdigest(), "labels": {l: (1 if l == lbl else 0) for l in labels}})
            idx += 1

    # Identical high-quality predictions for leader (L40S 30s) and quantized challenger (T4 10s -> 3x faster & >8x cheaper).
    preds: dict[str, dict[str, float]] = {}
    for it in items_db:
        oid = it["opaque_item_id"]
        preds[oid] = {l: (0.85 if it["labels"][l] else 0.05) for l in labels}

    q_rep = compute_entry_quality(items=items_db, predictions_by_key=preds, key_field="opaque_item_id", manifest=manifest)
    assert q_rep.quality > 0.90

    lead_cost = compute_cost_usd("L40S", 30.0, cpus=4, memory_mib=16384, pricing_version=CURRENT_PRICING_VERSION)
    quant_cost = compute_cost_usd("T4", 10.0, cpus=2, memory_mib=4096, pricing_version=CURRENT_PRICING_VERSION)
    mean_auroc = mean_eligible_auroc(q_rep.per_label)
    lbl_aurocs = eligible_label_aurocs(q_rep.per_label)
    lbl_qs = eligible_label_qualities(q_rep.per_label)

    em_lead = EntryMetrics(
        501, "leader", "scored", q_rep.quality, 30.0, lead_cost, 9500,
        mean_auroc=mean_auroc, label_aurocs=lbl_aurocs, label_qualities=lbl_qs,
    )
    em_quant = EntryMetrics(
        502, "challenger", "scored", q_rep.quality, 10.0, quant_cost, 9510,
        mean_auroc=mean_auroc, label_aurocs=lbl_aurocs, label_qualities=lbl_qs,
    )
    scored = score_round_entries([em_lead, em_quant], manifest["scoring_rule"])
    dec = rank_round(
        [em_lead, em_quant],
        scored,
        overtake_epsilon=float(manifest["scoring_rule"]["overtake_epsilon"]),
        min_crown_quality=min_crown_quality_for(manifest["scoring_rule"]),
        min_overtake_pauroc_gain=min_overtake_pauroc_gain_for(manifest["scoring_rule"]),
        require_non_regressing_quality=require_non_regressing_quality_for(manifest["scoring_rule"]),
        efficiency_overtake=efficiency_overtake_for(manifest["scoring_rule"]),
    )
    assert dec.overtaken is True
    assert dec.winner_submission_id == 502

    evidence = {
        "evidence_version": 1,
        "round_id": 209,
        "campaign_id": manifest["campaign_id"],
        "round_ordinal": 3,
        "status": dec.status,
        "seed_block": 9600,
        "manifest_hash": mhash,
        "labels": list(labels),
        "prediction_decimals": 3,
        "overtake_epsilon": float(manifest["scoring_rule"]["overtake_epsilon"]),
        "min_overtake_pauroc_gain": float(manifest["scoring_rule"]["min_overtake_pauroc_gain"]),
        "scoring_rule": manifest["scoring_rule"],
        "leader_submission_id": 501,
        "winner_submission_id": dec.winner_submission_id,
        "leader_quality": dec.leader_quality,
        "overtaken": dec.overtaken,
        "eligible_labels": list(labels),
        "skipped_labels": [],
        "items": items_db,
        "entries": [
            {
                "entry_id": 1, "round_id": 209, "submission_id": 501, "hotkey": "5LeaderL40S",
                "commit_block": 9500, "role": "leader", "status": "scored",
                "gpu_requested": "L40S", "cpus_requested": 4, "memory_mib_requested": 16384,
                "pricing_version": CURRENT_PRICING_VERSION, "sandbox_wall_s": 30.0, "cost_usd": lead_cost,
                "quality_score": scored[501].quality, "speed_score": scored[501].speed,
                "cost_score": scored[501].cost, "final_score": scored[501].final_score,
                "per_label_metrics": q_rep.per_label, "failed_items": q_rep.failed_items,
                "predictions": preds,
            },
            {
                "entry_id": 2, "round_id": 209, "submission_id": 502, "hotkey": "5QuantizedT4",
                "commit_block": 9510, "role": "challenger", "status": "scored",
                "gpu_requested": "T4", "cpus_requested": 2, "memory_mib_requested": 4096,
                "pricing_version": CURRENT_PRICING_VERSION, "sandbox_wall_s": 10.0, "cost_usd": quant_cost,
                "quality_score": scored[502].quality, "speed_score": scored[502].speed,
                "cost_score": scored[502].cost, "final_score": scored[502].final_score,
                "per_label_metrics": q_rep.per_label, "failed_items": q_rep.failed_items,
                "predictions": preds,
            },
        ],
    }

    verified = auditor.verify_round_evidence(evidence, manifest, expected_manifest_hash=mhash)
    assert verified["winner_submission_id"] == 502
    assert verified["overtaken"] is True

    tampered = copy.deepcopy(evidence)
    tampered["winner_submission_id"] = 501
    tampered["overtaken"] = False
    with pytest.raises(auditor.AuditMismatchError, match="winner_submission_id"):
        auditor.verify_round_evidence(tampered, manifest, expected_manifest_hash=mhash)


def test_set_status_refuses_activating_campaign_with_unsupported_future_scoring_pins():
    """Activating a draft/closed campaign must validate stored manifest pins before flipping status."""
    future_manifest = copy.deepcopy(load_manifest_file(FIXTURE_002).pinned)
    future_manifest["scoring_rule"]["future_unknown_overtake_pin"] = True

    class _StubConn:
        def __init__(self) -> None:
            self.queries: list[str] = []

        def execute(self, sql: str, params=()):
            self.queries.append(" ".join(sql.split()))

            class _Cursor:
                def fetchone(self_inner):
                    if "SELECT manifest FROM campaigns" in sql:
                        return {"manifest": future_manifest}
                    return {"id": "cxr-future", "status": "open"}

            return _Cursor()

    stub = _StubConn()
    with pytest.raises(ManifestError, match="unknown keys"):
        campaign_store.set_status(stub, "cxr-future", "open")
    assert not any("UPDATE campaigns" in q for q in stub.queries)


def test_m2_missing_leader_mean_auroc_fails_closed_when_pauroc_gain_required():
    """M-2: Missing leader mean_auroc must NOT disable min_overtake_pauroc_gain."""
    rule = load_manifest_file(FIXTURE_002).pinned["scoring_rule"]
    leader = EntryMetrics(1, "leader", "scored", quality=0.70, eval_s=10.0, cost_usd=0.005, commit_block=100, mean_auroc=None)
    challenger = EntryMetrics(2, "challenger", "scored", quality=0.80, eval_s=5.0, cost_usd=0.002, commit_block=101, mean_auroc=0.90)
    scored = score_round_entries([leader, challenger], rule)
    dec = rank_round(
        [leader, challenger],
        scored,
        overtake_epsilon=rule["overtake_epsilon"],
        min_crown_quality=min_crown_quality_for(rule),
        min_overtake_pauroc_gain=min_overtake_pauroc_gain_for(rule),
        require_non_regressing_quality=require_non_regressing_quality_for(rule),
        efficiency_overtake=efficiency_overtake_for(rule),
    )
    assert dec.overtaken is False
    assert dec.winner_submission_id == 1


def test_manifest_validation_for_error_reduction_and_clinical_quality_only():
    """Validate bounds and preconditions for min_overtake_error_reduction & clinical_overtake_quality_only."""
    # Valid v2 opt-in
    built = build_manifest(
        _minimal_manifest(
            min_overtake_pauroc_gain=0.05,
            min_overtake_error_reduction=0.7,
            clinical_overtake_quality_only=True,
        )
    )
    assert built.pinned["scoring_rule"]["min_overtake_error_reduction"] == 0.7
    assert built.pinned["scoring_rule"]["clinical_overtake_quality_only"] is True

    # False is omitted for hash stability
    built_false = build_manifest(
        _minimal_manifest(
            min_overtake_pauroc_gain=0.05,
            clinical_overtake_quality_only=False,
        )
    )
    assert "clinical_overtake_quality_only" not in built_false.pinned["scoring_rule"]

    # Reject error_reduction without min_overtake_pauroc_gain > 0 or out of (0, 1]
    with pytest.raises(ManifestError, match="min_overtake_error_reduction"):
        build_manifest(_minimal_manifest(min_overtake_error_reduction=0.7))
    with pytest.raises(ManifestError, match="min_overtake_error_reduction"):
        build_manifest(_minimal_manifest(min_overtake_pauroc_gain=0.05, min_overtake_error_reduction=0.0))
    with pytest.raises(ManifestError, match="min_overtake_error_reduction"):
        build_manifest(_minimal_manifest(min_overtake_pauroc_gain=0.05, min_overtake_error_reduction=1.2))

    # Reject clinical_overtake_quality_only when non-bool, on v1, or without min_overtake_pauroc_gain > 0
    with pytest.raises(ManifestError, match="clinical_overtake_quality_only"):
        build_manifest(_minimal_manifest(min_overtake_pauroc_gain=0.05, clinical_overtake_quality_only="yes"))
    with pytest.raises(ManifestError, match="clinical_overtake_quality_only"):
        build_manifest(_minimal_manifest(clinical_overtake_quality_only=True))
    with pytest.raises(ManifestError, match="clinical_overtake_quality_only"):
        build_manifest(
            _minimal_manifest(
                name="weighted_quality_speed_cost_v1",
                min_overtake_pauroc_gain=0.05,
                clinical_overtake_quality_only=True,
            )
        )


def test_headroom_error_reduction_and_clinical_quality_only_unblock_ceiling_and_l40s_upgrades():
    """Path-1 headroom cap min(0.05, 0.70*(1-p)) + quality-only margin unblock near-ceiling & L40S clinical upgrades
    without allowing Path-2 non-winners to shadow Path-1 or breaking perfect-1.0 / legacy replay."""
    rule = load_manifest_file(FIXTURE_002).pinned["scoring_rule"]
    eps = float(rule["overtake_epsilon"])
    min_q = min_crown_quality_for(rule)
    min_pauroc = min_overtake_pauroc_gain_for(rule)
    min_err_red = min_overtake_error_reduction_for(rule)
    clin_q_only = clinical_overtake_quality_only_for(rule)
    req_non_reg = require_non_regressing_quality_for(rule)
    eff_ot = efficiency_overtake_for(rule)

    lbls = ("fibrosis", "pneumonia", "silicosis", "tuberculosis")
    # Fast T4 leader already at pAUROC=0.96 (flat +0.05 would require 1.01 -> impossible).
    # With min_overtake_error_reduction=0.70, effective_gain = min(0.05, 0.70 * 0.04) = 0.028.
    leader = EntryMetrics(
        submission_id=10,
        role="leader",
        status="scored",
        quality=0.850,
        eval_s=10.0,
        cost_usd=0.002,
        commit_block=100,
        mean_auroc=0.960,
        label_aurocs={l: 0.960 for l in lbls},
        label_qualities={l: 0.850 for l in lbls},
    )

    # 1. Near-miss L40S challenger (+0.025 < 0.028): still blocked.
    l40s_miss = EntryMetrics(
        submission_id=11,
        role="challenger",
        status="scored",
        quality=0.870,
        eval_s=50.0,
        cost_usd=0.035,
        commit_block=101,
        mean_auroc=0.985,
        label_aurocs={l: 0.985 for l in lbls},
        label_qualities={l: 0.870 for l in lbls},
    )
    sc_miss = score_round_entries([leader, l40s_miss], rule)
    dec_miss = rank_round(
        [leader, l40s_miss],
        sc_miss,
        overtake_epsilon=eps,
        min_crown_quality=min_q,
        min_overtake_pauroc_gain=min_pauroc,
        min_overtake_error_reduction=min_err_red,
        clinical_overtake_quality_only=clin_q_only,
        require_non_regressing_quality=req_non_reg,
        efficiency_overtake=eff_ot,
    )
    assert dec_miss.overtaken is False

    # 2. Genuine L40S clinical breakthrough (+0.028 >= 0.028, Q=0.870 > 0.850):
    #    Even though L40S final_score < leader.final_score (speed/cost penalty), Path 1 overtakes!
    l40s_win = EntryMetrics(
        submission_id=12,
        role="challenger",
        status="scored",
        quality=0.870,
        eval_s=50.0,
        cost_usd=0.035,
        commit_block=102,
        mean_auroc=0.988,
        label_aurocs={l: 0.988 for l in lbls},
        label_qualities={l: 0.870 for l in lbls},
    )
    sc_win = score_round_entries([leader, l40s_win], rule)
    assert sc_win[12].final_score < sc_win[10].final_score  # speed/cost penalty would block final_score * 1.03
    dec_win = rank_round(
        [leader, l40s_win],
        sc_win,
        overtake_epsilon=eps,
        min_crown_quality=min_q,
        min_overtake_pauroc_gain=min_pauroc,
        min_overtake_error_reduction=min_err_red,
        clinical_overtake_quality_only=clin_q_only,
        require_non_regressing_quality=req_non_reg,
        efficiency_overtake=eff_ot,
    )
    assert dec_win.overtaken is True
    assert dec_win.winner_submission_id == 12
    assert dec_win.overtake_path == "clinical"

    # Legacy replay (opt-in flags unset): exact prior flat-0.05 + final_score*1.03 behavior preserved.
    dec_legacy = rank_round(
        [leader, l40s_win],
        sc_win,
        overtake_epsilon=eps,
        min_crown_quality=min_q,
        min_overtake_pauroc_gain=min_pauroc,
        require_non_regressing_quality=req_non_reg,
        efficiency_overtake=eff_ot,
    )
    assert dec_legacy.overtaken is False

    # 3. Equal-Q (Q == leader.Q) is blocked under strict clinical_overtake_quality_only (Q > leader.Q).
    equal_q = EntryMetrics(13, "challenger", "scored", quality=0.850, eval_s=10.0, cost_usd=0.002, commit_block=103, mean_auroc=0.990)
    sc_eq = score_round_entries([leader, equal_q], rule)
    dec_eq = rank_round(
        [leader, equal_q],
        sc_eq,
        overtake_epsilon=eps,
        min_crown_quality=min_q,
        min_overtake_pauroc_gain=min_pauroc,
        min_overtake_error_reduction=min_err_red,
        clinical_overtake_quality_only=clin_q_only,
        require_non_regressing_quality=req_non_reg,
        efficiency_overtake=eff_ot,
    )
    assert dec_eq.overtaken is False

    # 4. No shadowing: a Path-2 challenger that clears efficiency_overtake (2x faster-only)
    #    but fails overtake_epsilon (ratio ~1.021 < 1.03) has higher final_score than l40s_win,
    #    yet MUST NOT shadow l40s_win from winning via Path 1.
    p2_fail_eps = EntryMetrics(
        submission_id=14,
        role="challenger",
        status="scored",
        quality=0.850,
        eval_s=5.0,
        cost_usd=0.002,
        commit_block=104,
        mean_auroc=0.960,
        label_aurocs={l: 0.960 for l in lbls},
        label_qualities={l: 0.850 for l in lbls},
    )
    sc_mix = score_round_entries([leader, p2_fail_eps, l40s_win], rule)
    assert sc_mix[14].final_score > sc_mix[12].final_score
    assert sc_mix[14].final_score < sc_mix[10].final_score * (1.0 + eps)
    dec_mix = rank_round(
        [leader, p2_fail_eps, l40s_win],
        sc_mix,
        overtake_epsilon=eps,
        min_crown_quality=min_q,
        min_overtake_pauroc_gain=min_pauroc,
        min_overtake_error_reduction=min_err_red,
        clinical_overtake_quality_only=clin_q_only,
        require_non_regressing_quality=req_non_reg,
        efficiency_overtake=eff_ot,
    )
    assert dec_mix.overtaken is True
    assert dec_mix.winner_submission_id == 12
    assert dec_mix.overtake_path == "clinical"

    # 5. Perfect leader (pAUROC=1.0) remains un-overtakable on Path 1 (delta_auroc == 0).
    perfect_leader = EntryMetrics(20, "leader", "scored", quality=0.950, eval_s=10.0, cost_usd=0.002, commit_block=100, mean_auroc=1.0)
    perfect_chal = EntryMetrics(21, "challenger", "scored", quality=0.980, eval_s=10.0, cost_usd=0.002, commit_block=101, mean_auroc=1.0)
    sc_perf = score_round_entries([perfect_leader, perfect_chal], rule)
    dec_perf = rank_round(
        [perfect_leader, perfect_chal],
        sc_perf,
        overtake_epsilon=eps,
        min_crown_quality=min_q,
        min_overtake_pauroc_gain=min_pauroc,
        min_overtake_error_reduction=min_err_red,
        clinical_overtake_quality_only=clin_q_only,
        require_non_regressing_quality=req_non_reg,
        efficiency_overtake=eff_ot,
    )
    assert dec_perf.overtaken is False
    assert dec_perf.winner_submission_id == 20

    # 6. Equal-Q Path-2 fallback (CodeRabbit review): when an equal-Q challenger clears the
    #    headroom pAUROC cap (0.96 -> 0.988) AND meets Path-2 efficiency guards (2x faster &
    #    2x cheaper, no per-label drops), failing strict Path-1 Q > leader.Q MUST fall through
    #    to Path 2 and win via "efficiency".
    equal_q_eff = EntryMetrics(
        submission_id=22,
        role="challenger",
        status="scored",
        quality=0.850,
        eval_s=5.0,
        cost_usd=0.001,
        commit_block=105,
        mean_auroc=0.988,
        label_aurocs={l: 0.988 for l in lbls},
        label_qualities={l: 0.850 for l in lbls},
    )
    sc_eq_eff = score_round_entries([leader, equal_q_eff], rule)
    dec_eq_eff = rank_round(
        [leader, equal_q_eff],
        sc_eq_eff,
        overtake_epsilon=eps,
        min_crown_quality=min_q,
        min_overtake_pauroc_gain=min_pauroc,
        min_overtake_error_reduction=min_err_red,
        clinical_overtake_quality_only=clin_q_only,
        require_non_regressing_quality=req_non_reg,
        efficiency_overtake=eff_ot,
    )
    assert dec_eq_eff.overtaken is True
    assert dec_eq_eff.winner_submission_id == 22
    assert dec_eq_eff.overtake_path == "efficiency"

    # 7. Equal-Q anchor-pool exclusion (CodeRabbit review): an equal-Q challenger that clears
    #    mean pAUROC headroom (+0.042) but violates a per-label Path-2 drop guard fails BOTH
    #    strict Path-1 (Q == leader.Q) and Path-2, so it MUST NOT enter anchor_pool and poison
    #    a legitimate efficiency challenger's speed/cost anchors.
    agg_rule = {
        **rule,
        "weights": {"quality": 0.70, "speed": 0.15, "cost": 0.15},
        "efficiency_scaling": "linear",
        "anchor_quality_margin": 0.10,
        "efficiency_overtake": {
            "min_speedup_ratio": 2.0,
            "min_cost_reduction_ratio": 2.0,
            "max_quality_drop": 0.003,
            "max_pauroc_drop": 0.003,
            "max_label_pauroc_drop": 0.01,
            "max_label_q_drop": 0.01,
        },
    }
    l_anch = EntryMetrics(
        submission_id=30,
        role="leader",
        status="scored",
        quality=0.720,
        eval_s=30.0,
        cost_usd=0.020,
        commit_block=100,
        mean_auroc=0.940,
        label_aurocs={l: 0.940 for l in lbls},
        label_qualities={l: 0.720 for l in lbls},
    )
    valid_eff = EntryMetrics(
        submission_id=31,
        role="challenger",
        status="scored",
        quality=0.718,
        eval_s=10.0,
        cost_usd=0.003,
        commit_block=101,
        mean_auroc=0.938,
        label_aurocs={l: 0.938 for l in lbls},
        label_qualities={l: 0.718 for l in lbls},
    )
    eq_q_spoiler = EntryMetrics(
        submission_id=32,
        role="challenger",
        status="scored",
        quality=0.720,
        eval_s=1.0,
        cost_usd=0.0001,
        commit_block=102,
        mean_auroc=0.98225,
        label_aurocs={"fibrosis": 0.929, "pneumonia": 1.0, "silicosis": 1.0, "tuberculosis": 1.0},
        label_qualities={l: 0.720 for l in lbls},
    )
    sc_anch = score_round_entries([l_anch, valid_eff, eq_q_spoiler], agg_rule)
    assert sc_anch[31].speed == pytest.approx(1.0)
    assert sc_anch[31].cost == pytest.approx(1.0)
    assert sc_anch[31].final_score == pytest.approx(0.718)
    dec_anch = rank_round(
        [l_anch, valid_eff, eq_q_spoiler],
        sc_anch,
        overtake_epsilon=eps,
        min_crown_quality=min_q,
        min_overtake_pauroc_gain=min_pauroc,
        min_overtake_error_reduction=min_err_red,
        clinical_overtake_quality_only=clin_q_only,
        require_non_regressing_quality=req_non_reg,
        efficiency_overtake=agg_rule["efficiency_overtake"],
    )
    assert dec_anch.overtaken is True
    assert dec_anch.winner_submission_id == 31
    assert dec_anch.overtake_path == "efficiency"




