import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

from campaign.manifest import build_manifest, canonical_json, compute_manifest_hash, load_manifest_file
from campaign.models import ManifestError, curve_slopes, quality_curve

REPO = Path(__file__).resolve().parents[2]
FIXTURE = REPO / "campaign" / "fixtures" / "testnet-cxr-001.json"
FIXTURE_002 = REPO / "campaign" / "fixtures" / "testnet-cxr-002.json"
# Pinned on 15 Dec 2026 (campaign_id='testnet-cxr-001', scoring_rule='weighted_quality_speed_cost_v2', min_crown_quality=0.25).
# Kept immutable so existing seeded DBs and docker-compose init continue booting cleanly.
FIXTURE_HASH = "sha256:dd2003b366ae9ebb5660bce3535cccf6f0c0f9b817ff27773fc228822507a658"
# Pinned on 24 Dec 2026, re-pinned 27 Dec 2026 for min_overtake_pauroc_gain 0.025 -> 0.05 + headroom-scaled min_overtake_error_reduction=0.7 & clinical_overtake_quality_only=true (docs/security/redteam-2026-12-27.md) (campaign_id='testnet-cxr-002', positive_certainty=['definite','probable','possible'], single-image HTTP /inference harness, scoring_rule='weighted_quality_speed_cost_v2', weights 0.90/0.05/0.05, 60/40 geometric metric_aggregation of healthy-stratified(0.55) pAUROC(max_fpr=0.3) and prevalence-adjusted F2(target_prevalence=0.05)@0.2 parabolic S-curves with lower_curvature=2.0, geometric label_aggregation, log_ratio efficiency_scaling, anchor_quality_margin=0.003, overtake_epsilon=0.03, min_overtake_pauroc_gain=0.05, min_overtake_error_reduction=0.7, clinical_overtake_quality_only=true, require_non_regressing_quality=true, efficiency_overtake={2x speedup/cost, <=0.003 agg drop, <=0.005 label pAUROC drop, <=0.015 label q drop}, min_crown_quality=0.4, high-normal rounds.sampling with hard min_normal_studies=35 floor).
FIXTURE_002_HASH = "sha256:b536ec2de530941cbffd92a672dfcc228105e4446a92b17b78684034a4d20259"
V2_DEFAULT_FIXTURE_HASH = FIXTURE_HASH
V1_FIXTURE_HASH = "sha256:3db697705f4995daa8de799f19ab5760e43eabf40098a24526e48b227d7f0ecf"


def raw():
    """The legacy testnet-cxr-001 fixture as build_manifest sees it once the .env recipient is filled in."""
    r = json.loads(FIXTURE.read_text())
    r["submission_fee"]["recipient"] = "5GYfPfFRQPaLytjCyT78X769ZU9xm5tL43dN11sknTiZx34a"
    return r


def raw_002():
    """The clinical testnet-cxr-002 fixture as build_manifest sees it once the .env recipient is filled in."""
    r = json.loads(FIXTURE_002.read_text())
    r["submission_fee"]["recipient"] = "5GYfPfFRQPaLytjCyT78X769ZU9xm5tL43dN11sknTiZx34a"
    return r


def minimal():
    return {"campaign_id": "cxr-tb-01", "labels": ["tuberculosis"],
            "submission_fee": {"amount_tao": "0.01", "recipient": "5Dest"}}


def test_fixture_hash_is_pinned():
    assert load_manifest_file(FIXTURE).manifest_hash == FIXTURE_HASH
    assert load_manifest_file(FIXTURE_002).manifest_hash == FIXTURE_002_HASH


def test_hash_is_stable_across_processes():
    for path, expected in ((FIXTURE, FIXTURE_HASH), (FIXTURE_002, FIXTURE_002_HASH)):
        code = ("from campaign.manifest import load_manifest_file;"
                f"print(load_manifest_file({str(path)!r}).manifest_hash)")
        out = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, check=True,
                             env={"PYTHONHASHSEED": "12345", "PATH": "",
                                  "RADIANT_FEE_RECIPIENT": "5GYfPfFRQPaLytjCyT78X769ZU9xm5tL43dN11sknTiZx34a"})
        assert out.stdout.strip() == expected


def test_defaults_keep_historical_v2_hash_and_testnet_002_pins_parabolic_geometric():
    full = raw()
    small_legacy = {
        "campaign_id": full["campaign_id"],
        "labels": full["labels"],
        "harness": {"max_batch_size": 5},
        "submission_fee": full["submission_fee"],
        "visibility": full["visibility"],
    }
    built_legacy = build_manifest(small_legacy)
    assert built_legacy.manifest_hash == V2_DEFAULT_FIXTURE_HASH
    assert build_manifest(full).manifest_hash == FIXTURE_HASH

    small_new = {
        "campaign_id": full["campaign_id"],
        "labels": full["labels"],
        "submission_fee": full["submission_fee"],
        "visibility": full["visibility"],
    }
    built_default = build_manifest(small_new)
    assert built_default.pinned["limits"]["model_load_timeout_s"] == 60
    assert "max_batch_size" not in built_default.pinned["harness"]
    assert built_default.pinned["emission_rule"]["decay_blocks"] == 28_800
    assert built_default.pinned["scoring_rule"]["name"] == "weighted_quality_speed_cost_v2"
    assert built_default.pinned["scoring_rule"]["min_crown_quality"] == 0.25
    assert "metric_aggregation" not in built_default.pinned["scoring_rule"]
    assert "label_aggregation" not in built_default.pinned["scoring_rule"]
    assert "min_overtake_pauroc_gain" not in built_default.pinned["scoring_rule"]
    assert "min_overtake_error_reduction" not in built_default.pinned["scoring_rule"]
    assert "clinical_overtake_quality_only" not in built_default.pinned["scoring_rule"]
    assert "require_non_regressing_quality" not in built_default.pinned["scoring_rule"]
    assert "anchor_quality_margin" not in built_default.pinned["scoring_rule"]
    assert "efficiency_overtake" not in built_default.pinned["scoring_rule"]
    assert "lower_curvature" not in built_default.pinned["scoring_rule"]["auroc"]["curve"]

    built_002 = build_manifest(raw_002())
    assert built_002.manifest_hash == FIXTURE_002_HASH
    assert built_002.pinned["data_pool"]["positive_certainty"] == ["definite", "probable", "possible"]
    sr = built_002.pinned["scoring_rule"]
    assert sr["metric_aggregation"] == "geometric"
    assert sr["label_aggregation"] == "geometric"
    assert sr["healthy_negative_weight"] == 0.55
    assert sr["weights"] == {"quality": 0.9, "speed": 0.05, "cost": 0.05}
    assert sr["overtake_epsilon"] == 0.03
    assert sr["min_overtake_pauroc_gain"] == 0.05
    assert sr["min_overtake_error_reduction"] == 0.7
    assert sr["clinical_overtake_quality_only"] is True
    assert sr["require_non_regressing_quality"] is True
    assert sr["anchor_quality_margin"] == 0.003
    assert sr["efficiency_overtake"] == {
        "min_speedup_ratio": 2.0,
        "min_cost_reduction_ratio": 2.0,
        "max_quality_drop": 0.003,
        "max_pauroc_drop": 0.003,
        "max_label_pauroc_drop": 0.005,
        "max_label_q_drop": 0.015,
    }
    assert sr["min_crown_quality"] == 0.4
    assert sr["auroc"]["weight"] == 0.6
    assert sr["auroc"]["max_fpr"] == 0.3
    assert sr["fbeta"]["weight"] == 0.4
    assert sr["fbeta"]["threshold"] == 0.2
    assert sr["fbeta"]["target_prevalence"] == 0.05
    assert sr["auroc"]["curve"] == {
        "chance": 0.5, "knee": 0.85, "knee_value": 0.7, "lower_curvature": 2.0, "curvature": 2.0,
    }
    assert sr["fbeta"]["curve"] == {
        "chance": 0.0, "knee": 0.8, "knee_value": 0.8, "lower_curvature": 2.0, "curvature": 2.0,
    }
    assert built_002.pinned["rounds"]["min_negatives_per_label"] == 50
    assert built_002.pinned["rounds"]["sampling"] == {
        "policy": "balanced-v2",
        "normal_reserve_share": 0.4,
        "single_label_share": 0.5,
        "multi_label_share": 0.2,
        "fill_mode": "normal_first",
        "min_normal_studies": 35,
    }


def test_v1_scoring_rule_keeps_historical_manifest_hash():
    full = raw()
    v1_small = {
        "campaign_id": full["campaign_id"],
        "labels": full["labels"],
        "harness": {"max_batch_size": 5},
        "scoring_rule": {"name": "weighted_quality_speed_cost_v1"},
        "submission_fee": full["submission_fee"],
        "visibility": full["visibility"],
    }
    built = build_manifest(v1_small)
    assert built.manifest_hash == V1_FIXTURE_HASH
    assert "min_crown_quality" not in built.pinned["scoring_rule"]


def test_minimal_defaults_to_scoring_v2_and_validates_min_crown_quality():
    built = build_manifest(minimal())
    sr = built.pinned["scoring_rule"]
    assert sr["name"] == "weighted_quality_speed_cost_v2"
    assert sr["min_crown_quality"] == 0.25

    custom = minimal()
    custom["scoring_rule"] = {"min_crown_quality": 0.35}
    built_custom = build_manifest(custom)
    assert built_custom.pinned["scoring_rule"]["min_crown_quality"] == 0.35
    assert built_custom.manifest_hash != built.manifest_hash

    for bad in (-0.01, 1.0, 1.5, True, "0.25"):
        r = minimal()
        r["scoring_rule"] = {"min_crown_quality": bad}
        with pytest.raises(ManifestError, match="min_crown_quality"):
            build_manifest(r)

    r_v1 = minimal()
    r_v1["scoring_rule"] = {"name": "weighted_quality_speed_cost_v1", "min_crown_quality": 0.25}
    with pytest.raises(ManifestError, match="min_crown_quality"):
        build_manifest(r_v1)


def test_meaning_preserving_changes_keep_the_hash():
    r = raw()
    r["labels"] = list(reversed(r["labels"]))
    r["labels"][0] = r["labels"][0].upper()
    r["hardware"]["allowed_gpus"] = ["T4", "L40S"]
    r["emission_rule"]["start_weight"] = 0.1
    r["scoring_rule"]["auroc"]["curve"]["curvature"] = 2  # int vs float
    assert build_manifest(r).manifest_hash == FIXTURE_HASH


def test_operational_fields_stay_outside_the_hash():
    r = raw()
    r["title"] = "something else"
    r["submission_fee"] = {"amount_tao": "5", "recipient": "5Other"}
    r["visibility"] = {"mode": "private"}
    assert build_manifest(r).manifest_hash == FIXTURE_HASH


@pytest.mark.parametrize("path,value", [
    (("labels",), ["tuberculosis"]),
    (("limits", "model_load_timeout_s"), 120),
    (("harness", "prediction_decimals"), 4),
    (("hardware", "allowed_gpus"), ["L4"]),
    (("hardware", "allowed_gpus"), None),
    (("scoring_rule", "weights"), {"quality": 0.8, "speed": 0.1, "cost": 0.1}),
    (("rounds", "round_size"), 12),
    (("rounds", "round_max_size"), 20),
    (("rounds", "round_max_wait_s"), 21600),
    (("solution", "sdk_version"), "1.1.0"),
    (("emission_rule", "decay_blocks"), 100),
    (("data_pool", "countries"), ["ZA"]),
])
def test_every_pinned_term_moves_the_hash(path, value):
    r = raw()
    node = r
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    if path == ("labels",):
        r["scoring_rule"].pop("label_weights", None)
    assert build_manifest(r).manifest_hash != FIXTURE_HASH


@pytest.mark.parametrize("mutate,message", [
    (lambda r: r.update(campaign_id="Bad_ID"), "campaign_id"),
    (lambda r: r.update(campaign_id="a" * 25), "campaign_id"),
    (lambda r: r.update(campaign_id="cxr--tb"), "campaign_id"),
    (lambda r: r.update(labels=[]), "labels"),
    (lambda r: r.update(labels=["tb", "TB"]), "unique"),
    (lambda r: r.update(stake=1), "unknown keys"),
    (lambda r: r["hardware"].update(allowed_gpus=["RTX4090"]), "allowed_gpus"),
    (lambda r: r["hardware"].update(allowed_gpus=[]), "allowed_gpus"),
    (lambda r: r["hardware"].update(allowed_gpus=["T4", None]), "allowed_gpus"),
    (lambda r: r["scoring_rule"].update(weights={"quality": 0.5, "speed": 0.2, "cost": 0.2}), "sum to 1"),
    (lambda r: r["scoring_rule"]["auroc"].update(curve={"knee": 0.8, "knee_value": 0.5, "curvature": 4.0}), "steeper"),
    (lambda r: r["scoring_rule"].update(curve={"knee": 0.8}), "auroc.curve and fbeta.curve"),
    (lambda r: r["scoring_rule"]["auroc"].update(weight=0.7), "sum to 1"),
    (lambda r: (r["scoring_rule"].pop("auroc", None), r["scoring_rule"].update(metric="auroc", fbeta={"beta": 1})), "only when metric"),
    (lambda r: r["scoring_rule"].update(label_weights={"tuberculosis": 2}), "every label"),
    (lambda r: r["scoring_rule"].update(pricing_version="unknown-v99"), "pricing_version"),
    (lambda r: r["limits"].update(model_load_timeout_s=0), "model_load_timeout_s"),
    (lambda r: r["limits"].update(model_load_timeout_s=True), "integer"),
    (lambda r: r["rounds"].update(round_sample_size=30), "exceeds"),
    (lambda r: r["rounds"].update(round_max_size=9), "round_max_size"),
    (lambda r: r["rounds"].update(round_size=16), "round_max_size"),
    (lambda r: r["emission_rule"].update(floor_weight=0.5), "floor_weight"),
    (lambda r: r["harness"].update(input_dtype="float32"), "uint16"),
    (lambda r: r.pop("submission_fee"), "submission_fee"),
])
def test_bad_manifests_are_rejected(mutate, message):
    r = raw()
    mutate(r)
    with pytest.raises(ValueError, match=message):
        build_manifest(r)


def test_fbeta_metric_pins_beta_and_threshold_and_chance_zero():
    r = minimal()
    r["scoring_rule"] = {"metric": "fbeta"}
    s = build_manifest(r).pinned["scoring_rule"]
    assert s["fbeta"] == {"beta": 1.0, "threshold": 0.5}
    assert s["curve"]["chance"] == 0.0 and s["curve"]["knee"] == 0.6


def test_auroc_fbeta_default_pins_hybrid_80_20_f2():
    s = build_manifest(minimal()).pinned["scoring_rule"]
    assert s["metric"] == "auroc_fbeta"
    assert "curve" not in s
    assert s["auroc"] == {
        "weight": 0.8,
        "curve": {"chance": 0.5, "knee": 0.8, "knee_value": 0.8, "curvature": 2.0},
    }
    assert s["fbeta"] == {
        "weight": 0.2,
        "beta": 2.0,
        "threshold": 0.5,
        "curve": {"chance": 0.0, "knee": 0.6, "knee_value": 0.8, "curvature": 2.0},
    }


def test_label_weights_default_to_one_per_label():
    s = build_manifest(minimal()).pinned["scoring_rule"]
    assert s["label_weights"] == {"tuberculosis": 1.0}


def test_speed_cost_heavy_weights_warn():
    # v1 warns when speed + cost alone would tie a knee-quality model.
    r_v1 = minimal()
    r_v1["scoring_rule"] = {
        "name": "weighted_quality_speed_cost_v1",
        "weights": {"quality": 0.4, "speed": 0.3, "cost": 0.3},
    }
    assert build_manifest(r_v1).warnings
    # v2 quality-gates speed and cost, so a Q=0 constant model always scores 0.0.
    r_v2 = minimal()
    r_v2["scoring_rule"] = {"weights": {"quality": 0.4, "speed": 0.3, "cost": 0.3}}
    assert not build_manifest(r_v2).warnings
    assert not build_manifest(minimal()).warnings


def test_canonical_json_rejects_nan():
    with pytest.raises(ValueError):
        canonical_json({"x": float("nan")})
    assert compute_manifest_hash({"b": 1, "a": 2}) == compute_manifest_hash({"a": 2, "b": 1})


def test_build_does_not_mutate_input():
    r = raw()
    before = copy.deepcopy(r)
    build_manifest(r)
    assert r == before


# The plan's quality-curve table (Scoring section) at the default parameters.
@pytest.mark.parametrize("auroc,q", [(0.5, 0.0), (0.6, 0.267), (0.7, 0.533), (0.8, 0.8), (0.85, 0.8875),
                                     (0.9, 0.95), (0.95, 0.9875), (1.0, 1.0)])
def test_quality_curve_matches_plan_table(auroc, q):
    curve = build_manifest(minimal()).pinned["scoring_rule"]["auroc"]["curve"]
    assert quality_curve(auroc, curve) == pytest.approx(q, abs=1e-3)


def test_default_curve_slopes():
    below, above = curve_slopes({"chance": 0.5, "knee": 0.8, "knee_value": 0.8, "curvature": 2.0})
    assert below == pytest.approx(2.667, abs=1e-3) and above == pytest.approx(2.0)

    # C1-smooth parabolic S-curves match left and right slopes at the knee.
    au_below, au_above = curve_slopes(
        {"chance": 0.5, "knee": 0.85, "knee_value": 0.7, "lower_curvature": 2.0, "curvature": 2.0}
    )
    assert au_below == pytest.approx(4.0) and au_above == pytest.approx(4.0)
    fb_below, fb_above = curve_slopes(
        {"chance": 0.0, "knee": 0.8, "knee_value": 0.8, "lower_curvature": 2.0, "curvature": 2.0}
    )
    assert fb_below == pytest.approx(2.0) and fb_above == pytest.approx(2.0)


def test_parabolic_lower_curvature_and_geometric_aggregation_validation():
    # Explicit default lower_curvature=1.0, max_fpr=1.0, metric_aggregation='arithmetic', label_aggregation='arithmetic', and default sampling normalize identically to omitted.
    base = build_manifest(minimal())
    explicit_defaults = minimal()
    explicit_defaults["rounds"] = {
        "sampling": {
            "policy": "balanced-v2",
            "normal_reserve_share": 0.15,
            "single_label_share": 0.50,
            "multi_label_share": 0.20,
            "fill_mode": "uniform",
            "min_normal_studies": 0,
        }
    }
    explicit_defaults["scoring_rule"] = {
        "metric_aggregation": "arithmetic",
        "label_aggregation": "arithmetic",
        "healthy_negative_weight": None,
        "auroc": {"max_fpr": 1.0, "curve": {"lower_curvature": 1.0}},
        "fbeta": {"target_prevalence": None, "curve": {"lower_curvature": 1.0}},
    }
    assert build_manifest(explicit_defaults).manifest_hash == base.manifest_hash
    assert "healthy_negative_weight" not in base.pinned["scoring_rule"]
    assert "target_prevalence" not in base.pinned["scoring_rule"]["fbeta"]

    for bad_val in ("harmonic", [], {}, 123):
        bad_agg = minimal()
        bad_agg["scoring_rule"] = {"label_aggregation": bad_val}
        with pytest.raises(ManifestError, match="label_aggregation"):
            build_manifest(bad_agg)

        bad_magg = minimal()
        bad_magg["scoring_rule"] = {"metric_aggregation": bad_val}
        with pytest.raises(ManifestError, match="metric_aggregation"):
            build_manifest(bad_magg)

    for standalone_metric in ("auroc", "fbeta"):
        bad_standalone = minimal()
        bad_standalone["scoring_rule"] = {"metric": standalone_metric, "metric_aggregation": "geometric"}
        with pytest.raises(ManifestError, match="metric_aggregation"):
            build_manifest(bad_standalone)

    for bad_hnw in (0.0, 1.0, -0.1, 1.2, True, "0.85"):
        bad = minimal()
        bad["scoring_rule"] = {"healthy_negative_weight": bad_hnw}
        with pytest.raises(ManifestError, match="healthy_negative_weight"):
            build_manifest(bad)

    for bad_tp in (0.0, 1.0, -0.05, 1.5, False, "0.05"):
        bad = minimal()
        bad["scoring_rule"] = {"fbeta": {"target_prevalence": bad_tp}}
        with pytest.raises(ManifestError, match="target_prevalence"):
            build_manifest(bad)

    # Standalone fbeta metric also supports target_prevalence + healthy_negative_weight
    standalone_fb = minimal()
    standalone_fb["scoring_rule"] = {
        "metric": "fbeta",
        "healthy_negative_weight": 0.85,
        "fbeta": {"beta": 2.0, "threshold": 0.2, "target_prevalence": 0.05},
    }
    built_fb = build_manifest(standalone_fb)
    assert built_fb.pinned["scoring_rule"]["healthy_negative_weight"] == 0.85
    assert built_fb.pinned["scoring_rule"]["fbeta"]["target_prevalence"] == 0.05

    bad_alpha = minimal()
    bad_alpha["scoring_rule"] = {"auroc": {"curve": {"lower_curvature": 0.5}}}
    with pytest.raises(ManifestError, match="lower_curvature"):
        build_manifest(bad_alpha)

    bad_fpr = minimal()
    bad_fpr["scoring_rule"] = {"auroc": {"max_fpr": 0.0}}
    with pytest.raises(ManifestError, match="max_fpr"):
        build_manifest(bad_fpr)

    bad_sampling = minimal()
    bad_sampling["rounds"] = {"sampling": {"single_label_share": 0.7, "multi_label_share": 0.5}}
    with pytest.raises(ManifestError, match="single_label_share \\+ multi_label_share"):
        build_manifest(bad_sampling)

    bad_greedy = minimal()
    bad_greedy["rounds"] = {"sampling": {"policy": "greedy-v1", "normal_reserve_share": 0.4, "fill_mode": "normal_first"}}
    with pytest.raises(ManifestError, match="balanced-v2"):
        build_manifest(bad_greedy)

    bad_greedy_norm = minimal()
    bad_greedy_norm["rounds"] = {"sampling": {"policy": "greedy-v1", "min_normal_studies": 10}}
    with pytest.raises(ManifestError, match="balanced-v2"):
        build_manifest(bad_greedy_norm)

    bad_norm_over = minimal()
    bad_norm_over["rounds"] = {"round_sample_size": 50, "min_positives_per_label": 15, "min_negatives_per_label": 20, "sampling": {"min_normal_studies": 40}}
    with pytest.raises(ManifestError, match="min_positives_per_label \\+ sampling\\.min_normal_studies"):
        build_manifest(bad_norm_over)

    bad_norm_type = minimal()
    bad_norm_type["rounds"] = {"sampling": {"min_normal_studies": True}}
    with pytest.raises(ManifestError, match="min_normal_studies"):
        build_manifest(bad_norm_type)

    # M10 / Review 4 H5 warnings: scoring_warnings stays clean at healthy_negative_weight + max_fpr <= 0.85
    # (testnet-cxr-002: 0.55 + 0.30), warns on tight margin (> 0.85), and warns on plateau (> 1.0).
    from campaign.models import scoring_warnings

    assert scoring_warnings(build_manifest(raw_002()).pinned["scoring_rule"]) == []
    knife_edge = raw_002()
    knife_edge["scoring_rule"]["healthy_negative_weight"] = 0.70
    edge_warns = scoring_warnings(build_manifest(knife_edge).pinned["scoring_rule"])
    assert len(edge_warns) == 1 and "0.85" in edge_warns[0] and "0.55" in edge_warns[0]
    risky = raw_002()
    risky["scoring_rule"]["healthy_negative_weight"] = 0.85
    warns = scoring_warnings(build_manifest(risky).pinned["scoring_rule"])
    assert len(warns) == 1 and "healthy_negative_weight" in warns[0] and "0.70" in warns[0]


def test_weights_formats_default_and_validation():
    assert build_manifest(minimal()).pinned["gates"]["weights_formats"] == ["safetensors"]
    r = minimal()
    r["gates"] = {"weights_formats": ["pickle"]}
    with pytest.raises(ValueError, match="weights_formats"):
        build_manifest(r)


def test_fee_recipient_comes_from_env_when_the_file_has_none(monkeypatch):
    m = load_manifest_file(FIXTURE)
    assert m.submission_fee["recipient"] == "5GYfPfFRQPaLytjCyT78X769ZU9xm5tL43dN11sknTiZx34a"
    monkeypatch.delenv("RADIANT_FEE_RECIPIENT")
    with pytest.raises(ManifestError, match="RADIANT_FEE_RECIPIENT"):
        load_manifest_file(FIXTURE)


def test_allowed_gpus_nullable_for_cpu_only_campaigns():
    r = minimal()
    r["hardware"] = {"allowed_gpus": None}
    built = build_manifest(r)
    assert built.pinned["hardware"]["allowed_gpus"] is None
    assert built.pinned["hardware"]["max_cpus"] == 8
    assert built.pinned["hardware"]["max_memory_mib"] == 32768
    assert build_manifest(minimal()).pinned["hardware"]["allowed_gpus"] == ["L40S", "T4"]


def test_quality_curve_clamps_floating_point_overshoot_and_rejects_dup_label_weights():
    curve = {"chance": 0.5, "knee": 0.8, "knee_value": 0.8, "curvature": 2.5}
    val = quality_curve(1.0 + 1e-16, curve)
    assert isinstance(val, float) and val == 1.0

    r = minimal()
    r["labels"] = ["tb", "pneumonia"]
    r["scoring_rule"] = {"label_weights": {"TB": 1.0, "tb": 2.0, "pneumonia": 1.0}}
    with pytest.raises(ManifestError, match="label_weights"):
        build_manifest(r)


def test_efficiency_scaling_omits_linear_default_and_pins_log_ratio_on_002():
    # Default 'linear' is omitted so historical manifests keep identical hashes.
    m_default = build_manifest(raw())
    assert "efficiency_scaling" not in m_default.pinned["scoring_rule"]
    assert m_default.manifest_hash == FIXTURE_HASH

    r_lin = raw()
    r_lin["scoring_rule"]["efficiency_scaling"] = "linear"
    assert build_manifest(r_lin).manifest_hash == FIXTURE_HASH

    # testnet-cxr-002 explicitly pins efficiency_scaling='log_ratio'.
    m_002 = build_manifest(raw_002())
    assert m_002.pinned["scoring_rule"]["efficiency_scaling"] == "log_ratio"

    # Invalid value fails closed.
    r_bad = raw_002()
    r_bad["scoring_rule"]["efficiency_scaling"] = "sqrt_ratio"
    with pytest.raises(ManifestError, match="efficiency_scaling"):
        build_manifest(r_bad)
