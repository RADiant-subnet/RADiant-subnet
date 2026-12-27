"""Validators for every section of a campaign manifest.

Each ``validate_*`` takes the raw section (or None for the default), rejects
unknown keys and bad values, and returns a *total* normalised copy: every key
present, numbers in a canonical type, order-insensitive lists sorted. Two
manifests that mean the same thing therefore hash the same, and a default can
change later without moving the hash of a campaign already stored.
"""

from __future__ import annotations

import math
import re
from typing import Any, Mapping

MANIFEST_VERSION = 1

CAMPAIGN_ID_RE = re.compile(r"^[a-z0-9](?:[a-z0-9]|-(?!-)){0,22}[a-z0-9]$")
LABEL_RE = re.compile(r"^[a-z][a-z0-9 _-]{0,63}$")
SEMVER_RE = re.compile(r"^\d+\.\d+\.\d+$")
BASE_CLASS_RE = re.compile(r"^[A-Za-z_][\w.]*:[A-Za-z_]\w*$")
COUNTRY_RE = re.compile(r"^[A-Z]{2}$")

# Modal GPU names a campaign may allow. Miners pick one per solution.
KNOWN_GPUS = frozenset({"T4", "L4", "A10G", "L40S", "A100-40GB", "A100-80GB", "H100", "H200", "B200"})
CERTAINTIES = ("definite", "probable", "possible")
METRICS = frozenset({"auroc", "fbeta", "auroc_fbeta"})
SCORING_RULE_V1 = "weighted_quality_speed_cost_v1"
SCORING_RULE_V2 = "weighted_quality_speed_cost_v2"
DEFAULT_SCORING_RULE_NAME = SCORING_RULE_V2
DEFAULT_MIN_CROWN_QUALITY = 0.25
SCORING_RULE_NAMES = frozenset({SCORING_RULE_V1, SCORING_RULE_V2})
EMISSION_RULE_NAMES = frozenset({"linear_decay"})

# Campaign lifecycle statuses:
#   draft -> open <-> submissions_closed -> closed -> archived
#   (open <-> closed and draft -> archived are also permitted)
CAMPAIGN_STATUSES = ("draft", "open", "submissions_closed", "closed", "archived")
# Only 'open' campaigns accept new uploads, submission fee payments, and on-chain commitments.
SUBMISSION_ACCEPTING_STATUSES = frozenset({"open"})
# 'open' and 'submissions_closed' campaigns continue draining already-ingested work and paying
# linearly decaying leader emissions until moved to 'closed'.
ACTIVE_CAMPAIGN_STATUSES = frozenset({"open", "submissions_closed"})


class ManifestError(ValueError):
    """A manifest section is malformed. The message names the field."""


# ── small helpers ───────────────────────────────────────────────────────────


def _section(value: Any, name: str, allowed: set[str]) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ManifestError(f"{name} must be an object")
    unknown = set(value) - allowed
    if unknown:
        raise ManifestError(f"{name} has unknown keys: {sorted(unknown)} (allowed: {sorted(allowed)})")
    return dict(value)


def _int(value: Any, field: str, *, lo: int, hi: int = 2**31 - 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ManifestError(f"{field} must be an integer")
    if not lo <= value <= hi:
        raise ManifestError(f"{field} must be in [{lo}, {hi}], got {value}")
    return value


def _num(value: Any, field: str, *, lo: float, hi: float, lo_open: bool = False, hi_open: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ManifestError(f"{field} must be a number")
    out = float(value)
    if not math.isfinite(out):
        raise ManifestError(f"{field} must be finite")
    if out < lo or out > hi or (lo_open and out == lo) or (hi_open and out == hi):
        lb, rb = ("(" if lo_open else "["), (")" if hi_open else "]")
        raise ManifestError(f"{field} must be in {lb}{lo}, {hi}{rb}, got {out}")
    return out


def _str_list(value: Any, field: str) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise ManifestError(f"{field} must be a list of strings")
    return value


# ── identity ────────────────────────────────────────────────────────────────


def validate_campaign_id(value: Any) -> str:
    """2 to 24 chars of [a-z0-9-], no leading, trailing or doubled hyphen.

    24 is the cap the HF pin name rad-<campaign>-<hotkey>-s<id> leaves.
    """
    if not isinstance(value, str) or not CAMPAIGN_ID_RE.match(value):
        raise ManifestError(
            "campaign_id must be 2-24 characters of a-z, 0-9 and single hyphens, "
            f"starting and ending with a letter or digit; got {value!r}"
        )
    return value


def validate_labels(value: Any) -> list[str]:
    labels = _str_list(value, "labels")
    out = [v.strip().lower() for v in labels]
    if not out:
        raise ManifestError("labels must not be empty")
    for v in out:
        if not LABEL_RE.match(v):
            raise ManifestError(f"label {v!r} must match {LABEL_RE.pattern}")
    if len(set(out)) != len(out):
        raise ManifestError("labels must be unique")
    return sorted(out)


# ── sections ────────────────────────────────────────────────────────────────

SOLUTION_KEYS = {"base_class", "sdk_version", "format"}


def validate_solution(value: Any) -> dict[str, Any]:
    v = _section(value, "solution", SOLUTION_KEYS)
    base_class = v.get("base_class", "radiant_sdk.models.v1:ChestXRayClassifier")
    if not isinstance(base_class, str) or not BASE_CLASS_RE.match(base_class):
        raise ManifestError("solution.base_class must look like package.module:ClassName")
    sdk = v.get("sdk_version", "1.0.0")
    if not isinstance(sdk, str) or not SEMVER_RE.match(sdk):
        raise ManifestError("solution.sdk_version must be MAJOR.MINOR.PATCH")
    fmt = v.get("format", "r1")
    if fmt != "r1":
        raise ManifestError("solution.format must be 'r1'")
    return {"base_class": base_class, "sdk_version": sdk, "format": fmt}


DATA_POOL_KEYS = {"source", "api_version", "countries", "positive_certainty"}


def validate_data_pool(value: Any) -> dict[str, Any]:
    v = _section(value, "data_pool", DATA_POOL_KEYS)
    if v.get("source", "datahive") != "datahive":
        raise ManifestError("data_pool.source must be 'datahive'")
    if v.get("api_version", "v1") != "v1":
        raise ManifestError("data_pool.api_version must be 'v1'")
    countries = sorted(set(_str_list(v.get("countries", []), "data_pool.countries")))
    for c in countries:
        if not COUNTRY_RE.match(c):
            raise ManifestError(f"data_pool.countries entry {c!r} must be an ISO 3166-1 alpha-2 code")
    cert = _str_list(v.get("positive_certainty", ["definite", "probable"]), "data_pool.positive_certainty")
    if not cert or set(cert) - set(CERTAINTIES):
        raise ManifestError(f"data_pool.positive_certainty must be a non-empty subset of {list(CERTAINTIES)}")
    return {
        "source": "datahive",
        "api_version": "v1",
        "countries": countries,  # empty = any country
        "positive_certainty": [c for c in CERTAINTIES if c in set(cert)],
    }


HARDWARE_KEYS = {"allowed_gpus", "max_cpus", "max_memory_mib"}


def validate_hardware(value: Any) -> dict[str, Any]:
    v = _section(value, "hardware", HARDWARE_KEYS)
    # L4 is left out of the default: on 27 Nov Modal queued L4 sandboxes for 15+ minutes.
    if "allowed_gpus" in v and v["allowed_gpus"] is None:
        gpus: list[str] | None = None
    else:
        gpus = sorted(set(_str_list(v.get("allowed_gpus", ["L40S", "T4"]), "hardware.allowed_gpus")))
        if not gpus or set(gpus) - KNOWN_GPUS:
            raise ManifestError(
                f"hardware.allowed_gpus must be null or a non-empty subset of {sorted(KNOWN_GPUS)}"
            )
    return {
        "allowed_gpus": gpus,
        "max_cpus": _int(v.get("max_cpus", 8), "hardware.max_cpus", lo=1, hi=64),
        "max_memory_mib": _int(v.get("max_memory_mib", 32768), "hardware.max_memory_mib", lo=1024, hi=1048576),
    }


LIMIT_DEFAULTS: dict[str, Any] = {
    "max_solution_zip_mb": 10,
    "max_solution_unzipped_mb": 50,
    "max_weights_mb": 2048,
    "image_cap_gb": 10,
    "modal_build_timeout_s": 1800,
    "model_load_timeout_s": 60,
    "eval_timeout_min_s": 300,
    "eval_timeout_per_megapixel_s": 0.05,
}


def validate_limits(value: Any) -> dict[str, Any]:
    v = _section(value, "limits", set(LIMIT_DEFAULTS))
    d = {**LIMIT_DEFAULTS, **v}
    out = {
        "max_solution_zip_mb": _int(d["max_solution_zip_mb"], "limits.max_solution_zip_mb", lo=1, hi=1024),
        "max_solution_unzipped_mb": _int(d["max_solution_unzipped_mb"], "limits.max_solution_unzipped_mb", lo=1, hi=4096),
        "max_weights_mb": _int(d["max_weights_mb"], "limits.max_weights_mb", lo=1, hi=200_000),
        "image_cap_gb": _int(d["image_cap_gb"], "limits.image_cap_gb", lo=1, hi=100),
        "modal_build_timeout_s": _int(d["modal_build_timeout_s"], "limits.modal_build_timeout_s", lo=60, hi=86_400),
        "model_load_timeout_s": _int(d["model_load_timeout_s"], "limits.model_load_timeout_s", lo=1, hi=3_600),
        "eval_timeout_min_s": _int(d["eval_timeout_min_s"], "limits.eval_timeout_min_s", lo=1, hi=86_400),
        "eval_timeout_per_megapixel_s": _num(d["eval_timeout_per_megapixel_s"], "limits.eval_timeout_per_megapixel_s",
                                             lo=0.0, hi=60.0),
    }
    if out["max_solution_unzipped_mb"] < out["max_solution_zip_mb"]:
        raise ManifestError("limits.max_solution_unzipped_mb must be >= max_solution_zip_mb")
    return out


HARNESS_KEYS = {"input_dtype", "prediction_decimals", "max_batch_size"}


def validate_harness(value: Any) -> dict[str, Any]:
    v = _section(value, "harness", HARNESS_KEYS)
    if v.get("input_dtype", "uint16") != "uint16":
        raise ManifestError("harness.input_dtype must be 'uint16' (raw pixels; miners own preprocessing)")
    out: dict[str, Any] = {
        "input_dtype": "uint16",
        "prediction_decimals": _int(v.get("prediction_decimals", 3), "harness.prediction_decimals", lo=1, hi=6),
    }
    # Preserve historical `max_batch_size` on frozen legacy manifests (e.g. testnet-cxr-001)
    # so canonical hashes and admin commands like update_emission_rule remain compatible.
    if "max_batch_size" in v and v["max_batch_size"] is not None:
        out["max_batch_size"] = _int(v["max_batch_size"], "harness.max_batch_size", lo=1, hi=64)
    return out


ROUND_DEFAULTS = {
    "round_size": 10,
    "round_max_size": 15,
    "round_max_wait_s": 129_600,
    "round_sample_size": 100,
    "min_positives_per_label": 15,
    "min_negatives_per_label": 20,
}
ROUND_ALLOWED_KEYS = set(ROUND_DEFAULTS) | {"sampling"}
DRAW_POLICIES = frozenset({"greedy-v1", "balanced-v2"})
DRAW_FILL_MODES = frozenset({"uniform", "normal_first"})
SAMPLING_DEFAULTS: dict[str, Any] = {
    "policy": "balanced-v2",
    "normal_reserve_share": 0.15,
    "single_label_share": 0.50,
    "multi_label_share": 0.20,
    "fill_mode": "uniform",
    "min_normal_studies": 0,
}


def _validate_round_sampling(value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    s = _section(value, "rounds.sampling", set(SAMPLING_DEFAULTS))
    policy = s.get("policy", SAMPLING_DEFAULTS["policy"])
    if not isinstance(policy, str) or policy not in DRAW_POLICIES:
        raise ManifestError(f"rounds.sampling.policy must be one of {sorted(DRAW_POLICIES)}")
    fill_mode = s.get("fill_mode", SAMPLING_DEFAULTS["fill_mode"])
    if not isinstance(fill_mode, str) or fill_mode not in DRAW_FILL_MODES:
        raise ManifestError(f"rounds.sampling.fill_mode must be one of {sorted(DRAW_FILL_MODES)}")
    normal_share = _num(
        s.get("normal_reserve_share", SAMPLING_DEFAULTS["normal_reserve_share"]),
        "rounds.sampling.normal_reserve_share",
        lo=0.0,
        hi=1.0,
    )
    single_share = _num(
        s.get("single_label_share", SAMPLING_DEFAULTS["single_label_share"]),
        "rounds.sampling.single_label_share",
        lo=0.0,
        hi=1.0,
    )
    multi_share = _num(
        s.get("multi_label_share", SAMPLING_DEFAULTS["multi_label_share"]),
        "rounds.sampling.multi_label_share",
        lo=0.0,
        hi=1.0,
    )
    min_normal_studies = _int(
        s.get("min_normal_studies", SAMPLING_DEFAULTS["min_normal_studies"]),
        "rounds.sampling.min_normal_studies",
        lo=0,
        hi=10_000,
    )
    if single_share + multi_share > 1.0 + 1e-9:
        raise ManifestError("rounds.sampling: single_label_share + multi_label_share must be <= 1.0")
    if policy == "greedy-v1":
        balanced_only = [
            k
            for k in (
                "normal_reserve_share",
                "single_label_share",
                "multi_label_share",
                "fill_mode",
                "min_normal_studies",
            )
            if k in s
            and (
                s[k] != SAMPLING_DEFAULTS[k]
                if isinstance(SAMPLING_DEFAULTS[k], (str, int))
                else abs(float(s[k]) - float(SAMPLING_DEFAULTS[k])) > 1e-12
            )
        ]
        if balanced_only:
            raise ManifestError(
                f"rounds.sampling: {balanced_only} apply only when policy is 'balanced-v2', not 'greedy-v1'"
            )
    out: dict[str, Any] = {
        "policy": policy,
        "normal_reserve_share": normal_share,
        "single_label_share": single_share,
        "multi_label_share": multi_share,
        "fill_mode": fill_mode,
    }
    if min_normal_studies > 0:
        out["min_normal_studies"] = min_normal_studies
    # Omit when identical to legacy defaults so historical manifests keep identical hashes.
    if {**out, "min_normal_studies": min_normal_studies} == SAMPLING_DEFAULTS:
        return None
    return out


def validate_rounds(value: Any) -> dict[str, Any]:
    v = _section(value, "rounds", ROUND_ALLOWED_KEYS)
    d = {**ROUND_DEFAULTS, **v}
    out: dict[str, Any] = {
        "round_size": _int(d["round_size"], "rounds.round_size", lo=1, hi=100),
        "round_max_size": _int(d["round_max_size"], "rounds.round_max_size", lo=1, hi=100),
        "round_max_wait_s": _int(d["round_max_wait_s"], "rounds.round_max_wait_s", lo=60, hi=30 * 86_400),
        "round_sample_size": _int(d["round_sample_size"], "rounds.round_sample_size", lo=1, hi=10_000),
        "min_positives_per_label": _int(d["min_positives_per_label"], "rounds.min_positives_per_label", lo=0, hi=10_000),
        "min_negatives_per_label": _int(d["min_negatives_per_label"], "rounds.min_negatives_per_label", lo=0, hi=10_000),
    }
    sampling = _validate_round_sampling(v.get("sampling"))
    if sampling is not None:
        out["sampling"] = sampling
    if out["round_max_size"] < out["round_size"]:
        raise ManifestError(
            f"rounds.round_max_size ({out['round_max_size']}) must be >= rounds.round_size ({out['round_size']})"
        )
    if out["min_positives_per_label"] + out["min_negatives_per_label"] > out["round_sample_size"]:
        raise ManifestError("rounds: min_positives_per_label + min_negatives_per_label exceeds round_sample_size")
    min_normals = int((sampling or {}).get("min_normal_studies", 0))
    if min_normals > out["round_sample_size"]:
        raise ManifestError(
            f"rounds.sampling.min_normal_studies ({min_normals}) exceeds round_sample_size ({out['round_sample_size']})"
        )
    if out["min_positives_per_label"] + min_normals > out["round_sample_size"]:
        raise ManifestError(
            "rounds: min_positives_per_label + sampling.min_normal_studies exceeds round_sample_size"
        )
    return out


# ── scoring ─────────────────────────────────────────────────────────────────

SCORING_KEYS = {
    "name", "metric", "metric_aggregation", "label_aggregation", "efficiency_scaling", "healthy_negative_weight",
    "max_fpr", "auroc", "fbeta", "curve", "weights", "label_weights", "overtake_epsilon",
    "min_overtake_pauroc_gain", "min_overtake_error_reduction", "clinical_overtake_quality_only",
    "require_non_regressing_quality", "anchor_quality_margin",
    "efficiency_overtake", "pricing_version", "min_crown_quality",
}
EFFICIENCY_OVERTAKE_KEYS = {
    "min_speedup_ratio",
    "min_cost_reduction_ratio",
    "max_quality_drop",
    "max_pauroc_drop",
    "max_label_q_drop",
    "max_label_pauroc_drop",
}
METRIC_AGGREGATIONS = frozenset({"arithmetic", "geometric"})
LABEL_AGGREGATIONS = frozenset({"arithmetic", "geometric"})
EFFICIENCY_SCALINGS = frozenset({"linear", "log_ratio"})
CURVE_KEYS = {"chance", "knee", "knee_value", "lower_curvature", "curvature"}
WEIGHT_KEYS = ("quality", "speed", "cost")


def curve_slopes(curve: Mapping[str, float]) -> tuple[float, float]:
    """(slope just below the knee, slope just above it) of the quality curve."""
    alpha = float(curve.get("lower_curvature", 1.0))
    below = alpha * curve["knee_value"] / (curve["knee"] - curve["chance"])
    above = (1 - curve["knee_value"]) * curve["curvature"] / (1 - curve["knee"])
    return below, above


def quality_curve(m: float, curve: Mapping[str, float]) -> float:
    """q(m): linear or convex power-law climb to the knee, then 1-(1-x)^p diminishing returns."""
    m0, k, qk, p = curve["chance"], curve["knee"], curve["knee_value"], curve["curvature"]
    alpha = float(curve.get("lower_curvature", 1.0))
    if m <= m0:
        return 0.0
    if m <= k:
        if alpha == 1.0:
            return qk * (m - m0) / (k - m0)
        return qk * (((m - m0) / (k - m0)) ** alpha)
    m = min(m, 1.0)  # prevent floating-point overshoot (1.0 + eps) from taking a negative base to a fractional power
    return qk + (1 - qk) * (1 - (1 - (m - k) / (1 - k)) ** p)


def _validate_curve(
    value: Any,
    field: str,
    *,
    default_chance: float,
    default_knee: float,
) -> dict[str, float]:
    c = _section(value, field, CURVE_KEYS)
    lower_curvature = _num(c.get("lower_curvature", 1.0), f"{field}.lower_curvature", lo=1.0, hi=10.0)
    curve: dict[str, float] = {
        "chance": _num(c.get("chance", default_chance), f"{field}.chance", lo=0.0, hi=1.0, hi_open=True),
        "knee": _num(c.get("knee", default_knee), f"{field}.knee", lo=0.0, hi=1.0, lo_open=True, hi_open=True),
        "knee_value": _num(c.get("knee_value", 0.8), f"{field}.knee_value", lo=0.0, hi=1.0, lo_open=True, hi_open=True),
        "curvature": _num(c.get("curvature", 2.0), f"{field}.curvature", lo=1.0, hi=10.0),
    }
    # Omit default lower_curvature=1.0 so historical linear-below-knee manifests keep identical hashes.
    if lower_curvature > 1.0:
        curve["lower_curvature"] = lower_curvature
    if curve["knee"] <= curve["chance"]:
        raise ManifestError(f"{field}.knee must be above chance")
    below, above = curve_slopes(curve)
    if above > below + 1e-12:
        raise ManifestError(
            f"{field}: the slope just above the knee ({above:.3f}) is steeper than below it "
            f"({below:.3f}); gains past the knee must be diminishing")
    return curve


def validate_scoring_rule(value: Any, labels: list[str]) -> dict[str, Any]:
    v = _section(value, "scoring_rule", SCORING_KEYS)
    name = v.get("name", DEFAULT_SCORING_RULE_NAME)
    if name not in SCORING_RULE_NAMES:
        raise ManifestError(f"scoring_rule.name must be one of {sorted(SCORING_RULE_NAMES)}")
    if name == SCORING_RULE_V1 and "min_crown_quality" in v:
        raise ManifestError(f"scoring_rule.min_crown_quality applies only to {SCORING_RULE_V2}")
    if name == SCORING_RULE_V1 and "require_non_regressing_quality" in v:
        raise ManifestError(f"scoring_rule.require_non_regressing_quality applies only to {SCORING_RULE_V2}")
    if name == SCORING_RULE_V1 and "clinical_overtake_quality_only" in v:
        raise ManifestError(f"scoring_rule.clinical_overtake_quality_only applies only to {SCORING_RULE_V2}")
    if name == SCORING_RULE_V1 and "anchor_quality_margin" in v:
        raise ManifestError(f"scoring_rule.anchor_quality_margin applies only to {SCORING_RULE_V2}")
    if name == SCORING_RULE_V1 and "efficiency_overtake" in v:
        raise ManifestError(f"scoring_rule.efficiency_overtake applies only to {SCORING_RULE_V2}")
    metric = v.get("metric", "auroc_fbeta")
    if metric not in METRICS:
        raise ManifestError(f"scoring_rule.metric must be one of {sorted(METRICS)}")
    if metric == "auroc_fbeta":
        metric_aggregation = v.get("metric_aggregation", "arithmetic")
        if not isinstance(metric_aggregation, str) or metric_aggregation not in METRIC_AGGREGATIONS:
            raise ManifestError(
                f"scoring_rule.metric_aggregation must be one of {sorted(METRIC_AGGREGATIONS)}"
            )
    else:
        if "metric_aggregation" in v:
            raise ManifestError("scoring_rule.metric_aggregation applies only when metric is 'auroc_fbeta'")
        metric_aggregation = "arithmetic"
    label_aggregation = v.get("label_aggregation", "arithmetic")
    if not isinstance(label_aggregation, str) or label_aggregation not in LABEL_AGGREGATIONS:
        raise ManifestError(
            f"scoring_rule.label_aggregation must be one of {sorted(LABEL_AGGREGATIONS)}"
        )
    efficiency_scaling = v.get("efficiency_scaling", "linear")
    if not isinstance(efficiency_scaling, str) or efficiency_scaling not in EFFICIENCY_SCALINGS:
        raise ManifestError(
            f"scoring_rule.efficiency_scaling must be one of {sorted(EFFICIENCY_SCALINGS)}"
        )
    raw_hnw = v.get("healthy_negative_weight")
    healthy_negative_weight: float | None = None
    if raw_hnw is not None:
        healthy_negative_weight = _num(
            raw_hnw,
            "scoring_rule.healthy_negative_weight",
            lo=0.0,
            hi=1.0,
            lo_open=True,
            hi_open=True,
        )

    auroc: dict[str, Any] | None = None
    fbeta: dict[str, Any] | None = None
    curve: dict[str, float] | None = None
    top_max_fpr: float | None = None
    if metric == "auroc_fbeta":
        if "curve" in v:
            raise ManifestError("scoring_rule.curve applies only when metric is 'auroc' or 'fbeta'; use auroc.curve and fbeta.curve")
        if "max_fpr" in v:
            raise ManifestError("scoring_rule.max_fpr applies only when metric is 'auroc'; use auroc.max_fpr")
        au = _section(v.get("auroc"), "scoring_rule.auroc", {"weight", "curve", "max_fpr"})
        fb = _section(v.get("fbeta"), "scoring_rule.fbeta", {"weight", "beta", "threshold", "curve", "target_prevalence"})
        au_max_fpr = _num(au.get("max_fpr", 1.0), "scoring_rule.auroc.max_fpr", lo=0.0, hi=1.0, lo_open=True)
        auroc = {
            "weight": _num(au.get("weight", 0.8), "scoring_rule.auroc.weight", lo=0.0, hi=1.0, lo_open=True, hi_open=True),
            "curve": _validate_curve(au.get("curve"), "scoring_rule.auroc.curve", default_chance=0.5, default_knee=0.8),
        }
        # Omit default max_fpr=1.0 (full AUROC) so historical manifests keep identical hashes.
        if au_max_fpr < 1.0:
            auroc["max_fpr"] = au_max_fpr
        fbeta = {
            "weight": _num(fb.get("weight", 0.2), "scoring_rule.fbeta.weight", lo=0.0, hi=1.0, lo_open=True, hi_open=True),
            "beta": _num(fb.get("beta", 2.0), "scoring_rule.fbeta.beta", lo=0.0, hi=10.0, lo_open=True),
            "threshold": _num(fb.get("threshold", 0.5), "scoring_rule.fbeta.threshold", lo=0.0, hi=1.0,
                              lo_open=True, hi_open=True),
            "curve": _validate_curve(fb.get("curve"), "scoring_rule.fbeta.curve", default_chance=0.0, default_knee=0.6),
        }
        if fb.get("target_prevalence") is not None:
            fbeta["target_prevalence"] = _num(
                fb["target_prevalence"],
                "scoring_rule.fbeta.target_prevalence",
                lo=0.0,
                hi=1.0,
                lo_open=True,
                hi_open=True,
            )
        if abs(auroc["weight"] + fbeta["weight"] - 1.0) > 1e-9:
            raise ManifestError(
                f"scoring_rule.auroc.weight + scoring_rule.fbeta.weight must sum to 1, "
                f"got {auroc['weight'] + fbeta['weight']}"
            )
    else:
        if "auroc" in v:
            raise ManifestError("scoring_rule.auroc applies only when metric is 'auroc_fbeta'")
        if metric == "fbeta":
            if "max_fpr" in v:
                raise ManifestError("scoring_rule.max_fpr applies only when metric is 'auroc'")
            fb = _section(v.get("fbeta"), "scoring_rule.fbeta", {"beta", "threshold", "target_prevalence"})
            fbeta = {
                "beta": _num(fb.get("beta", 1.0), "scoring_rule.fbeta.beta", lo=0.0, hi=10.0, lo_open=True),
                "threshold": _num(fb.get("threshold", 0.5), "scoring_rule.fbeta.threshold", lo=0.0, hi=1.0,
                                  lo_open=True, hi_open=True),
            }
            if fb.get("target_prevalence") is not None:
                fbeta["target_prevalence"] = _num(
                    fb["target_prevalence"],
                    "scoring_rule.fbeta.target_prevalence",
                    lo=0.0,
                    hi=1.0,
                    lo_open=True,
                    hi_open=True,
                )
        elif "fbeta" in v:
            raise ManifestError("scoring_rule.fbeta applies only when metric is 'fbeta' or 'auroc_fbeta'")
        if metric == "auroc" and "max_fpr" in v:
            mf = _num(v["max_fpr"], "scoring_rule.max_fpr", lo=0.0, hi=1.0, lo_open=True)
            if mf < 1.0:
                top_max_fpr = mf
        # F-beta is chance-adjusted per label against the round's all-positive
        # baseline c0 = (1 + beta^2) * P / ((1 + beta^2) * P + N) into [0, 1]
        # before entering quality_curve, so chance=0.0 maps every trivial
        # constant (all-negative or all-positive) and blind predictor to Q = 0.
        curve = _validate_curve(
            v.get("curve"),
            "scoring_rule.curve",
            default_chance=0.0 if metric == "fbeta" else 0.5,
            default_knee=0.6 if metric == "fbeta" else 0.8,
        )

    w = _section(v.get("weights"), "scoring_rule.weights", set(WEIGHT_KEYS))
    weights = {k: _num(w.get(k, {"quality": 0.7, "speed": 0.15, "cost": 0.15}[k]), f"scoring_rule.weights.{k}",
                       lo=0.0, hi=1.0) for k in WEIGHT_KEYS}
    if abs(sum(weights.values()) - 1.0) > 1e-9:
        raise ManifestError(f"scoring_rule.weights must sum to 1, got {sum(weights.values())}")
    if weights["quality"] <= 0:
        raise ManifestError("scoring_rule.weights.quality must be above 0")

    lw_raw = v.get("label_weights")
    if lw_raw is None:
        label_weights = {lbl: 1.0 for lbl in labels}
    else:
        if not isinstance(lw_raw, Mapping):
            raise ManifestError("scoring_rule.label_weights must be an object")
        lw = {str(k).strip().lower(): val for k, val in lw_raw.items()}
        if len(lw) != len(lw_raw) or set(lw) != set(labels):
            raise ManifestError("scoring_rule.label_weights must name every label exactly once")
        label_weights = {k: _num(lw[k], f"scoring_rule.label_weights.{k}", lo=0.0, hi=100.0, lo_open=True)
                         for k in labels}

    from sandbox.pricing import CURRENT_PRICING_VERSION, PRICING_SCHEDULES

    pricing_version = v.get("pricing_version", CURRENT_PRICING_VERSION)
    if not isinstance(pricing_version, str) or pricing_version not in PRICING_SCHEDULES:
        raise ManifestError(
            f"scoring_rule.pricing_version must be one of {sorted(PRICING_SCHEDULES)}, got {pricing_version!r}"
        )

    raw_min_pauroc_gain = v.get("min_overtake_pauroc_gain")
    min_overtake_pauroc_gain = 0.0
    if raw_min_pauroc_gain is not None:
        if metric not in ("auroc", "auroc_fbeta"):
            raise ManifestError("scoring_rule.min_overtake_pauroc_gain applies only when metric is 'auroc' or 'auroc_fbeta'")
        min_overtake_pauroc_gain = _num(
            raw_min_pauroc_gain,
            "scoring_rule.min_overtake_pauroc_gain",
            lo=0.0,
            hi=0.5,
        )

    raw_min_err_red = v.get("min_overtake_error_reduction")
    min_overtake_error_reduction: float | None = None
    if raw_min_err_red is not None:
        if min_overtake_pauroc_gain <= 0.0:
            raise ManifestError(
                "scoring_rule.min_overtake_error_reduction requires scoring_rule.min_overtake_pauroc_gain > 0"
            )
        min_overtake_error_reduction = _num(
            raw_min_err_red,
            "scoring_rule.min_overtake_error_reduction",
            lo=0.0,
            hi=1.0,
            lo_open=True,
        )

    raw_clinical_q_only = v.get("clinical_overtake_quality_only")
    clinical_overtake_quality_only = False
    if raw_clinical_q_only is not None:
        if not isinstance(raw_clinical_q_only, bool):
            raise ManifestError("scoring_rule.clinical_overtake_quality_only must be a boolean")
        if raw_clinical_q_only and min_overtake_pauroc_gain <= 0.0:
            raise ManifestError(
                "scoring_rule.clinical_overtake_quality_only requires scoring_rule.min_overtake_pauroc_gain > 0"
            )
        clinical_overtake_quality_only = raw_clinical_q_only

    raw_require_non_regressing_q = v.get("require_non_regressing_quality")
    require_non_regressing_quality = False
    if raw_require_non_regressing_q is not None:
        if not isinstance(raw_require_non_regressing_q, bool):
            raise ManifestError("scoring_rule.require_non_regressing_quality must be a boolean")
        require_non_regressing_quality = raw_require_non_regressing_q

    raw_anchor_margin = v.get("anchor_quality_margin")
    anchor_quality_margin: float | None = None
    if raw_anchor_margin is not None:
        anchor_quality_margin = _num(
            raw_anchor_margin,
            "scoring_rule.anchor_quality_margin",
            lo=0.0,
            hi=1.0,
        )

    raw_efficiency_overtake = v.get("efficiency_overtake")
    efficiency_overtake: dict[str, float] | None = None
    if raw_efficiency_overtake is not None:
        if min_overtake_pauroc_gain <= 0.0 and not require_non_regressing_quality:
            raise ManifestError(
                "scoring_rule.efficiency_overtake requires scoring_rule.min_overtake_pauroc_gain > 0 "
                "or scoring_rule.require_non_regressing_quality = true"
            )
        eo = _section(raw_efficiency_overtake, "scoring_rule.efficiency_overtake", EFFICIENCY_OVERTAKE_KEYS)
        if "min_speedup_ratio" not in eo or "min_cost_reduction_ratio" not in eo:
            raise ManifestError(
                "scoring_rule.efficiency_overtake requires both min_speedup_ratio and min_cost_reduction_ratio"
            )
        efficiency_overtake = {
            "min_speedup_ratio": _num(
                eo["min_speedup_ratio"],
                "scoring_rule.efficiency_overtake.min_speedup_ratio",
                lo=1.0,
                hi=100.0,
                lo_open=True,
            ),
            "min_cost_reduction_ratio": _num(
                eo["min_cost_reduction_ratio"],
                "scoring_rule.efficiency_overtake.min_cost_reduction_ratio",
                lo=1.0,
                hi=100.0,
                lo_open=True,
            ),
            "max_quality_drop": _num(
                eo.get("max_quality_drop", 0.0),
                "scoring_rule.efficiency_overtake.max_quality_drop",
                lo=0.0,
                hi=0.05,
            ),
            "max_pauroc_drop": _num(
                eo.get("max_pauroc_drop", 0.0),
                "scoring_rule.efficiency_overtake.max_pauroc_drop",
                lo=0.0,
                hi=0.05,
            ),
        }
        if eo.get("max_label_q_drop") is not None:
            efficiency_overtake["max_label_q_drop"] = _num(
                eo["max_label_q_drop"],
                "scoring_rule.efficiency_overtake.max_label_q_drop",
                lo=0.0,
                hi=0.10,
            )
        if eo.get("max_label_pauroc_drop") is not None:
            efficiency_overtake["max_label_pauroc_drop"] = _num(
                eo["max_label_pauroc_drop"],
                "scoring_rule.efficiency_overtake.max_label_pauroc_drop",
                lo=0.0,
                hi=0.10,
            )

    out: dict[str, Any] = {
        "name": name,
        "metric": metric,
        "pricing_version": pricing_version,
        "weights": weights,
        "label_weights": label_weights,
        "overtake_epsilon": _num(v.get("overtake_epsilon", 0.01), "scoring_rule.overtake_epsilon", lo=0.0, hi=0.5),
    }
    # Omit default min_overtake_pauroc_gain=0.0 so historical manifests keep identical hashes.
    if min_overtake_pauroc_gain > 0.0:
        out["min_overtake_pauroc_gain"] = min_overtake_pauroc_gain
    if min_overtake_error_reduction is not None:
        out["min_overtake_error_reduction"] = min_overtake_error_reduction
    if clinical_overtake_quality_only:
        out["clinical_overtake_quality_only"] = True
    # Omit optional v2 overtake/anchor pins when unset/false so historical manifests keep identical hashes.
    if require_non_regressing_quality:
        out["require_non_regressing_quality"] = True
    if anchor_quality_margin is not None:
        out["anchor_quality_margin"] = anchor_quality_margin
    if efficiency_overtake is not None:
        out["efficiency_overtake"] = efficiency_overtake
    # Omit default metric_aggregation/label_aggregation='arithmetic' and efficiency_scaling='linear'
    # so historical manifests keep identical hashes.
    if metric_aggregation != "arithmetic":
        out["metric_aggregation"] = metric_aggregation
    if label_aggregation != "arithmetic":
        out["label_aggregation"] = label_aggregation
    if efficiency_scaling != "linear":
        out["efficiency_scaling"] = efficiency_scaling
    if healthy_negative_weight is not None:
        out["healthy_negative_weight"] = healthy_negative_weight
    if name == SCORING_RULE_V2:
        out["min_crown_quality"] = _num(
            v.get("min_crown_quality", DEFAULT_MIN_CROWN_QUALITY),
            "scoring_rule.min_crown_quality",
            lo=0.0,
            hi=1.0,
            hi_open=True,
        )
    if curve is not None:
        out["curve"] = curve
    if top_max_fpr is not None:
        out["max_fpr"] = top_max_fpr
    if auroc is not None:
        out["auroc"] = auroc
    if fbeta is not None:
        out["fbeta"] = fbeta
    return out


def round_warnings(rounds: Mapping[str, Any], labels: list[str]) -> list[str]:
    """Non-fatal warnings when positive quotas (+ hard normal floor) exceed round_sample_size without co-occurrence."""
    worst_case_pos = len(labels) * int(rounds["min_positives_per_label"])
    sample_size = int(rounds["round_sample_size"])
    min_normals = int((rounds.get("sampling") or {}).get("min_normal_studies", 0))
    if worst_case_pos > sample_size:
        return [
            f"len(labels) * min_positives_per_label ({len(labels)} * {rounds['min_positives_per_label']} = "
            f"{worst_case_pos}) exceeds round_sample_size ({sample_size}): labels will be skipped unless "
            "DataHive studies carry co-occurring findings; lower min_positives_per_label or raise round_sample_size"
        ]
    if min_normals > 0 and worst_case_pos + min_normals > sample_size:
        return [
            f"len(labels) * min_positives_per_label + sampling.min_normal_studies "
            f"({worst_case_pos} + {min_normals} = {worst_case_pos + min_normals}) exceeds "
            f"round_sample_size ({sample_size}): rounds will void unless DataHive studies carry co-occurring findings"
        ]
    return []


def scoring_warnings(rule: Mapping[str, Any]) -> list[str]:
    """Non-fatal warnings the seed CLI prints.

    Checks two classes of misconfiguration:
      1. Under ``weighted_quality_speed_cost_v1``, warns when speed + cost weight
         could let a trivial constant model (Q = 0) beat a working model at the
         knee (under ``v2``, speed/cost are quality-gated so Q = 0 always scores 0).
      2. When ``healthy_negative_weight`` is combined with partial AUROC
         (``max_fpr < 1.0``), warns if ``healthy_negative_weight + max_fpr > 1.0``:
         other-disease negatives then occupy less than ``max_fpr`` of the ROC FPR
         axis, letting a single-head "abnormal vs normal" detector with zero
         differential diagnosis earn a flat TPR = 1 plateau across
         ``[1 - healthy_negative_weight, max_fpr]``.
    """
    warnings: list[str] = []
    hnw = rule.get("healthy_negative_weight")
    if hnw is not None:
        metric = rule.get("metric")
        if metric == "auroc_fbeta":
            au_max_fpr = float((rule.get("auroc") or {}).get("max_fpr", 1.0))
        elif metric == "auroc":
            au_max_fpr = float(rule.get("max_fpr", 1.0))
        else:
            au_max_fpr = 1.0
        if au_max_fpr < 1.0 and float(hnw) + au_max_fpr > 1.0 + 1e-9:
            warnings.append(
                f"scoring_rule.healthy_negative_weight ({float(hnw):.2f}) + max_fpr ({au_max_fpr:.2f}) > 1.0: "
                "other-disease negatives occupy less than max_fpr of the FPR axis, allowing an abnormal-only "
                f"single-head model to clear pAUROC without differential diagnosis; keep healthy_negative_weight <= {1.0 - au_max_fpr:.2f}"
            )
        elif au_max_fpr < 1.0 and float(hnw) + au_max_fpr > 0.85 + 1e-9:
            rec_max = max(0.0, 0.85 - au_max_fpr)
            warnings.append(
                f"scoring_rule.healthy_negative_weight ({float(hnw):.2f}) + max_fpr ({au_max_fpr:.2f}) > 0.85: "
                "other-disease negative margin above max_fpr is narrow, allowing single-head cardinality/severity "
                "or weak-differential shortcuts on multi-label-heavy rounds; consider keeping "
                f"healthy_negative_weight <= {rec_max:.2f}"
            )
    if rule.get("name") == SCORING_RULE_V2:
        return warnings
    w = rule["weights"]
    if rule.get("metric") == "auroc_fbeta":
        au, fb = rule["auroc"], rule["fbeta"]
        au_w, fb_w = float(au["weight"]), float(fb["weight"])
        au_kv, fb_kv = float(au["curve"]["knee_value"]), float(fb["curve"]["knee_value"])
        if rule.get("metric_aggregation", "arithmetic") == "geometric":
            knee_q = (au_kv ** au_w) * (fb_kv ** fb_w) if (au_kv > 0.0 and fb_kv > 0.0) else 0.0
        else:
            knee_q = au_w * au_kv + fb_w * fb_kv
    else:
        knee_q = float(rule["curve"]["knee_value"])
    if w["speed"] + w["cost"] >= w["quality"] * knee_q:
        warnings.append(
            f"speed + cost weight ({w['speed'] + w['cost']:.2f}) is at least quality weight x knee value "
            f"({w['quality'] * knee_q:.2f}): a trivial constant model could beat a "
            "working one on speed and cost alone"
        )
    return warnings


# ── gates and emissions ─────────────────────────────────────────────────────

GATES_KEYS = {"obfuscation_rules", "weights_formats"}
# Weight file formats g5 accepts. safetensors cannot execute code when loaded,
# unlike pickle-based .pt/.bin checkpoints (decided 27 Nov).
WEIGHT_FORMATS = ("safetensors",)


def validate_gates(value: Any) -> dict[str, Any]:
    v = _section(value, "gates", GATES_KEYS)
    rules = v.get("obfuscation_rules", "radiant-v1")
    if rules != "radiant-v1":
        raise ManifestError("gates.obfuscation_rules must be 'radiant-v1'")
    formats = _str_list(v.get("weights_formats", ["safetensors"]), "gates.weights_formats")
    if not formats or set(formats) - set(WEIGHT_FORMATS):
        raise ManifestError(f"gates.weights_formats must be a non-empty subset of {list(WEIGHT_FORMATS)}")
    return {"obfuscation_rules": rules, "weights_formats": sorted(set(formats))}


EMISSION_KEYS = {"name", "start_weight", "floor_weight", "decay_blocks"}


def validate_emission_rule(value: Any) -> dict[str, Any]:
    """Validate linear_decay emission rule (defaults: start 0.10, floor 0.02, 28,800 blocks / 4 days)."""
    v = _section(value, "emission_rule", EMISSION_KEYS)
    name = v.get("name", "linear_decay")
    if name not in EMISSION_RULE_NAMES:
        raise ManifestError(f"emission_rule.name must be one of {sorted(EMISSION_RULE_NAMES)}")
    start = _num(v.get("start_weight", 0.10), "emission_rule.start_weight", lo=0.0, hi=1.0)
    floor = _num(v.get("floor_weight", 0.02), "emission_rule.floor_weight", lo=0.0, hi=1.0)
    if floor > start:
        raise ManifestError("emission_rule.floor_weight must be <= start_weight")
    return {
        "name": name,
        "start_weight": start,
        "floor_weight": floor,
        "decay_blocks": _int(v.get("decay_blocks", 28_800), "emission_rule.decay_blocks", lo=1, hi=2**31 - 1),
    }
