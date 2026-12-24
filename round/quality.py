"""Per-label AUROC / F-beta and diminishing-returns quality curve Q (R6).

Design guarantees:
  - Pure Python + NumPy (no scikit-learn needed on validator hosts; exact match to
    ``sklearn.metrics.roc_auc_score`` including tied-rank midpoint handling,
    McClish partial AUROC ``max_fpr``, and ``sample_weight``).
  - Predictions are rounded to ``prediction_decimals`` (default 3) BEFORE metric
    computation so R8 auditors reproduce every number bit-for-bit.
  - Failed/missing items are scored as maximally wrong (0.0 for positive labels,
    1.0 for negative labels), never skipped.
  - Optional ``healthy_negative_weight`` stratifies each label's negative weight
    between campaign-negative (all-zero) scans and other-disease scans in both
    ``pAUROC`` and ``F-beta`` so screening specificity on healthy lungs dominates
    even on compact 100-study rounds.
  - Optional ``fbeta.target_prevalence`` evaluates prevalence-adjusted ``F-beta``
    at a target clinic prevalence ``pi*`` (and adjusts the all-positive chance
    baseline ``c0(pi*)`` identically) so miners optimize for low-prevalence
    clinical screening without inflating per-round data spend.
  - F-beta is chance-adjusted per label against the exact all-positive baseline
    before applying the quality curve, so zero-intelligence constant (all-positive
    or all-negative) and blind random predictors score 0.0 regardless of prevalence.
  - Quality curve ``q(m)`` is applied per eligible label BEFORE aggregation,
    so a rare label moves Q just as much as a common one. Optional
    ``metric_aggregation="geometric"`` combines ``q_auroc`` and ``q_fbeta``
    geometrically per label (so a 0%-sensitivity / 100%-FPR uncalibrated head
    scores 0.0 instead of clearing the crown floor on AUROC alone), and optional
    ``label_aggregation="geometric"`` aggregates across eligible labels
    geometrically.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from campaign.models import quality_curve


def min_eligible_labels_for(manifest: Mapping[str, Any]) -> int:
    """Minimum number of eligible labels required for a round to settle instead of voiding.

    Prevents a severely depleted multi-label pool (e.g., 3 of 4 labels skipped) from
    collapsing a 4-disease v2 campaign into a 1-label crown hijack, while still allowing
    skipping a single depleted label on >=3-label v2 campaigns and preserving bit-for-bit
    historical replay for v1 manifests.
    """
    labels = list(manifest.get("labels") or [])
    rounds_cfg = manifest.get("rounds") or {}
    explicit = rounds_cfg.get("min_eligible_labels")
    if explicit is not None:
        return max(1, min(len(labels) or 1, int(explicit)))
    scoring_rule = manifest.get("scoring_rule") or {}
    rule_name = str(scoring_rule.get("name") or "")
    min_crown_q = float(scoring_rule.get("min_crown_quality") or 0.0)
    is_v2 = rule_name == "weighted_quality_speed_cost_v2" or min_crown_q > 0.0
    if is_v2 and len(labels) >= 3:
        return len(labels) - 1
    return 1


def compute_eligible_labels(
    items: Sequence[Mapping[str, Any]],
    manifest: Mapping[str, Any],
    *,
    min_positives: int | None = None,
    min_negatives: int | None = None,
    min_normals: int | None = None,
) -> tuple[list[str], list[str]]:
    """Compute ``(eligible_labels, skipped_labels)`` directly from ground-truth items and effective quotas."""
    labels = [str(lbl) for lbl in manifest["labels"]]
    rounds_cfg = manifest.get("rounds") or {}
    sampling_cfg = rounds_cfg.get("sampling") or {}
    min_pos = int(min_positives) if min_positives is not None else int(rounds_cfg.get("min_positives_per_label", 0))
    min_neg = int(min_negatives) if min_negatives is not None else int(rounds_cfg.get("min_negatives_per_label", 0))
    min_norm = int(min_normals) if min_normals is not None else int(sampling_cfg.get("min_normal_studies", 0))
    scoring_rule = manifest.get("scoring_rule") or {}
    require_other_neg = (
        scoring_rule.get("healthy_negative_weight") is not None and len(labels) > 1
    )

    def _lbl_map(it: Mapping[str, Any]) -> Mapping[str, Any]:
        return it.get("labels") if "labels" in it else (it.get("labels_json") or {})

    valid_normals = sum(
        1 for it in items if all(int(_lbl_map(it).get(lbl, 0)) == 0 for lbl in labels)
    )
    if min_norm > 0 and valid_normals < min_norm:
        return [], list(labels)

    eligible: list[str] = []
    skipped: list[str] = []
    for lbl in labels:
        pos_cnt = sum(1 for it in items if int(_lbl_map(it).get(lbl, 0)) == 1)
        neg_cnt = len(items) - pos_cnt
        strat_ok = True
        if require_other_neg:
            other_neg_cnt = sum(
                1
                for it in items
                if int(_lbl_map(it).get(lbl, 0)) == 0
                and any(int(_lbl_map(it).get(other, 0)) == 1 for other in labels if other != lbl)
            )
            strat_ok = valid_normals >= 1 and other_neg_cnt >= 1
        if pos_cnt >= min_pos and neg_cnt >= min_neg and strat_ok:
            eligible.append(lbl)
        else:
            skipped.append(lbl)
    return eligible, skipped


def stratified_negative_weights(
    y_true: Sequence[int],
    is_campaign_negative: Sequence[bool],
    healthy_negative_weight: float | None,
) -> list[float] | None:
    """Build per-study weights stratifying negative mass between all-zero and other-disease scans.

    Total positive weight equals ``n_pos`` (1.0 per positive) and total negative
    weight equals ``n_neg``, with ``healthy_negative_weight`` share of negative mass
    placed on campaign-negative (all-zero) scans and ``1 - healthy_negative_weight``
    on other-disease scans.

    Returns ``None`` (unweighted) when ``healthy_negative_weight is None`` or when
    only one negative stratum is present (e.g., single-label campaigns).
    """
    if healthy_negative_weight is None:
        return None
    if not math.isfinite(healthy_negative_weight) or not (0.0 < healthy_negative_weight < 1.0):
        raise ValueError(f"healthy_negative_weight must be in (0, 1), got {healthy_negative_weight!r}")
    if len(y_true) != len(is_campaign_negative):
        raise ValueError("y_true and is_campaign_negative must have equal length")

    n_healthy = sum(1 for y, h in zip(y_true, is_campaign_negative) if (not y) and h)
    n_other = sum(1 for y, h in zip(y_true, is_campaign_negative) if (not y) and (not h))
    if n_healthy == 0 or n_other == 0:
        return None

    n_neg = float(n_healthy + n_other)
    w_healthy = n_neg * healthy_negative_weight / n_healthy
    w_other = n_neg * (1.0 - healthy_negative_weight) / n_other
    return [1.0 if y else (w_healthy if h else w_other) for y, h in zip(y_true, is_campaign_negative)]


def binary_auroc(
    y_true: Sequence[int],
    y_score: Sequence[float],
    *,
    max_fpr: float = 1.0,
    sample_weight: Sequence[float] | None = None,
) -> float | None:
    """Exact binary ROC-AUC (or McClish-standardized partial AUROC when ``max_fpr < 1.0``).

    When ``max_fpr == 1.0`` and ``sample_weight is None``, computes exact
    Mann-Whitney U with midpoint tie handling (identical to
    ``sklearn.metrics.roc_auc_score``). When ``0 < max_fpr < 1.0`` or
    ``sample_weight`` is provided, integrates the exact weighted ROC curve over
    ``FPR in [0, max_fpr]`` (linearly interpolating at ``max_fpr`` across tied or
    interior segments) and applies McClish standardization when ``max_fpr < 1.0``
    so chance is ``0.5`` and perfect separation is ``1.0`` (matching
    ``sklearn.metrics.roc_auc_score(..., max_fpr=max_fpr, sample_weight=sample_weight)``).

    Returns ``None`` when ``y_true`` has only one class with positive weight.
    """
    if not math.isfinite(max_fpr) or not (0.0 < max_fpr <= 1.0):
        raise ValueError(f"max_fpr must be in (0, 1], got {max_fpr!r}")
    n = len(y_true)
    if n == 0 or n != len(y_score):
        raise ValueError("y_true and y_score must be non-empty and equal length")
    if sample_weight is not None:
        if len(sample_weight) != n:
            raise ValueError("sample_weight must match length of y_true")
        weights = [float(w) for w in sample_weight]
        if any((not math.isfinite(w)) or w < 0.0 for w in weights):
            raise ValueError("sample_weight entries must be finite and >= 0")
    else:
        weights = None

    if weights is None and max_fpr == 1.0:
        n_pos = sum(1 for y in y_true if y)
        n_neg = n - n_pos
        if n_pos == 0 or n_neg == 0:
            return None
        # Assign 1-based average ranks to tied scores in ascending order.
        order = sorted(range(n), key=lambda i: float(y_score[i]))
        ranks = [0.0] * n
        i = 0
        while i < n:
            j = i
            val = float(y_score[order[i]])
            while j + 1 < n and float(y_score[order[j + 1]]) == val:
                j += 1
            avg_rank = 0.5 * (i + j) + 1.0
            for k in range(i, j + 1):
                ranks[order[k]] = avg_rank
            i = j + 1

        sum_pos_ranks = sum(ranks[idx] for idx in range(n) if y_true[idx])
        u_stat = sum_pos_ranks - n_pos * (n_pos + 1) / 2.0
        return float(u_stat / (n_pos * n_neg))

    if weights is None:
        total_pos_w = float(sum(1 for y in y_true if y))
        total_neg_w = float(n) - total_pos_w
    else:
        total_pos_w = sum(w for y, w in zip(y_true, weights) if y)
        total_neg_w = sum(w for y, w in zip(y_true, weights) if not y)
    if total_pos_w <= 0.0 or total_neg_w <= 0.0:
        return None

    # Build exact descending-threshold (weighted) ROC vertices, grouping tied scores.
    order_desc = sorted(range(n), key=lambda i: float(y_score[i]), reverse=True)
    tp_w = 0.0
    fp_w = 0.0
    prev_fpr = 0.0
    prev_tpr = 0.0
    area = 0.0
    i = 0
    while i < n:
        j = i
        val = float(y_score[order_desc[i]])
        while j + 1 < n and float(y_score[order_desc[j + 1]]) == val:
            j += 1
        for k in range(i, j + 1):
            idx = order_desc[k]
            w = 1.0 if weights is None else weights[idx]
            if y_true[idx]:
                tp_w += w
            else:
                fp_w += w
        fpr = min(1.0, fp_w / total_neg_w)
        tpr = min(1.0, tp_w / total_pos_w)
        if fpr <= max_fpr:
            area += 0.5 * (prev_tpr + tpr) * (fpr - prev_fpr)
            prev_fpr, prev_tpr = fpr, tpr
            if fpr == max_fpr:
                break
        else:
            frac = (max_fpr - prev_fpr) / (fpr - prev_fpr)
            interp_tpr = prev_tpr + frac * (tpr - prev_tpr)
            area += 0.5 * (prev_tpr + interp_tpr) * (max_fpr - prev_fpr)
            break
        i = j + 1

    if max_fpr == 1.0:
        return float(area)
    min_area = 0.5 * max_fpr * max_fpr
    max_area = max_fpr
    return float(0.5 * (1.0 + (area - min_area) / (max_area - min_area)))


def binary_fbeta(
    y_true: Sequence[int],
    y_score: Sequence[float],
    *,
    beta: float = 1.0,
    threshold: float = 0.5,
    sample_weight: Sequence[float] | None = None,
    target_prevalence: float | None = None,
) -> float | None:
    """Binary F-beta score at ``threshold`` with optional negative stratification & prevalence adjustment.

    When ``target_prevalence`` (``pi*`` in ``(0, 1)``) is supplied, computes the
    importance-weighted clinic F-beta from unbiased (optionally stratified) ``TPR``
    and ``FPR``:

        F_beta(pi*) = (1 + beta^2) * TPR / (beta^2 + TPR + ((1 - pi*) / pi*) * FPR)

    which reduces identically to standard ``F_beta`` when ``pi* = P / (P + N)`` and
    ``sample_weight is None``. Returns ``None`` if only one class has positive weight.
    """
    if not math.isfinite(beta) or beta <= 0.0:
        raise ValueError(f"beta must be finite and > 0, got {beta!r}")
    if target_prevalence is not None and (
        not math.isfinite(target_prevalence) or not (0.0 < target_prevalence < 1.0)
    ):
        raise ValueError(f"target_prevalence must be in (0, 1), got {target_prevalence!r}")
    n = len(y_true)
    if n == 0 or n != len(y_score):
        raise ValueError("y_true and y_score must be non-empty and equal length")

    if sample_weight is None and target_prevalence is None:
        n_pos = sum(1 for y in y_true if y)
        if n_pos == 0 or n_pos == n:
            return None
        tp = fp = fn = 0
        for yt, ys in zip(y_true, y_score):
            pred = float(ys) >= threshold
            if yt and pred:
                tp += 1
            elif not yt and pred:
                fp += 1
            elif yt and not pred:
                fn += 1
        if tp == 0:
            return 0.0
        b2 = beta * beta
        denom = (1.0 + b2) * tp + b2 * fn + fp
        return float((1.0 + b2) * tp / denom) if denom > 0 else 0.0

    if sample_weight is not None:
        if len(sample_weight) != n:
            raise ValueError("sample_weight must match length of y_true")
        weights = [float(w) for w in sample_weight]
        if any((not math.isfinite(w)) or w < 0.0 for w in weights):
            raise ValueError("sample_weight entries must be finite and >= 0")
    else:
        weights = [1.0] * n

    pos_w = sum(w for y, w in zip(y_true, weights) if y)
    neg_w = sum(w for y, w in zip(y_true, weights) if not y)
    if pos_w <= 0.0 or neg_w <= 0.0:
        return None

    tp_w = 0.0
    fp_w = 0.0
    for yt, ys, w in zip(y_true, y_score, weights):
        if float(ys) >= threshold:
            if yt:
                tp_w += w
            else:
                fp_w += w

    tpr = tp_w / pos_w
    fpr = fp_w / neg_w
    if tpr <= 0.0:
        return 0.0
    b2 = beta * beta
    if target_prevalence is not None:
        num = (1.0 + b2) * target_prevalence * tpr
        denom = b2 * target_prevalence + target_prevalence * tpr + (1.0 - target_prevalence) * fpr
        return float(num / denom) if denom > 0.0 else 0.0
    neg_to_pos = neg_w / pos_w
    denom = b2 + tpr + neg_to_pos * fpr
    return float((1.0 + b2) * tpr / denom) if denom > 0.0 else 0.0


def fbeta_all_positive_baseline(
    positives: int,
    negatives: int,
    *,
    beta: float = 1.0,
    target_prevalence: float | None = None,
) -> float | None:
    """Exact raw F-beta achieved by a trivial all-positive predictor.

    Among all blind (input-independent) predictors with positive rate ``r`` in
    ``[0, 1]``, expected F-beta is strictly increasing in ``r`` and reaches its
    supremum at ``r = 1`` (predicting positive on every study):

      - Empirical: ``c0 = (1 + beta^2) * P / ((1 + beta^2) * P + N)``
      - Prevalence-adjusted (``target_prevalence = pi*``):
        ``c0(pi*) = (1 + beta^2) * pi* / ((1 + beta^2) * pi* + (1 - pi*))``

    Returns ``None`` when only one class is present (``P == 0`` or ``N == 0``).
    """
    if not math.isfinite(beta) or beta <= 0.0:
        raise ValueError(f"beta must be finite and > 0, got {beta!r}")
    if positives < 0 or negatives < 0:
        raise ValueError("positives and negatives must be non-negative")
    if positives == 0 or negatives == 0:
        return None
    b2 = beta * beta
    if target_prevalence is not None:
        if not math.isfinite(target_prevalence) or not (0.0 < target_prevalence < 1.0):
            raise ValueError(f"target_prevalence must be in (0, 1), got {target_prevalence!r}")
        num = (1.0 + b2) * target_prevalence
        return float(num / (num + (1.0 - target_prevalence)))
    num = (1.0 + b2) * positives
    return float(num / (num + negatives))


def chance_adjusted_fbeta(
    raw_fbeta: float,
    positives: int,
    negatives: int,
    *,
    beta: float = 1.0,
    target_prevalence: float | None = None,
) -> float | None:
    """Skill-normalize raw F-beta above the label's all-positive chance baseline.

        m_adj = clip((raw_fbeta - c0) / (1 - c0), 0.0, 1.0)

    Properties (whenever ``P > 0`` and ``N > 0``):
      - All-negative predictor (``raw_fbeta == 0``) -> ``0.0``
      - All-positive predictor (``raw_fbeta == c0``) -> ``0.0``
      - Any blind random predictor -> expected ``<= c0`` -> ``0.0``
      - Perfect predictor (``raw_fbeta == 1``) -> ``1.0``
      - Denominator ``1 - c0`` is strictly positive.
    """
    c0 = fbeta_all_positive_baseline(positives, negatives, beta=beta, target_prevalence=target_prevalence)
    if c0 is None:
        return None
    b2 = beta * beta
    if target_prevalence is not None:
        one_minus_c0 = (1.0 - target_prevalence) / ((1.0 + b2) * target_prevalence + (1.0 - target_prevalence))
    else:
        one_minus_c0 = negatives / ((1.0 + b2) * positives + negatives)
    tol = min(1e-12, 0.25 * one_minus_c0)
    if raw_fbeta <= c0 + tol:
        return 0.0
    if raw_fbeta >= 1.0 or one_minus_c0 <= 0.0:
        return 1.0
    return float(min(1.0, (raw_fbeta - c0) / one_minus_c0))


@dataclass(frozen=True)
class QualityReport:
    quality: float
    per_label: dict[str, dict[str, Any]]
    eligible_labels: tuple[str, ...]
    skipped_labels: tuple[str, ...]
    failed_items: int


def compute_entry_quality(
    *,
    items: Sequence[Mapping[str, Any]],
    predictions_by_key: Mapping[str, Mapping[str, float] | None],
    key_field: str,
    manifest: Mapping[str, Any],
    eligible_labels: Sequence[str] | None = None,
) -> QualityReport:
    """Compute quality Q and per-label breakdown for one round entry.

    ``items`` are the round's ground-truth items (each carrying ``key_field`` such as
    ``volume_token`` or ``opaque_item_id``, plus ``labels_json`` / ``labels``).
    Missing or ``None`` predictions count as maximally wrong (0.0 for positive,
    1.0 for negative).
    """
    rule = manifest["scoring_rule"]
    all_labels = tuple(manifest["labels"])
    decimals = int(manifest["harness"]["prediction_decimals"])
    metric_name = rule["metric"]
    metric_aggregation = str(rule.get("metric_aggregation", "arithmetic"))
    if metric_aggregation not in ("arithmetic", "geometric"):
        raise ValueError(f"unsupported metric_aggregation: {metric_aggregation!r}")
    label_aggregation = str(rule.get("label_aggregation", "arithmetic"))
    if label_aggregation not in ("arithmetic", "geometric"):
        raise ValueError(f"unsupported label_aggregation: {label_aggregation!r}")
    raw_hnw = rule.get("healthy_negative_weight")
    healthy_neg_weight = float(raw_hnw) if raw_hnw is not None else None
    curve = rule.get("curve")
    auroc_cfg = rule.get("auroc")
    label_weights = rule["label_weights"]
    fbeta_cfg = rule.get("fbeta") or {"beta": 1.0, "threshold": 0.5}
    raw_tp = fbeta_cfg.get("target_prevalence")
    target_prevalence = float(raw_tp) if raw_tp is not None else None

    eval_labels = tuple(eligible_labels) if eligible_labels is not None else all_labels
    eval_set = set(eval_labels)

    failed_items = 0
    item_preds: list[dict[str, float] | None] = []
    is_campaign_negative: list[bool] = []
    for it in items:
        truth_map = it.get("labels_json") if "labels_json" in it else it["labels"]
        is_campaign_negative.append(all(not truth_map[l] for l in all_labels))
        key = str(it[key_field])
        raw_pred = predictions_by_key.get(key)
        if not isinstance(raw_pred, Mapping):
            failed_items += 1
            item_preds.append(None)
            continue
        cleaned: dict[str, float] = {}
        ok = True
        for lbl in all_labels:
            v = raw_pred.get(lbl)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                ok = False
                break
            f = float(v)
            if not 0.0 <= f <= 1.0:
                ok = False
                break
            cleaned[lbl] = round(f, decimals)
        if not ok:
            failed_items += 1
            item_preds.append(None)
        else:
            item_preds.append(cleaned)

    per_label: dict[str, dict[str, Any]] = {}
    used_labels: list[str] = []
    used_terms: list[tuple[float, float]] = []
    skipped_labels: list[str] = []
    weighted_sum = 0.0
    weight_total = 0.0

    for lbl in all_labels:
        y_true: list[int] = []
        y_score: list[float] = []
        for it, pred in zip(items, item_preds):
            truth_map = it.get("labels_json") if "labels_json" in it else it["labels"]
            yt = 1 if truth_map[lbl] else 0
            y_true.append(yt)
            if pred is None:
                # Maximally wrong on failed/missing item: 0.0 if positive, 1.0 if negative.
                y_score.append(0.0 if yt else 1.0)
            else:
                y_score.append(pred[lbl])

        pos = sum(y_true)
        neg = len(y_true) - pos
        if lbl not in eval_set:
            skipped_labels.append(lbl)
            per_label[lbl] = {"included": False, "reason": "quota_unmet", "positives": pos, "negatives": neg}
            continue

        sample_weight = stratified_negative_weights(y_true, is_campaign_negative, healthy_neg_weight)

        if metric_name == "auroc":
            au_max_fpr = float(rule.get("max_fpr", 1.0))
            m_val = binary_auroc(y_true, y_score, max_fpr=au_max_fpr, sample_weight=sample_weight)
            fb_val = None
        elif metric_name == "fbeta":
            au_max_fpr = 1.0
            m_val = binary_fbeta(
                y_true,
                y_score,
                beta=float(fbeta_cfg["beta"]),
                threshold=float(fbeta_cfg["threshold"]),
                sample_weight=sample_weight,
                target_prevalence=target_prevalence,
            )
            fb_val = None
        elif metric_name == "auroc_fbeta":
            au_max_fpr = float((auroc_cfg or {}).get("max_fpr", 1.0))
            m_val = binary_auroc(y_true, y_score, max_fpr=au_max_fpr, sample_weight=sample_weight)
            fb_val = binary_fbeta(
                y_true,
                y_score,
                beta=float(fbeta_cfg["beta"]),
                threshold=float(fbeta_cfg["threshold"]),
                sample_weight=sample_weight,
                target_prevalence=target_prevalence,
            )
        else:
            raise ValueError(f"unsupported metric: {metric_name!r}")

        if m_val is None:
            skipped_labels.append(lbl)
            per_label[lbl] = {"included": False, "reason": "single_class", "positives": pos, "negatives": neg}
            continue

        entry: dict[str, Any] = {
            "included": True,
            "metric": metric_name,
            "raw_metric": round(m_val, 6),
            "weight": float(label_weights[lbl]),
            "positives": pos,
            "negatives": neg,
        }
        if metric_name == "fbeta":
            assert curve is not None
            beta = float(fbeta_cfg["beta"])
            c0 = fbeta_all_positive_baseline(pos, neg, beta=beta, target_prevalence=target_prevalence)
            adj = chance_adjusted_fbeta(m_val, pos, neg, beta=beta, target_prevalence=target_prevalence)
            assert c0 is not None and adj is not None
            q_val = quality_curve(adj, curve)
            entry["chance_baseline"] = round(c0, 6)
            entry["adjusted_metric"] = round(adj, 6)
            if target_prevalence is not None:
                entry["target_prevalence"] = round(target_prevalence, 6)
        elif metric_name == "auroc_fbeta":
            assert auroc_cfg is not None and fb_val is not None
            beta = float(fbeta_cfg["beta"])
            au_weight = float(auroc_cfg["weight"])
            fb_weight = float(fbeta_cfg["weight"])
            c0 = fbeta_all_positive_baseline(pos, neg, beta=beta, target_prevalence=target_prevalence)
            adj = chance_adjusted_fbeta(fb_val, pos, neg, beta=beta, target_prevalence=target_prevalence)
            assert c0 is not None and adj is not None
            q_auroc = quality_curve(m_val, auroc_cfg["curve"])
            q_fbeta = quality_curve(adj, fbeta_cfg["curve"])
            if metric_aggregation == "geometric":
                w_pair = au_weight + fb_weight
                if q_auroc <= 0.0 or q_fbeta <= 0.0 or w_pair <= 0.0:
                    q_val = 0.0
                else:
                    q_val = max(
                        0.0,
                        min(
                            1.0,
                            math.exp((au_weight * math.log(q_auroc) + fb_weight * math.log(q_fbeta)) / w_pair),
                        ),
                    )
            else:
                q_val = au_weight * q_auroc + fb_weight * q_fbeta
            entry.update({
                "auroc": round(m_val, 6),
                "q_auroc": round(q_auroc, 6),
                "fbeta": round(fb_val, 6),
                "chance_baseline": round(c0, 6),
                "adjusted_fbeta": round(adj, 6),
                "q_fbeta": round(q_fbeta, 6),
            })
            if au_max_fpr < 1.0:
                entry["max_fpr"] = round(au_max_fpr, 6)
            if target_prevalence is not None:
                entry["target_prevalence"] = round(target_prevalence, 6)
        else:
            assert curve is not None
            q_val = quality_curve(m_val, curve)
            if metric_name == "auroc" and au_max_fpr < 1.0:
                entry["max_fpr"] = round(au_max_fpr, 6)

        if healthy_neg_weight is not None:
            healthy_neg_cnt = sum(1 for y, h in zip(y_true, is_campaign_negative) if (not y) and h)
            entry["healthy_negative_weight"] = round(healthy_neg_weight, 6)
            entry["healthy_negatives"] = healthy_neg_cnt
            entry["other_disease_negatives"] = neg - healthy_neg_cnt

        entry["q"] = round(q_val, 6)
        w = float(label_weights[lbl])
        weighted_sum += w * q_val
        weight_total += w
        used_terms.append((w, q_val))
        used_labels.append(lbl)
        per_label[lbl] = entry

    if weight_total <= 0:
        Q = 0.0
    elif label_aggregation == "geometric":
        if any(qv <= 0.0 for _, qv in used_terms):
            Q = 0.0
        else:
            Q = max(0.0, min(1.0, math.exp(sum(w * math.log(qv) for w, qv in used_terms) / weight_total)))
    else:
        Q = weighted_sum / weight_total
    return QualityReport(
        quality=round(Q, 6),
        per_label=per_label,
        eligible_labels=tuple(used_labels),
        skipped_labels=tuple(skipped_labels),
        failed_items=failed_items,
    )
