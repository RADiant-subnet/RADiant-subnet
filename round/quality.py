"""Per-label AUROC / F-beta and diminishing-returns quality curve Q (R6).

Design guarantees:
  - Pure Python + NumPy (no scikit-learn needed on validator hosts; exact match to
    ``sklearn.metrics.roc_auc_score`` including tied-rank midpoint handling).
  - Predictions are rounded to ``prediction_decimals`` (default 3) BEFORE metric
    computation so R8 auditors reproduce every number bit-for-bit.
  - Failed/missing items are scored as maximally wrong (0.0 for positive labels,
    1.0 for negative labels), never skipped.
  - F-beta is chance-adjusted per label against the round's exact all-positive
    baseline ``c0 = (1 + beta^2) * P / ((1 + beta^2) * P + N)`` before applying
    the quality curve, so zero-intelligence constant (all-positive or
    all-negative) and blind random predictors score 0.0 regardless of prevalence.
  - Quality curve ``q(m)`` is applied per eligible label BEFORE weighted averaging,
    so a rare label at 5% prevalence moves Q just as much as one at 50%.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from campaign.models import quality_curve


def binary_auroc(
    y_true: Sequence[int],
    y_score: Sequence[float],
    *,
    max_fpr: float = 1.0,
) -> float | None:
    """Exact binary ROC-AUC (or McClish-standardized partial AUROC when ``max_fpr < 1.0``).

    When ``max_fpr == 1.0``, computes exact Mann-Whitney U with midpoint tie handling
    (identical to ``sklearn.metrics.roc_auc_score``). When ``0 < max_fpr < 1.0``,
    integrates the exact ROC curve over ``FPR in [0, max_fpr]`` (linearly interpolating
    at ``max_fpr`` across tied/interior segments) and applies McClish standardization
    ``0.5 * (1 + (area - min_area) / (max_area - min_area))`` so chance is ``0.5`` and
    perfect separation is ``1.0`` (matching ``sklearn.metrics.roc_auc_score(..., max_fpr=max_fpr)``).

    Returns ``None`` when ``y_true`` has only one class (all 0s or all 1s).
    """
    if not math.isfinite(max_fpr) or not (0.0 < max_fpr <= 1.0):
        raise ValueError(f"max_fpr must be in (0, 1], got {max_fpr!r}")
    n = len(y_true)
    if n == 0 or n != len(y_score):
        raise ValueError("y_true and y_score must be non-empty and equal length")
    n_pos = sum(1 for y in y_true if y)
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return None

    if max_fpr == 1.0:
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

    # Build exact descending-threshold ROC vertices (grouping tied scores).
    order_desc = sorted(range(n), key=lambda i: float(y_score[i]), reverse=True)
    tp = 0
    fp = 0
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
            if y_true[order_desc[k]]:
                tp += 1
            else:
                fp += 1
        fpr = fp / n_neg
        tpr = tp / n_pos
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

    min_area = 0.5 * max_fpr * max_fpr
    max_area = max_fpr
    return float(0.5 * (1.0 + (area - min_area) / (max_area - min_area)))


def binary_fbeta(
    y_true: Sequence[int],
    y_score: Sequence[float],
    *,
    beta: float = 1.0,
    threshold: float = 0.5,
) -> float | None:
    """Binary F-beta score at ``threshold``. Returns ``None`` if only one class exists."""
    n = len(y_true)
    if n == 0 or n != len(y_score):
        raise ValueError("y_true and y_score must be non-empty and equal length")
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


def fbeta_all_positive_baseline(
    positives: int,
    negatives: int,
    *,
    beta: float = 1.0,
) -> float | None:
    """Exact raw F-beta achieved by a trivial all-positive predictor.

    Among all blind (input-independent) predictors with positive rate ``r`` in
    ``[0, 1]``, expected F-beta is strictly increasing in ``r`` and reaches its
    supremum at ``r = 1`` (predicting positive on every study):

        c0 = (1 + beta^2) * P / ((1 + beta^2) * P + N)

    Returns ``None`` when only one class is present (``P == 0`` or ``N == 0``).
    """
    if not math.isfinite(beta) or beta <= 0.0:
        raise ValueError(f"beta must be finite and > 0, got {beta!r}")
    if positives < 0 or negatives < 0:
        raise ValueError("positives and negatives must be non-negative")
    if positives == 0 or negatives == 0:
        return None
    b2 = beta * beta
    num = (1.0 + b2) * positives
    return float(num / (num + negatives))


def chance_adjusted_fbeta(
    raw_fbeta: float,
    positives: int,
    negatives: int,
    *,
    beta: float = 1.0,
) -> float | None:
    """Skill-normalize raw F-beta above the label's all-positive chance baseline.

        m_adj = clip((raw_fbeta - c0) / (1 - c0), 0.0, 1.0)

    Properties (whenever ``P > 0`` and ``N > 0``):
      - All-negative predictor (``raw_fbeta == 0``) -> ``0.0``
      - All-positive predictor (``raw_fbeta == c0``) -> ``0.0``
      - Any blind random predictor -> expected ``<= c0`` -> ``0.0``
      - Perfect predictor (``raw_fbeta == 1``) -> ``1.0``
      - Denominator ``1 - c0 = N / ((1 + beta^2) * P + N)`` is strictly positive.
    """
    c0 = fbeta_all_positive_baseline(positives, negatives, beta=beta)
    if c0 is None:
        return None
    if raw_fbeta <= c0:
        return 0.0
    if raw_fbeta >= 1.0:
        return 1.0
    return float((raw_fbeta - c0) / (1.0 - c0))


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
    label_aggregation = str(rule.get("label_aggregation", "arithmetic"))
    if label_aggregation not in ("arithmetic", "geometric"):
        raise ValueError(f"unsupported label_aggregation: {label_aggregation!r}")
    curve = rule.get("curve")
    auroc_cfg = rule.get("auroc")
    label_weights = rule["label_weights"]
    fbeta_cfg = rule.get("fbeta") or {"beta": 1.0, "threshold": 0.5}

    eval_labels = tuple(eligible_labels) if eligible_labels is not None else all_labels
    eval_set = set(eval_labels)

    failed_items = 0
    item_preds: list[dict[str, float] | None] = []
    for it in items:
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

        if metric_name == "auroc":
            au_max_fpr = float(rule.get("max_fpr", 1.0))
            m_val = binary_auroc(y_true, y_score, max_fpr=au_max_fpr)
            fb_val = None
        elif metric_name == "fbeta":
            au_max_fpr = 1.0
            m_val = binary_fbeta(y_true, y_score, beta=float(fbeta_cfg["beta"]), threshold=float(fbeta_cfg["threshold"]))
            fb_val = None
        elif metric_name == "auroc_fbeta":
            au_max_fpr = float((auroc_cfg or {}).get("max_fpr", 1.0))
            m_val = binary_auroc(y_true, y_score, max_fpr=au_max_fpr)
            fb_val = binary_fbeta(y_true, y_score, beta=float(fbeta_cfg["beta"]), threshold=float(fbeta_cfg["threshold"]))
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
            c0 = fbeta_all_positive_baseline(pos, neg, beta=beta)
            adj = chance_adjusted_fbeta(m_val, pos, neg, beta=beta)
            assert c0 is not None and adj is not None
            q_val = quality_curve(adj, curve)
            entry["chance_baseline"] = round(c0, 6)
            entry["adjusted_metric"] = round(adj, 6)
        elif metric_name == "auroc_fbeta":
            assert auroc_cfg is not None and fb_val is not None
            beta = float(fbeta_cfg["beta"])
            au_weight = float(auroc_cfg["weight"])
            fb_weight = float(fbeta_cfg["weight"])
            c0 = fbeta_all_positive_baseline(pos, neg, beta=beta)
            adj = chance_adjusted_fbeta(fb_val, pos, neg, beta=beta)
            assert c0 is not None and adj is not None
            q_auroc = quality_curve(m_val, auroc_cfg["curve"])
            q_fbeta = quality_curve(adj, fbeta_cfg["curve"])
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
        else:
            assert curve is not None
            q_val = quality_curve(m_val, curve)
            if metric_name == "auroc" and au_max_fpr < 1.0:
                entry["max_fpr"] = round(au_max_fpr, 6)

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
