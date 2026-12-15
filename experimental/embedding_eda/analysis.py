"""Quantitative cluster separability metrics, confounder-controlled linear probes, and 2D projections."""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from round.quality import binary_auroc

from .metadata import DEFAULT_CONDITIONS, StudyMetadata
from .models import l2_normalize

logger = logging.getLogger("radiant.eda.analysis")

MIN_SAMPLES_PER_CLASS = 5


def pca_project(X: np.ndarray, n_components: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic SVD-based PCA returning `(projected, explained_variance_ratio)`."""
    arr = np.asarray(X, dtype=np.float64)
    n, d = arr.shape
    k = max(1, min(int(n_components), n, d))
    centered = arr - arr.mean(axis=0, keepdims=True)
    u, s, _vt = np.linalg.svd(centered, full_matrices=False)
    coords = (u[:, :k] * s[:k]).astype(np.float32)
    var = (s**2) / max(1, n - 1)
    total_var = float(var.sum())
    evr = (var[:k] / total_var).astype(np.float32) if total_var > 0 else np.zeros(k, dtype=np.float32)
    return coords, evr


def tsne_project(
    X: np.ndarray,
    *,
    perplexity: float = 30.0,
    pca_dim: int = 50,
    seed: int = 42,
    max_iter: int = 1000,
) -> tuple[np.ndarray, str]:
    """Compute 2D t-SNE over cosine distances (PCA-pre-reduced when high-D), falling back to PCA-2D if sklearn absent."""
    arr = l2_normalize(X)
    n, d = arr.shape
    if n < 5:
        coords, _ = pca_project(arr, 2)
        if coords.shape[1] < 2:
            coords = np.pad(coords, ((0, 0), (0, 2 - coords.shape[1])))
        return coords, "pca_2d"

    try:
        from sklearn.manifold import TSNE
    except ImportError:
        logger.warning("scikit-learn not installed; falling back to PCA-2D instead of t-SNE.")
        coords, _ = pca_project(arr, 2)
        return coords, "pca_2d"

    work = arr
    if d > pca_dim and n > pca_dim:
        work, _ = pca_project(arr, pca_dim)
        work = l2_normalize(work)

    eff_perp = float(min(perplexity, max(2.0, (n - 1) / 3.0)))
    kwargs: dict[str, Any] = {
        "n_components": 2,
        "perplexity": eff_perp,
        "metric": "cosine",
        "init": "pca" if work.shape[1] >= 2 else "random",
        "learning_rate": "auto",
        "random_state": seed,
    }
    # sklearn >=1.5 uses max_iter; older versions used n_iter.
    try:
        tsne = TSNE(max_iter=max_iter, **kwargs)
    except TypeError:
        tsne = TSNE(n_iter=max_iter, **kwargs)
    coords = np.asarray(tsne.fit_transform(work), dtype=np.float32)
    return coords, f"tsne_cosine_p{eff_perp:.0f}"


def umap_project(X: np.ndarray, *, n_neighbors: int = 15, min_dist: float = 0.1, seed: int = 42) -> np.ndarray | None:
    """Optional 2D UMAP projection (returns None if `umap-learn` is not installed)."""
    try:
        import umap  # type: ignore[import-not-found]
    except ImportError:
        return None
    arr = l2_normalize(X)
    n = arr.shape[0]
    if n < 5:
        return None
    eff_k = min(n_neighbors, max(2, n - 1))
    reducer = umap.UMAP(n_components=2, n_neighbors=eff_k, min_dist=min_dist, metric="cosine", random_state=seed)
    return np.asarray(reducer.fit_transform(arr), dtype=np.float32)


def cosine_knn_purity(X: np.ndarray, labels: Sequence[str], *, k: int = 15) -> dict[str, float]:
    """Compute k-NN cosine purity, majority-prior chance baseline, and lift above chance."""
    arr = l2_normalize(X)
    n = arr.shape[0]
    if n < 3 or len(labels) != n:
        return {"knn_purity": 0.0, "chance": 0.0, "purity_lift": 0.0}
    eff_k = min(k, n - 1)
    sim = arr @ arr.T
    np.fill_diagonal(sim, -np.inf)
    # Partition top-k neighbors per row.
    nn_idx = np.argpartition(sim, -eff_k, axis=1)[:, -eff_k:]
    lbl_arr = np.asarray(labels)
    matches = (lbl_arr[nn_idx] == lbl_arr[:, None]).mean(axis=1)
    purity = float(matches.mean())
    counts = Counter(labels)
    chance = float(sum((c / n) ** 2 for c in counts.values()))
    return {
        "knn_purity": round(purity, 4),
        "chance": round(chance, 4),
        "purity_lift": round(purity - chance, 4),
    }


def cosine_silhouette_score(X: np.ndarray, labels: Sequence[str], *, max_samples: int = 3500, seed: int = 42) -> float | None:
    """Exact pure-NumPy cosine silhouette score in `[-1, 1]` (returns None if <2 classes with >=2 samples)."""
    arr = l2_normalize(X)
    n = arr.shape[0]
    if n < 4 or len(labels) != n:
        return None
    if n > max_samples:
        rng = np.random.default_rng(seed)
        idx = rng.choice(n, size=max_samples, replace=False)
        arr = arr[idx]
        labels = [labels[i] for i in idx]
        n = max_samples

    counts = Counter(labels)
    valid_classes = [c for c, cnt in counts.items() if cnt >= 2]
    if len(valid_classes) < 2:
        return None

    dist = np.clip(1.0 - (arr @ arr.T), 0.0, 2.0)
    lbl_arr = np.asarray(labels)
    unique_lbls = sorted(counts.keys())
    class_masks = {c: (lbl_arr == c) for c in unique_lbls}

    sil = np.zeros(n, dtype=np.float64)
    for c in unique_lbls:
        m = class_masks[c]
        cnt = int(m.sum())
        if cnt < 2:
            sil[m] = 0.0
            continue
        intra = dist[np.ix_(m, m)].sum(axis=1) / (cnt - 1)
        inter = np.full(cnt, np.inf, dtype=np.float64)
        for other in unique_lbls:
            if other == c:
                continue
            om = class_masks[other]
            mean_d = dist[np.ix_(m, om)].mean(axis=1)
            inter = np.minimum(inter, mean_d)
        denom = np.maximum(intra, inter)
        sil[m] = np.where(denom > 0, (inter - intra) / denom, 0.0)
    return round(float(sil.mean()), 4)


def _stratified_kfold_indices(y: np.ndarray, n_splits: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    folds: list[list[int]] = [[] for _ in range(n_splits)]
    for cls in sorted(set(y.tolist())):
        idxs = np.where(y == cls)[0].copy()
        rng.shuffle(idxs)
        for pos, idx in enumerate(idxs):
            folds[pos % n_splits].append(int(idx))
    all_idx = np.arange(len(y))
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for f in range(n_splits):
        val = np.array(sorted(folds[f]), dtype=np.int64)
        mask = np.ones(len(y), dtype=bool)
        mask[val] = False
        splits.append((all_idx[mask], val))
    return splits


def _ridge_fit_predict_scores(X_tr: np.ndarray, Y_tr: np.ndarray, X_va: np.ndarray, *, alpha: float = 10.0) -> np.ndarray:
    """Closed-form L2-regularized linear probe (primal when D <= N, dual kernel trick when D > N)."""
    n_tr, d = X_tr.shape
    mu = X_tr.mean(axis=0, keepdims=True)
    Xc = X_tr - mu
    Xv = X_va - mu
    y_mu = Y_tr.mean(axis=0, keepdims=True)
    Yc = Y_tr - y_mu
    if d <= n_tr:
        gram = Xc.T @ Xc
        gram[np.diag_indices(d)] += alpha
        w = np.linalg.solve(gram, Xc.T @ Yc)
        return Xv @ w + y_mu
    gram = Xc @ Xc.T
    gram[np.diag_indices(n_tr)] += alpha
    dual = np.linalg.solve(gram, Yc)
    return (Xv @ Xc.T) @ dual + y_mu


def linear_probe_multiclass(
    X: np.ndarray,
    labels: Sequence[str],
    *,
    n_splits: int = 5,
    alpha: float = 10.0,
    seed: int = 42,
) -> dict[str, Any] | None:
    """5-fold stratified Ridge linear probe returning macro OvR AUROC and balanced accuracy."""
    counts = Counter(labels)
    kept_classes = sorted(c for c, cnt in counts.items() if cnt >= MIN_SAMPLES_PER_CLASS)
    if len(kept_classes) < 2:
        return None
    kept_set = set(kept_classes)
    keep_idx = [i for i, lbl in enumerate(labels) if lbl in kept_set]
    arr = l2_normalize(X[keep_idx]).astype(np.float64)
    class_to_id = {c: idx for idx, c in enumerate(kept_classes)}
    y = np.array([class_to_id[labels[i]] for i in keep_idx], dtype=np.int64)

    min_cls = min(int((y == k).sum()) for k in range(len(kept_classes)))
    eff_splits = min(n_splits, min_cls)
    if eff_splits < 2:
        return None

    k_cls = len(kept_classes)
    Y_onehot = np.zeros((len(y), k_cls), dtype=np.float64)
    Y_onehot[np.arange(len(y)), y] = 1.0
    oof_scores = np.zeros_like(Y_onehot)

    for tr, va in _stratified_kfold_indices(y, eff_splits, seed):
        oof_scores[va] = _ridge_fit_predict_scores(arr[tr], Y_onehot[tr], arr[va], alpha=alpha)

    per_class_auroc: dict[str, float] = {}
    recalls: list[float] = []
    preds = oof_scores.argmax(axis=1)
    for k, cls_name in enumerate(kept_classes):
        y_bin = (y == k).astype(int).tolist()
        au = binary_auroc(y_bin, oof_scores[:, k].tolist())
        if au is not None:
            per_class_auroc[cls_name] = round(au, 4)
        pos_mask = y == k
        recalls.append(float((preds[pos_mask] == k).mean()))

    macro_auroc = round(float(np.mean(list(per_class_auroc.values()))), 4) if per_class_auroc else 0.5
    bal_acc = round(float(np.mean(recalls)), 4) if recalls else 0.0
    return {
        "n_samples": len(y),
        "n_classes": k_cls,
        "classes": kept_classes,
        "macro_auroc": macro_auroc,
        "balanced_accuracy": bal_acc,
        "chance_balanced_accuracy": round(1.0 / k_cls, 4),
        "per_class_auroc": per_class_auroc,
    }


def linear_probe_binary(
    X: np.ndarray,
    y_binary: Sequence[int],
    *,
    n_splits: int = 5,
    alpha: float = 10.0,
    seed: int = 42,
) -> dict[str, Any] | None:
    """5-fold stratified binary Ridge linear probe returning out-of-fold AUROC."""
    y = np.asarray(y_binary, dtype=np.int64)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos < MIN_SAMPLES_PER_CLASS or n_neg < MIN_SAMPLES_PER_CLASS:
        return None
    eff_splits = min(n_splits, n_pos, n_neg)
    if eff_splits < 2:
        return None
    arr = l2_normalize(X).astype(np.float64)
    oof = np.zeros(len(y), dtype=np.float64)
    for tr, va in _stratified_kfold_indices(y, eff_splits, seed):
        oof[va] = _ridge_fit_predict_scores(arr[tr], y[tr, None].astype(np.float64), arr[va], alpha=alpha)[:, 0]
    au = binary_auroc(y.tolist(), oof.tolist())
    if au is None:
        return None
    return {"auroc": round(au, 4), "positives": n_pos, "negatives": n_neg}


def centroid_cosine_similarity(
    X: np.ndarray,
    groups: Sequence[str],
    *,
    min_count: int = 5,
) -> tuple[list[str], np.ndarray]:
    """Compute pairwise cosine similarities between L2-normalized group centroids."""
    arr = l2_normalize(X)
    counts = Counter(groups)
    names = sorted(c for c, cnt in counts.items() if cnt >= min_count)
    if not names:
        return [], np.zeros((0, 0), dtype=np.float32)
    centroids: list[np.ndarray] = []
    grp_arr = np.asarray(groups)
    for name in names:
        mean_vec = arr[grp_arr == name].mean(axis=0, keepdims=True)
        centroids.append(l2_normalize(mean_vec)[0])
    mat = np.stack(centroids, axis=0)
    sim = (mat @ mat.T).astype(np.float32)
    return names, sim


def _top_descriptor_labels(records: Sequence[StudyMetadata], *, top_k: int = 6) -> list[str]:
    """Assign each study to one of the top-K single descriptors (or normal/other/multi)."""
    desc_counts: Counter[str] = Counter()
    for r in records:
        if r.is_diseased and r.primary_descriptor not in ("normal", "unspecified", "multi_descriptor"):
            desc_counts[r.primary_descriptor] += 1
    top_set = {d for d, _ in desc_counts.most_common(top_k)}
    out: list[str] = []
    for r in records:
        if r.is_normal:
            out.append("normal")
        elif r.primary_descriptor in top_set:
            out.append(r.primary_descriptor)
        elif r.primary_descriptor == "multi_descriptor":
            out.append("multi_descriptor")
        elif r.primary_descriptor == "unspecified":
            out.append("unspecified")
        else:
            out.append("other_descriptor")
    return out


def _evaluate_factor(
    X: np.ndarray,
    coords_2d: np.ndarray,
    labels: Sequence[str],
    mask: np.ndarray,
    *,
    exclude_values: set[str] = frozenset(),
    k: int = 15,
    seed: int = 42,
) -> dict[str, Any]:
    idxs = [i for i in range(len(labels)) if bool(mask[i]) and labels[i] not in exclude_values]
    sub_labels = [labels[i] for i in idxs]
    counts = Counter(sub_labels)
    valid = {c for c, cnt in counts.items() if cnt >= MIN_SAMPLES_PER_CLASS}
    idxs = [i for i in idxs if labels[i] in valid]
    sub_labels = [labels[i] for i in idxs]
    if len(set(sub_labels)) < 2 or len(idxs) < 2 * MIN_SAMPLES_PER_CLASS:
        return {"status": "insufficient_data", "n_samples": len(idxs), "class_counts": dict(counts)}

    sub_X = X[idxs]
    sub_2d = coords_2d[idxs]
    probe = linear_probe_multiclass(sub_X, sub_labels, seed=seed)
    knn_hd = cosine_knn_purity(sub_X, sub_labels, k=k)
    sil_hd = cosine_silhouette_score(sub_X, sub_labels, seed=seed)
    # 2D Euclidean-style purity via normalized centered coordinates for visual cluster correlation.
    sil_2d = cosine_silhouette_score(sub_2d - sub_2d.mean(axis=0, keepdims=True), sub_labels, seed=seed)

    macro_au = probe["macro_auroc"] if probe else 0.5
    if macro_au >= 0.80 or (sil_hd is not None and sil_hd >= 0.12):
        verdict = "strong_separation"
    elif macro_au >= 0.65 or knn_hd["purity_lift"] >= 0.08:
        verdict = "moderate_separation"
    else:
        verdict = "weak_or_mixed"

    return {
        "status": "ok",
        "n_samples": len(idxs),
        "class_counts": dict(Counter(sub_labels).most_common()),
        "linear_probe": probe,
        "knn_high_d": knn_hd,
        "silhouette_high_d": sil_hd,
        "silhouette_2d": sil_2d,
        "verdict": verdict,
    }


@dataclass
class ModelAnalysisResult:
    model_name: str
    dim: int
    n_studies: int
    projection_method: str
    coords_2d: np.ndarray
    umap_2d: np.ndarray | None
    pca_evr_2d: tuple[float, float]
    subset_projections: dict[str, dict[str, Any]]
    factors: dict[str, dict[str, Any]]
    per_condition_auroc: dict[str, dict[str, Any]]
    centroid_names: list[str]
    centroid_similarity: np.ndarray

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "dim": self.dim,
            "n_studies": self.n_studies,
            "projection_method": self.projection_method,
            "pca_evr_2d": [round(float(x), 4) for x in self.pca_evr_2d],
            "factors": self.factors,
            "per_condition_auroc": self.per_condition_auroc,
            "centroid_names": self.centroid_names,
            "centroid_similarity": np.round(self.centroid_similarity, 4).tolist(),
        }


def analyze_model_embeddings(
    model_name: str,
    embeddings: np.ndarray,
    records: Sequence[StudyMetadata],
    *,
    target_conditions: Sequence[str] = DEFAULT_CONDITIONS,
    perplexity: float = 30.0,
    knn_k: int = 15,
    seed: int = 42,
    compute_umap: bool = False,
) -> ModelAnalysisResult:
    """Run full 2D projection + confounder-controlled thesis factor analysis for one model."""
    X = l2_normalize(embeddings)
    n = X.shape[0]
    if n != len(records):
        raise ValueError(f"embeddings count ({n}) != metadata records ({len(records)})")

    _, evr = pca_project(X, 2)
    pca_evr_2d = (float(evr[0]), float(evr[1]) if len(evr) > 1 else 0.0)
    coords_2d, method = tsne_project(X, perplexity=perplexity, seed=seed)
    umap_2d = umap_project(X, seed=seed) if compute_umap else None

    all_mask = np.ones(n, dtype=bool)
    normal_mask = np.array([r.is_normal for r in records], dtype=bool)
    diseased_mask = np.array([r.is_diseased for r in records], dtype=bool)
    single_target_mask = np.array([r.primary_condition in target_conditions for r in records], dtype=bool)

    cond_labels = [r.primary_condition for r in records]
    burden_labels = [r.finding_burden for r in records]
    lat_labels = [r.laterality for r in records]
    cert_labels = [r.certainty for r in records]
    loc_labels = [r.location for r in records]
    sex_labels = [r.sex for r in records]
    desc_labels = _top_descriptor_labels(records, top_k=6)
    month_labels = [r.acquisition_month for r in records]

    factors: dict[str, dict[str, Any]] = {
        "condition_primary": _evaluate_factor(
            X, coords_2d, cond_labels, all_mask, exclude_values={"other_finding"}, k=knn_k, seed=seed
        ),
        "condition_single_only": _evaluate_factor(
            X, coords_2d, cond_labels, single_target_mask, k=knn_k, seed=seed
        ),
        "finding_burden": _evaluate_factor(X, coords_2d, burden_labels, all_mask, k=knn_k, seed=seed),
        "laterality_diseased": _evaluate_factor(
            X, coords_2d, lat_labels, diseased_mask, exclude_values={"normal", "unspecified"}, k=knn_k, seed=seed
        ),
        "certainty_diseased": _evaluate_factor(
            X, coords_2d, cert_labels, diseased_mask, exclude_values={"normal", "unspecified"}, k=knn_k, seed=seed
        ),
        "location_diseased": _evaluate_factor(
            X, coords_2d, loc_labels, diseased_mask, exclude_values={"normal", "unspecified"}, k=knn_k, seed=seed
        ),
        "descriptor_diseased": _evaluate_factor(
            X, coords_2d, desc_labels, diseased_mask,
            exclude_values={"normal", "unspecified", "other_descriptor", "multi_descriptor"},
            k=knn_k, seed=seed,
        ),
        "sex_all": _evaluate_factor(X, coords_2d, sex_labels, all_mask, exclude_values={"U"}, k=knn_k, seed=seed),
        "sex_normal_only": _evaluate_factor(
            X, coords_2d, sex_labels, normal_mask, exclude_values={"U"}, k=knn_k, seed=seed
        ),
        "acquisition_month": _evaluate_factor(
            X, coords_2d, month_labels, all_mask, exclude_values={"unknown"}, k=knn_k, seed=seed
        ),
    }

    # Per-condition binary linear probe AUROC: overall AND isolated single-condition vs normal.
    per_condition_auroc: dict[str, dict[str, Any]] = {}
    for cond in target_conditions:
        y_all = [int(r.labels.get(cond, 0)) for r in records]
        overall = linear_probe_binary(X, y_all, seed=seed)
        iso_idxs = [i for i, r in enumerate(records) if r.is_normal or r.primary_condition == cond]
        iso_y = [1 if records[i].primary_condition == cond else 0 for i in iso_idxs]
        isolated = linear_probe_binary(X[iso_idxs], iso_y, seed=seed) if iso_idxs else None
        per_condition_auroc[cond] = {"overall": overall, "isolated_vs_normal": isolated}

    # Confounder-controlled subset t-SNE projections (normal-only and diseased-only).
    subset_projections: dict[str, dict[str, Any]] = {}
    for subset_name, smask in (("normal_only", normal_mask), ("diseased_only", diseased_mask)):
        s_idx = np.where(smask)[0]
        if len(s_idx) >= 10:
            s_coords, s_method = tsne_project(X[s_idx], perplexity=min(perplexity, 25.0), seed=seed)
            subset_projections[subset_name] = {
                "indices": s_idx,
                "coords_2d": s_coords,
                "method": s_method,
            }

    # Centroid similarity matrix across condition combos (min 5 studies).
    centroid_names, centroid_sim = centroid_cosine_similarity(X, [r.condition_combo for r in records], min_count=5)

    return ModelAnalysisResult(
        model_name=model_name,
        dim=int(X.shape[1]),
        n_studies=n,
        projection_method=method,
        coords_2d=coords_2d,
        umap_2d=umap_2d,
        pca_evr_2d=pca_evr_2d,
        subset_projections=subset_projections,
        factors=factors,
        per_condition_auroc=per_condition_auroc,
        centroid_names=centroid_names,
        centroid_similarity=centroid_sim,
    )
