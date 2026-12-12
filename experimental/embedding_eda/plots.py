"""Publication-grade matplotlib visualizations and Markdown report for CXR embedding EDA."""

from __future__ import annotations

import logging
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .analysis import ModelAnalysisResult, _top_descriptor_labels
from .metadata import DEFAULT_CONDITIONS, StudyMetadata, summarize_cohort
from .models import MODEL_REGISTRY

logger = logging.getLogger("radiant.eda.plots")

_CONDITION_COLORS: dict[str, str] = {
    "normal": "#94a3b8",
    "tuberculosis": "#dc2626",
    "silicosis": "#d97706",
    "pneumonia": "#2563eb",
    "fibrosis": "#7c3aed",
    "co-occurring": "#059669",
    "possible_only": "#ec4899",
    "other_finding": "#475569",
}

_FALLBACK_PALETTE: tuple[str, ...] = (
    "#2563eb",
    "#dc2626",
    "#059669",
    "#d97706",
    "#7c3aed",
    "#db2777",
    "#0891b2",
    "#65a30d",
    "#ea580c",
    "#4f46e5",
    "#64748b",
)

_FACTOR_DISPLAY_NAMES: dict[str, str] = {
    "condition_primary": "Condition (All)",
    "condition_single_only": "Condition (Single-Only)",
    "finding_burden": "Finding Burden (0 / 1 / 2+)",
    "laterality_diseased": "Laterality (Diseased)",
    "certainty_diseased": "Certainty (Diseased)",
    "location_diseased": "Location Zone (Diseased)",
    "descriptor_diseased": "Descriptors (Diseased)",
    "sex_all": "Sex M/F (All)",
    "sex_normal_only": "Sex M/F (Normal-Only)",
    "acquisition_month": "Acquisition Month (Confounder)",
}


def _import_pyplot():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError(
            "matplotlib is required to render EDA plots. Run with: "
            "`uv run --with scikit-learn --with matplotlib python -m experimental.embedding_eda ...`"
        ) from exc
    return plt


def _scatter_categorical(
    ax: Any,
    coords: np.ndarray,
    labels: Sequence[str],
    *,
    title: str,
    subtitle: str = "",
    color_map: dict[str, str] | None = None,
    background_values: set[str] = frozenset({"normal", "unspecified", "U", "other_descriptor"}),
    draw_centroids: bool = True,
    max_legend: int = 8,
) -> None:
    counts = Counter(labels)
    if not counts:
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_axis_off()
        return
    # Draw muted/background classes first, then foreground classes ordered by frequency.
    ordered = [c for c, _ in counts.most_common() if c in background_values] + [
        c for c, _ in counts.most_common() if c not in background_values
    ]
    lbl_arr = np.asarray(labels)
    cmap = dict(color_map or {})
    pal_i = 0
    for c in ordered:
        if c not in cmap:
            if c in background_values:
                cmap[c] = "#cbd5e1"
            else:
                cmap[c] = _FALLBACK_PALETTE[pal_i % len(_FALLBACK_PALETTE)]
                pal_i += 1

    for idx_c, c in enumerate(ordered):
        m = lbl_arr == c
        is_bg = c in background_values
        ax.scatter(
            coords[m, 0],
            coords[m, 1],
            s=10 if is_bg else 16,
            alpha=0.30 if is_bg else 0.72,
            c=cmap[c],
            edgecolors="none",
            label=f"{c} ({counts[c]})" if idx_c < max_legend else None,
            rasterized=True,
        )
        if draw_centroids and not is_bg and counts[c] >= 10:
            cx, cy = float(np.median(coords[m, 0])), float(np.median(coords[m, 1]))
            ax.scatter([cx], [cy], s=90, c=cmap[c], edgecolors="black", linewidths=1.2, marker="X", zorder=5)

    ax.set_title(f"{title}\n{subtitle}" if subtitle else title, fontsize=10, fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="best", fontsize=7.5, frameon=True, framealpha=0.85, markerscale=1.4)


def _metric_subtitle(factor_stats: dict[str, Any] | None) -> str:
    if not factor_stats or factor_stats.get("status") != "ok":
        return "insufficient samples"
    lp = factor_stats.get("linear_probe") or {}
    au = lp.get("macro_auroc")
    knn = factor_stats.get("knn_high_d") or {}
    sil = factor_stats.get("silhouette_high_d")
    parts = []
    if au is not None:
        parts.append(f"Probe AUROC={au:.3f}")
    if "purity_lift" in knn:
        parts.append(f"kNN Lift={knn['purity_lift']:+.3f}")
    if sil is not None:
        parts.append(f"Sil={sil:+.3f}")
    return " | ".join(parts)


def plot_condition_overview(
    res: ModelAnalysisResult,
    records: Sequence[StudyMetadata],
    out_path: Path,
) -> Path:
    plt = _import_pyplot()
    spec = MODEL_REGISTRY.get(res.model_name)
    display = spec.display_name if spec else res.model_name

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5), dpi=160)
    _scatter_categorical(
        axes[0],
        res.coords_2d,
        [r.primary_condition for r in records],
        title=f"{display} — Primary Condition ({res.projection_method})",
        subtitle=_metric_subtitle(res.factors.get("condition_primary")),
        color_map=_CONDITION_COLORS,
    )
    # Panel 2: Single vs Co-occurring (showing top co-occurrence combos!)
    combo_counts = Counter(r.condition_combo for r in records if r.primary_condition == "co-occurring")
    top_combos = {c for c, _ in combo_counts.most_common(4)}
    panel2_labels = []
    for r in records:
        if r.primary_condition == "co-occurring":
            panel2_labels.append(r.condition_combo if r.condition_combo in top_combos else "other co-occurring")
        elif r.is_normal:
            panel2_labels.append("normal")
        else:
            panel2_labels.append("single-condition")
    _scatter_categorical(
        axes[1],
        res.coords_2d,
        panel2_labels,
        title=f"{display} — Co-Occurring Combos vs Single-Condition",
        subtitle=_metric_subtitle(res.factors.get("finding_burden")),
        color_map={"normal": "#cbd5e1", "single-condition": "#93c5fd"},
        background_values={"normal", "single-condition"},
    )

    fig.suptitle(
        f"{display} Embedding Space (N={res.n_studies}, D={res.dim}, ZA Staging Cohort)",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def plot_thesis_factors_grid(
    res: ModelAnalysisResult,
    records: Sequence[StudyMetadata],
    out_path: Path,
) -> Path:
    """2x3 grid on identical 2D coordinates comparing Condition, Laterality, Certainty, Sex, Location, Descriptors."""
    plt = _import_pyplot()
    spec = MODEL_REGISTRY.get(res.model_name)
    display = spec.display_name if spec else res.model_name
    desc_labels = _top_descriptor_labels(records, top_k=6)

    panels = [
        ("Primary Condition", [r.primary_condition for r in records], "condition_primary", _CONDITION_COLORS),
        ("Laterality", [r.laterality for r in records], "laterality_diseased",
         {"normal": "#cbd5e1", "left": "#2563eb", "right": "#dc2626", "bilateral": "#059669", "mixed": "#d97706", "unspecified": "#e2e8f0"}),
        ("Certainty", [r.certainty for r in records], "certainty_diseased",
         {"normal": "#cbd5e1", "definite": "#dc2626", "probable": "#d97706", "possible": "#2563eb", "unspecified": "#e2e8f0"}),
        ("Sex / Gender", [r.sex for r in records], "sex_all",
         {"M": "#2563eb", "F": "#db2777", "U": "#cbd5e1"}),
        ("Anatomical Location", [r.location for r in records], "location_diseased",
         {"normal": "#cbd5e1", "upper zone": "#dc2626", "mid zone": "#d97706", "lower zone": "#2563eb", "mixed": "#7c3aed", "diffuse": "#059669", "unspecified": "#e2e8f0"}),
        ("Top Descriptors", desc_labels, "descriptor_diseased", None),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(19, 11.5), dpi=160)
    for ax, (title, lbls, factor_key, cmap) in zip(axes.flat, panels):
        bg = {"U"} if factor_key == "sex_all" else {"normal", "unspecified", "other_descriptor", "multi_descriptor"}
        _scatter_categorical(
            ax,
            res.coords_2d,
            lbls,
            title=title,
            subtitle=_metric_subtitle(res.factors.get(factor_key)),
            color_map=cmap,
            background_values=bg,
        )

    fig.suptitle(
        f"{display} — Thesis Factor Mapping on Identical {res.projection_method} Coordinates (N={res.n_studies}, ZA)",
        fontsize=14,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def plot_confounder_controlled_subsets(
    res: ModelAnalysisResult,
    records: Sequence[StudyMetadata],
    out_path: Path,
) -> Path | None:
    """2x2 subset t-SNE isolating Normal-only Sex and Diseased-only Laterality/Certainty/Location."""
    norm_sub = res.subset_projections.get("normal_only")
    dis_sub = res.subset_projections.get("diseased_only")
    if norm_sub is None and dis_sub is None:
        return None

    plt = _import_pyplot()
    spec = MODEL_REGISTRY.get(res.model_name)
    display = spec.display_name if spec else res.model_name
    fig, axes = plt.subplots(2, 2, figsize=(15, 12), dpi=160)

    if norm_sub is not None:
        n_idx = norm_sub["indices"]
        _scatter_categorical(
            axes[0, 0],
            norm_sub["coords_2d"],
            [records[i].sex for i in n_idx],
            title=f"Normal-Only (n={len(n_idx)}) — Sex (M vs F)",
            subtitle=_metric_subtitle(res.factors.get("sex_normal_only")),
            color_map={"M": "#2563eb", "F": "#db2777", "U": "#cbd5e1"},
            background_values={"U"},
        )
    else:
        axes[0, 0].text(0.5, 0.5, "Insufficient normal studies", ha="center", va="center")
        axes[0, 0].set_axis_off()

    if dis_sub is not None:
        d_idx = dis_sub["indices"]
        d_coords = dis_sub["coords_2d"]
        _scatter_categorical(
            axes[0, 1],
            d_coords,
            [records[i].laterality for i in d_idx],
            title=f"Diseased-Only (n={len(d_idx)}) — Laterality",
            subtitle=_metric_subtitle(res.factors.get("laterality_diseased")),
            color_map={"left": "#2563eb", "right": "#dc2626", "bilateral": "#059669", "mixed": "#d97706", "unspecified": "#cbd5e1"},
        )
        _scatter_categorical(
            axes[1, 0],
            d_coords,
            [records[i].certainty for i in d_idx],
            title=f"Diseased-Only (n={len(d_idx)}) — Certainty",
            subtitle=_metric_subtitle(res.factors.get("certainty_diseased")),
            color_map={"definite": "#dc2626", "probable": "#d97706", "possible": "#2563eb", "unspecified": "#cbd5e1"},
        )
        _scatter_categorical(
            axes[1, 1],
            d_coords,
            [records[i].location for i in d_idx],
            title=f"Diseased-Only (n={len(d_idx)}) — Anatomical Location",
            subtitle=_metric_subtitle(res.factors.get("location_diseased")),
            color_map={"upper zone": "#dc2626", "mid zone": "#d97706", "lower zone": "#2563eb", "mixed": "#7c3aed", "diffuse": "#059669", "unspecified": "#cbd5e1"},
        )
    else:
        for ax in (axes[0, 1], axes[1, 0], axes[1, 1]):
            ax.text(0.5, 0.5, "Insufficient diseased studies", ha="center", va="center")
            ax.set_axis_off()

    fig.suptitle(
        f"{display} — Confounder-Controlled Subset Projections (Normal-Only Sex & Diseased-Only Factors)",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def plot_per_condition_subzones(
    res: ModelAnalysisResult,
    records: Sequence[StudyMetadata],
    out_path: Path,
    *,
    target_conditions: Sequence[str] = DEFAULT_CONDITIONS,
) -> Path:
    """2x2 grid highlighting each condition's isolated vs co-occurring studies on the global t-SNE map."""
    plt = _import_pyplot()
    spec = MODEL_REGISTRY.get(res.model_name)
    display = spec.display_name if spec else res.model_name

    n_cond = len(target_conditions)
    ncols = 2
    nrows = max(1, (n_cond + 1) // 2)
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 5.8 * nrows), dpi=160)
    axes_list = list(np.atleast_1d(axes).flat)

    for ax, cond in zip(axes_list, target_conditions):
        sub_labels = []
        for r in records:
            if r.labels.get(cond, 0) == 1:
                sub_labels.append(f"{cond} (isolated)" if r.primary_condition == cond else f"{cond} (co-occurring)")
            else:
                sub_labels.append("other / negative")
        au_info = res.per_condition_auroc.get(cond, {})
        ov = (au_info.get("overall") or {}).get("auroc")
        iso = (au_info.get("isolated_vs_normal") or {}).get("auroc")
        sub = " | ".join(
            p for p in (f"All AUROC={ov:.3f}" if ov is not None else "", f"Isolated AUROC={iso:.3f}" if iso is not None else "") if p
        )
        _scatter_categorical(
            ax,
            res.coords_2d,
            sub_labels,
            title=f"Target Condition: {cond.title()}",
            subtitle=sub,
            color_map={
                "other / negative": "#cbd5e1",
                f"{cond} (isolated)": _CONDITION_COLORS.get(cond, "#2563eb"),
                f"{cond} (co-occurring)": "#111827",
            },
            background_values={"other / negative"},
        )
    for ax in axes_list[n_cond:]:
        ax.set_axis_off()

    fig.suptitle(f"{display} — Isolated vs Co-Occurring Sub-Zones per Condition", fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def plot_centroid_similarity(res: ModelAnalysisResult, out_path: Path) -> Path | None:
    if len(res.centroid_names) < 2:
        return None
    plt = _import_pyplot()
    spec = MODEL_REGISTRY.get(res.model_name)
    display = spec.display_name if spec else res.model_name

    k = len(res.centroid_names)
    fig, ax = plt.subplots(figsize=(max(7, k * 0.75), max(6, k * 0.65)), dpi=160)
    im = ax.imshow(res.centroid_similarity, cmap="RdYlBu_r", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(k))
    ax.set_yticks(range(k))
    ax.set_xticklabels(res.centroid_names, rotation=40, ha="right", fontsize=8.5)
    ax.set_yticklabels(res.centroid_names, fontsize=8.5)
    for i in range(k):
        for j in range(k):
            val = float(res.centroid_similarity[i, j])
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7.5, color="black" if 0.25 < val < 0.85 else "white")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Centroid Cosine Similarity")
    ax.set_title(f"{display} — Condition-Combo Centroid Cosine Similarity", fontsize=11, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def plot_multi_model_comparison(
    analyses: Sequence[ModelAnalysisResult],
    records: Sequence[StudyMetadata],
    out_dir: Path,
    *,
    target_conditions: Sequence[str] = DEFAULT_CONDITIONS,
) -> list[Path]:
    """Generate cross-model t-SNE grid and the executive Models x Thesis Factors separability heatmap."""
    if not analyses:
        return []
    plt = _import_pyplot()
    created: list[Path] = []

    # 1. Side-by-side t-SNE across all models (colored by primary condition).
    n_models = len(analyses)
    ncols = min(3, n_models)
    nrows = (n_models + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.2 * ncols, 5.6 * nrows), dpi=160)
    axes_list = list(np.atleast_1d(axes).flat)
    cond_labels = [r.primary_condition for r in records]
    for ax, res in zip(axes_list, analyses):
        spec = MODEL_REGISTRY.get(res.model_name)
        display = spec.display_name if spec else res.model_name
        _scatter_categorical(
            ax,
            res.coords_2d,
            cond_labels,
            title=f"{display} (D={res.dim})",
            subtitle=_metric_subtitle(res.factors.get("condition_primary")),
            color_map=_CONDITION_COLORS,
        )
    for ax in axes_list[n_models:]:
        ax.set_axis_off()
    fig.suptitle(f"Cross-Model Embedding Space Comparison — Primary Condition (N={len(records)}, ZA)", fontsize=14, fontweight="bold", y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    p_grid = out_dir / "multi_model_condition_grid.png"
    fig.savefig(p_grid, dpi=160)
    plt.close(fig)
    created.append(p_grid)

    # 2. Models x Thesis Factors separability heatmap (Linear Probe Macro-AUROC + kNN Purity Lift).
    factor_keys = [
        "condition_primary",
        "condition_single_only",
        "finding_burden",
        "laterality_diseased",
        "certainty_diseased",
        "location_diseased",
        "descriptor_diseased",
        "sex_all",
        "sex_normal_only",
        "acquisition_month",
    ]
    model_labels = [MODEL_REGISTRY[r.model_name].display_name if r.model_name in MODEL_REGISTRY else r.model_name for r in analyses]
    auroc_mat = np.full((n_models, len(factor_keys)), np.nan, dtype=np.float64)
    lift_mat = np.full((n_models, len(factor_keys)), np.nan, dtype=np.float64)
    for i, res in enumerate(analyses):
        for j, fk in enumerate(factor_keys):
            st = res.factors.get(fk) or {}
            if st.get("status") == "ok":
                lp = st.get("linear_probe") or {}
                if lp.get("macro_auroc") is not None:
                    auroc_mat[i, j] = float(lp["macro_auroc"])
                knn = st.get("knn_high_d") or {}
                if "purity_lift" in knn:
                    lift_mat[i, j] = float(knn["purity_lift"])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, max(6.5, 1.5 * n_models + 4.0)), dpi=160)
    col_names = [_FACTOR_DISPLAY_NAMES[k] for k in factor_keys]
    for ax, mat, title, vmin, vmax, cmap_name, fmt in (
        (ax1, auroc_mat, "5-Fold High-D Linear Probe Macro-AUROC (0.50 = chance, 1.00 = perfect zone separation)", 0.45, 1.0, "YlGnBu", "{:.3f}"),
        (ax2, lift_mat, "Cosine k-NN Purity Lift Above Class-Prior Chance (k=15)", -0.05, 0.45, "PuBuGn", "{:+.3f}"),
    ):
        im = ax.imshow(np.nan_to_num(mat, nan=vmin), cmap=cmap_name, vmin=vmin, vmax=vmax, aspect="auto")
        ax.set_xticks(range(len(col_names)))
        ax.set_xticklabels(col_names, rotation=28, ha="right", fontsize=9)
        ax.set_yticks(range(n_models))
        ax.set_yticklabels(model_labels, fontsize=9.5, fontweight="bold")
        for i in range(n_models):
            for j in range(len(col_names)):
                val = mat[i, j]
                txt = "n/a" if np.isnan(val) else fmt.format(val)
                mid = (vmin + vmax) / 2.0
                ax.text(j, i, txt, ha="center", va="center", fontsize=8.5, color="white" if (not np.isnan(val) and val > mid + 0.12 * (vmax - vmin)) else "black")
        fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
        ax.set_title(title, fontsize=10.5, fontweight="bold")

    fig.suptitle("Thesis Scorecard: Do CXR Embeddings Separate Conditions, Laterality, Certainty, Gender & Descriptors?", fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    p_heat = out_dir / "multi_model_factors_heatmap.png"
    fig.savefig(p_heat, dpi=160)
    plt.close(fig)
    created.append(p_heat)

    # 3. Per-condition binary linear probe AUROC grouped bar chart across models.
    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=160)
    x = np.arange(len(target_conditions))
    width = 0.78 / max(1, n_models)
    for i, res in enumerate(analyses):
        vals = [
            float(((res.per_condition_auroc.get(c) or {}).get("overall") or {}).get("auroc", np.nan))
            for c in target_conditions
        ]
        offset = (i - (n_models - 1) / 2.0) * width
        bars = ax.bar(x + offset, np.nan_to_num(vals, nan=0.0), width=width, label=model_labels[i], color=_FALLBACK_PALETTE[i % len(_FALLBACK_PALETTE)])
        for bar, v in zip(bars, vals):
            if not np.isnan(v):
                ax.text(bar.get_x() + bar.get_width() / 2.0, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax.axhline(0.5, color="#94a3b8", linestyle="--", linewidth=1.0, label="Chance (0.50)")
    ax.set_xticks(x)
    ax.set_xticklabels([c.title() for c in target_conditions], fontsize=10, fontweight="bold")
    ax.set_ylim(0.4, 1.05)
    ax.set_ylabel("5-Fold Linear Probe Binary AUROC")
    ax.set_title("Per-Condition Separability in Frozen Embedding Space (All ZA Studies)", fontsize=11.5, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    p_bar = out_dir / "multi_model_condition_auroc.png"
    fig.savefig(p_bar, dpi=160)
    plt.close(fig)
    created.append(p_bar)

    return created


def render_all_plots(
    analyses: Sequence[ModelAnalysisResult],
    records: Sequence[StudyMetadata],
    plots_dir: Path,
    *,
    target_conditions: Sequence[str] = DEFAULT_CONDITIONS,
) -> list[Path]:
    """Render all per-model and cross-model EDA plots into ``plots_dir``."""
    plots_dir = Path(plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []
    for res in analyses:
        created.append(plot_condition_overview(res, records, plots_dir / f"01_condition_overview_{res.model_name}.png"))
        created.append(plot_thesis_factors_grid(res, records, plots_dir / f"02_thesis_factors_grid_{res.model_name}.png"))
        p_sub = plot_confounder_controlled_subsets(res, records, plots_dir / f"03_confounder_controlled_{res.model_name}.png")
        if p_sub is not None:
            created.append(p_sub)
        created.append(
            plot_per_condition_subzones(
                res, records, plots_dir / f"04_per_condition_subzones_{res.model_name}.png", target_conditions=target_conditions
            )
        )
        p_sim = plot_centroid_similarity(res, plots_dir / f"05_centroid_similarity_{res.model_name}.png")
        if p_sim is not None:
            created.append(p_sim)
    created.extend(plot_multi_model_comparison(analyses, records, plots_dir, target_conditions=target_conditions))
    return created


def write_eda_markdown_report(
    *,
    records: Sequence[StudyMetadata],
    analyses: Sequence[ModelAnalysisResult],
    model_statuses: dict[str, dict[str, Any]],
    plot_paths: Sequence[Path],
    out_path: Path,
    target_conditions: Sequence[str] = DEFAULT_CONDITIONS,
) -> Path:
    """Write a self-contained Markdown report summarizing cohort stats, thesis scores, and generated plots."""
    cohort = summarize_cohort(records)
    lines: list[str] = [
        "# RADiant Experimental CXR Vector-Embedding EDA Report",
        "",
        "## 1. Cohort Summary (South Africa Staging Pool)",
        "",
        f"- **Studies analyzed:** `{cohort['total_studies']}`",
        f"- **Countries:** `{cohort['countries']}`",
        f"- **Sex distribution:** `{cohort['sex']}`",
        f"- **Primary condition:** `{cohort['primary_condition']}`",
        f"- **Finding burden:** `{cohort['finding_burden']}`",
        f"- **Laterality:** `{cohort['laterality']}`",
        f"- **Certainty:** `{cohort['certainty']}`",
        f"- **Anatomical location:** `{cohort['location']}`",
        f"- **Top descriptors:** `{cohort['top_descriptors']}`",
        "",
        "## 2. Model Run Status",
        "",
        "| Model | Source | Status | Dim | Details |",
        "| :--- | :--- | :--- | ---: | :--- |",
    ]
    for name, info in model_statuses.items():
        spec = MODEL_REGISTRY.get(name)
        src = spec.source if spec else name
        detail = info.get("reason") or (
            f"gpu={info.get('gpu_observed', 'local')}, eval={info.get('eval_s', 0)}s"
            if not info.get("cached")
            else "cached"
        )
        lines.append(f"| `{name}` | `{src}` | **{info.get('status')}** | {info.get('dim', 0)} | {detail} |")

    if analyses:
        lines.extend([
            "",
            "## 3. Thesis Scorecard — High-D Factor Separability (5-Fold Linear Probe Macro-AUROC / k-NN Lift / Silhouette)",
            "",
        ])
        factor_keys = list(_FACTOR_DISPLAY_NAMES.keys())
        header = "| Factor | " + " | ".join(r.model_name for r in analyses) + " |"
        sep = "| :--- | " + " | ".join("---:" for _ in analyses) + " |"
        lines.extend([header, sep])
        for fk in factor_keys:
            cells: list[str] = []
            for r in analyses:
                st = r.factors.get(fk) or {}
                if st.get("status") != "ok":
                    cells.append("n/a")
                else:
                    au = (st.get("linear_probe") or {}).get("macro_auroc", 0.5)
                    lift = (st.get("knn_high_d") or {}).get("purity_lift", 0.0)
                    sil = st.get("silhouette_high_d")
                    sil_str = f"{sil:+.2f}" if sil is not None else "n/a"
                    cells.append(f"**{au:.3f}** (lift {lift:+.2f}, sil {sil_str})")
            lines.append(f"| {_FACTOR_DISPLAY_NAMES[fk]} | " + " | ".join(cells) + " |")

        lines.extend([
            "",
            "## 4. Per-Condition Binary Linear Probe AUROC (All Studies / Isolated-vs-Normal)",
            "",
            "| Condition | " + " | ".join(r.model_name for r in analyses) + " |",
            "| :--- | " + " | ".join("---:" for _ in analyses) + " |",
        ])
        for cond in target_conditions:
            cells = []
            for r in analyses:
                info = r.per_condition_auroc.get(cond) or {}
                ov = (info.get("overall") or {}).get("auroc")
                iso = (info.get("isolated_vs_normal") or {}).get("auroc")
                ov_s = f"{ov:.3f}" if ov is not None else "n/a"
                iso_s = f"{iso:.3f}" if iso is not None else "n/a"
                cells.append(f"{ov_s} / {iso_s}")
            lines.append(f"| `{cond}` | " + " | ".join(cells) + " |")

    if plot_paths:
        lines.extend(["", "## 5. Generated Figures", ""])
        for p in plot_paths:
            rel = p.relative_to(out_path.parent) if p.is_relative_to(out_path.parent) else p
            lines.append(f"- `{rel.as_posix()}`")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path
