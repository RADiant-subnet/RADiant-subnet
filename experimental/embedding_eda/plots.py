"""Publication-grade Seaborn visualizations and Markdown report for CXR embedding EDA."""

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

_BG_FIG = "#ffffff"
_BG_PANEL = "#f8fafc"
_TEXT_PRIMARY = "#0f172a"
_TEXT_MUTED = "#475569"
_BORDER_SUBTLE = "#e2e8f0"

# High-contrast, colorblind-conscious jewel palette tuned for light seaborn panels.
_CONDITION_COLORS: dict[str, str] = {
    "normal": "#cbd5e1",
    "tuberculosis": "#e11d48",
    "silicosis": "#d97706",
    "pneumonia": "#2563eb",
    "fibrosis": "#7c3aed",
    "co-occurring": "#059669",
    "possible_only": "#db2777",
    "other_finding": "#64748b",
}

_FALLBACK_PALETTE: tuple[str, ...] = (
    "#2563eb",
    "#e11d48",
    "#059669",
    "#d97706",
    "#7c3aed",
    "#0891b2",
    "#db2777",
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


def _import_seaborn_pyplot():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import seaborn as sns
    except ImportError as exc:
        raise RuntimeError(
            "seaborn (and matplotlib) are required to render EDA plots. Run with: "
            "`uv run --with scikit-learn --with seaborn python -m experimental.embedding_eda ...`"
        ) from exc

    sns.set_theme(
        style="white",
        context="notebook",
        rc={
            "figure.facecolor": _BG_FIG,
            "axes.facecolor": _BG_PANEL,
            "axes.edgecolor": _BORDER_SUBTLE,
            "axes.linewidth": 0.9,
            "axes.labelcolor": _TEXT_PRIMARY,
            "text.color": _TEXT_PRIMARY,
            "xtick.color": _TEXT_MUTED,
            "ytick.color": _TEXT_MUTED,
            "grid.color": "#e2e8f0",
            "grid.linewidth": 0.7,
            "legend.frameon": True,
            "legend.facecolor": "#ffffff",
            "legend.edgecolor": _BORDER_SUBTLE,
            "legend.framealpha": 0.92,
            "savefig.facecolor": _BG_FIG,
        },
    )
    return sns, plt


def _style_embedding_axes(ax: Any, title: str, subtitle: str = "") -> None:
    ax.set_facecolor(_BG_PANEL)
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_color(_BORDER_SUBTLE)
        ax.spines[side].set_linewidth(0.8)
    ax.set_title(title, fontsize=11, fontweight="bold", color=_TEXT_PRIMARY, pad=18 if subtitle else 8, loc="left")
    if subtitle:
        ax.text(
            0.0,
            1.015,
            subtitle,
            transform=ax.transAxes,
            fontsize=8.3,
            color=_TEXT_MUTED,
            ha="left",
            va="bottom",
        )


def _scatter_categorical(
    sns: Any,
    ax: Any,
    coords: np.ndarray,
    labels: Sequence[str],
    *,
    title: str,
    subtitle: str = "",
    color_map: dict[str, str] | None = None,
    background_values: set[str] | frozenset[str] = frozenset({"normal", "unspecified", "U", "other_descriptor"}),
    draw_centroids: bool = True,
    draw_kde_contours: bool = True,
    max_legend: int = 8,
) -> None:
    counts = Counter(labels)
    if not counts:
        _style_embedding_axes(ax, title, subtitle)
        ax.set_axis_off()
        return

    bg_classes = [c for c, _ in counts.most_common() if c in background_values]
    fg_classes = [c for c, _ in counts.most_common() if c not in background_values]
    ordered = bg_classes + fg_classes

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

    # 1. Muted background points first via seaborn scatterplot.
    if bg_classes:
        bg_mask = np.isin(lbl_arr, bg_classes)
        bg_palette = {c: cmap[c] for c in bg_classes}
        sns.scatterplot(
            x=coords[bg_mask, 0],
            y=coords[bg_mask, 1],
            hue=lbl_arr[bg_mask],
            hue_order=bg_classes,
            palette=bg_palette,
            s=14,
            alpha=0.35,
            linewidth=0,
            legend=False,
            ax=ax,
            zorder=1,
            rasterized=True,
        )

    # 2. Optional soft Seaborn 2-D KDE contours for distinct foreground zones.
    if draw_kde_contours and 1 <= len(fg_classes) <= 6:
        for c in fg_classes:
            if counts[c] < 18:
                continue
            m = lbl_arr == c
            sub_x = coords[m, 0]
            sub_y = coords[m, 1]
            if float(np.std(sub_x)) > 1e-6 and float(np.std(sub_y)) > 1e-6:
                try:
                    sns.kdeplot(
                        x=sub_x,
                        y=sub_y,
                        levels=3,
                        thresh=0.25,
                        gridsize=80,
                        color=cmap[c],
                        linewidths=1.05,
                        alpha=0.40,
                        warn_singular=False,
                        ax=ax,
                        zorder=2,
                    )
                except Exception:
                    pass

    # 3. Crisp foreground points with white hairline edges via seaborn scatterplot.
    if fg_classes:
        fg_mask = np.isin(lbl_arr, fg_classes)
        fg_palette = {c: cmap[c] for c in fg_classes}
        sns.scatterplot(
            x=coords[fg_mask, 0],
            y=coords[fg_mask, 1],
            hue=lbl_arr[fg_mask],
            hue_order=fg_classes,
            palette=fg_palette,
            s=26,
            alpha=0.80,
            edgecolor="#ffffff",
            linewidth=0.28,
            legend=False,
            ax=ax,
            zorder=3,
            rasterized=True,
        )

    # 4. Bold white-ringed cluster medians so zone separation is immediately legible.
    if draw_centroids:
        for c in fg_classes:
            if counts[c] < 10:
                continue
            m = lbl_arr == c
            cx, cy = float(np.median(coords[m, 0])), float(np.median(coords[m, 1]))
            ax.scatter(
                [cx],
                [cy],
                s=115,
                c=cmap[c],
                edgecolors="#ffffff",
                linewidths=1.8,
                marker="D",
                zorder=5,
            )
            ax.scatter(
                [cx],
                [cy],
                s=135,
                facecolors="none",
                edgecolors=_TEXT_PRIMARY,
                linewidths=0.9,
                marker="D",
                zorder=6,
            )

    _style_embedding_axes(ax, title, subtitle)

    # Clean, count-annotated legend handles (foreground first, then muted background).
    from matplotlib.lines import Line2D

    legend_classes = (fg_classes + bg_classes)[:max_legend]
    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=cmap[c],
            markeredgecolor="#ffffff" if c not in background_values else "none",
            markeredgewidth=0.6,
            markersize=6.5,
            alpha=0.95 if c not in background_values else 0.65,
            label=f"{c} ({counts[c]})",
        )
        for c in legend_classes
    ]
    if handles:
        leg = ax.legend(
            handles=handles,
            loc="best",
            fontsize=8.0,
            frameon=True,
            fancybox=True,
            framealpha=0.92,
            borderpad=0.45,
            handletextpad=0.4,
            labelspacing=0.3,
        )
        leg.get_frame().set_edgecolor(_BORDER_SUBTLE)
        leg.get_frame().set_linewidth(0.8)


def _metric_subtitle(factor_stats: dict[str, Any] | None) -> str:
    if not factor_stats or factor_stats.get("status") != "ok":
        return "insufficient samples"
    lp = factor_stats.get("linear_probe") or {}
    au = lp.get("macro_auroc")
    knn = factor_stats.get("knn_high_d") or {}
    sil = factor_stats.get("silhouette_high_d")
    parts = []
    if au is not None:
        parts.append(f"Probe AUROC = {au:.3f}")
    if "purity_lift" in knn:
        parts.append(f"kNN Lift = {knn['purity_lift']:+.3f}")
    if sil is not None:
        parts.append(f"Sil = {sil:+.3f}")
    return "  ·  ".join(parts)


def plot_condition_overview(
    res: ModelAnalysisResult,
    records: Sequence[StudyMetadata],
    out_path: Path,
) -> Path:
    sns, plt = _import_seaborn_pyplot()
    spec = MODEL_REGISTRY.get(res.model_name)
    display = spec.display_name if spec else res.model_name

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.8), dpi=180)
    _scatter_categorical(
        sns,
        axes[0],
        res.coords_2d,
        [r.primary_condition for r in records],
        title=f"Primary Condition ({res.projection_method})",
        subtitle=_metric_subtitle(res.factors.get("condition_primary")),
        color_map=_CONDITION_COLORS,
    )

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
        sns,
        axes[1],
        res.coords_2d,
        panel2_labels,
        title="Co-Occurring Combos vs Single-Condition",
        subtitle=_metric_subtitle(res.factors.get("finding_burden")),
        color_map={"normal": "#cbd5e1", "single-condition": "#93c5fd"},
        background_values={"normal", "single-condition"},
    )

    fig.suptitle(
        f"{display} Embedding Space  (N = {res.n_studies:,}, D = {res.dim}, South Africa Staging Cohort)",
        fontsize=13.5,
        fontweight="bold",
        color=_TEXT_PRIMARY,
        y=0.98,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94), w_pad=2.0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_thesis_factors_grid(
    res: ModelAnalysisResult,
    records: Sequence[StudyMetadata],
    out_path: Path,
) -> Path:
    """2x3 Seaborn grid on identical 2D coordinates comparing Condition, Laterality, Certainty, Sex, Location, Descriptors."""
    sns, plt = _import_seaborn_pyplot()
    spec = MODEL_REGISTRY.get(res.model_name)
    display = spec.display_name if spec else res.model_name
    desc_labels = _top_descriptor_labels(records, top_k=6)

    panels = [
        ("Primary Condition", [r.primary_condition for r in records], "condition_primary", _CONDITION_COLORS),
        (
            "Laterality",
            [r.laterality for r in records],
            "laterality_diseased",
            {"normal": "#cbd5e1", "left": "#2563eb", "right": "#e11d48", "bilateral": "#059669", "mixed": "#d97706", "unspecified": "#e2e8f0"},
        ),
        (
            "Certainty",
            [r.certainty for r in records],
            "certainty_diseased",
            {"normal": "#cbd5e1", "definite": "#e11d48", "probable": "#d97706", "possible": "#2563eb", "unspecified": "#e2e8f0"},
        ),
        (
            "Sex / Gender",
            [r.sex for r in records],
            "sex_all",
            {"M": "#2563eb", "F": "#db2777", "U": "#cbd5e1"},
        ),
        (
            "Anatomical Location",
            [r.location for r in records],
            "location_diseased",
            {"normal": "#cbd5e1", "upper zone": "#e11d48", "mid zone": "#d97706", "lower zone": "#2563eb", "mixed": "#7c3aed", "diffuse": "#059669", "unspecified": "#e2e8f0"},
        ),
        ("Top Descriptors", desc_labels, "descriptor_diseased", None),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(19.5, 12.0), dpi=180)
    for ax, (title, lbls, factor_key, cmap) in zip(axes.flat, panels):
        bg = {"U"} if factor_key == "sex_all" else {"normal", "unspecified", "other_descriptor", "multi_descriptor"}
        _scatter_categorical(
            sns,
            ax,
            res.coords_2d,
            lbls,
            title=title,
            subtitle=_metric_subtitle(res.factors.get(factor_key)),
            color_map=cmap,
            background_values=bg,
        )

    fig.suptitle(
        f"{display} — Thesis Factor Mapping on Identical {res.projection_method} Coordinates (N = {res.n_studies:,}, ZA)",
        fontsize=14.5,
        fontweight="bold",
        color=_TEXT_PRIMARY,
        y=0.99,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96), h_pad=2.4, w_pad=1.8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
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

    sns, plt = _import_seaborn_pyplot()
    spec = MODEL_REGISTRY.get(res.model_name)
    display = spec.display_name if spec else res.model_name
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 12.2), dpi=180)

    if norm_sub is not None:
        n_idx = norm_sub["indices"]
        _scatter_categorical(
            sns,
            axes[0, 0],
            norm_sub["coords_2d"],
            [records[i].sex for i in n_idx],
            title=f"Normal-Only (n = {len(n_idx):,}) — Sex (M vs F)",
            subtitle=_metric_subtitle(res.factors.get("sex_normal_only")),
            color_map={"M": "#2563eb", "F": "#db2777", "U": "#cbd5e1"},
            background_values={"U"},
        )
    else:
        axes[0, 0].text(0.5, 0.5, "Insufficient normal studies", ha="center", va="center", color=_TEXT_MUTED)
        axes[0, 0].set_axis_off()

    if dis_sub is not None:
        d_idx = dis_sub["indices"]
        d_coords = dis_sub["coords_2d"]
        _scatter_categorical(
            sns,
            axes[0, 1],
            d_coords,
            [records[i].laterality for i in d_idx],
            title=f"Diseased-Only (n = {len(d_idx):,}) — Laterality",
            subtitle=_metric_subtitle(res.factors.get("laterality_diseased")),
            color_map={"left": "#2563eb", "right": "#e11d48", "bilateral": "#059669", "mixed": "#d97706", "unspecified": "#cbd5e1"},
        )
        _scatter_categorical(
            sns,
            axes[1, 0],
            d_coords,
            [records[i].certainty for i in d_idx],
            title=f"Diseased-Only (n = {len(d_idx):,}) — Certainty",
            subtitle=_metric_subtitle(res.factors.get("certainty_diseased")),
            color_map={"definite": "#e11d48", "probable": "#d97706", "possible": "#2563eb", "unspecified": "#cbd5e1"},
        )
        _scatter_categorical(
            sns,
            axes[1, 1],
            d_coords,
            [records[i].location for i in d_idx],
            title=f"Diseased-Only (n = {len(d_idx):,}) — Anatomical Location",
            subtitle=_metric_subtitle(res.factors.get("location_diseased")),
            color_map={"upper zone": "#e11d48", "mid zone": "#d97706", "lower zone": "#2563eb", "mixed": "#7c3aed", "diffuse": "#059669", "unspecified": "#cbd5e1"},
        )
    else:
        for ax in (axes[0, 1], axes[1, 0], axes[1, 1]):
            ax.text(0.5, 0.5, "Insufficient diseased studies", ha="center", va="center", color=_TEXT_MUTED)
            ax.set_axis_off()

    fig.suptitle(
        f"{display} — Confounder-Controlled Subsets (Normal-Only Sex & Diseased-Only Clinical Factors)",
        fontsize=13.5,
        fontweight="bold",
        color=_TEXT_PRIMARY,
        y=0.99,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96), h_pad=2.4, w_pad=2.0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_per_condition_subzones(
    res: ModelAnalysisResult,
    records: Sequence[StudyMetadata],
    out_path: Path,
    *,
    target_conditions: Sequence[str] = DEFAULT_CONDITIONS,
) -> Path:
    """2x2 Seaborn grid highlighting each condition's isolated vs co-occurring studies on the global map."""
    sns, plt = _import_seaborn_pyplot()
    spec = MODEL_REGISTRY.get(res.model_name)
    display = spec.display_name if spec else res.model_name

    n_cond = len(target_conditions)
    ncols = 2
    nrows = max(1, (n_cond + 1) // 2)
    fig, axes = plt.subplots(nrows, ncols, figsize=(14.5, 6.0 * nrows), dpi=180)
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
        sub = "  ·  ".join(
            p for p in (f"All AUROC = {ov:.3f}" if ov is not None else "", f"Isolated AUROC = {iso:.3f}" if iso is not None else "") if p
        )
        _scatter_categorical(
            sns,
            ax,
            res.coords_2d,
            sub_labels,
            title=f"Target Condition: {cond.title()}",
            subtitle=sub,
            color_map={
                "other / negative": "#cbd5e1",
                f"{cond} (isolated)": _CONDITION_COLORS.get(cond, "#2563eb"),
                f"{cond} (co-occurring)": "#0f172a",
            },
            background_values={"other / negative"},
        )
    for ax in axes_list[n_cond:]:
        ax.set_axis_off()

    fig.suptitle(
        f"{display} — Isolated vs Co-Occurring Sub-Zones per Pathology",
        fontsize=13.5,
        fontweight="bold",
        color=_TEXT_PRIMARY,
        y=0.99,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96), h_pad=2.4, w_pad=2.0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_centroid_similarity(res: ModelAnalysisResult, out_path: Path) -> Path | None:
    if len(res.centroid_names) < 2:
        return None
    sns, plt = _import_seaborn_pyplot()
    spec = MODEL_REGISTRY.get(res.model_name)
    display = spec.display_name if spec else res.model_name

    k = len(res.centroid_names)
    fig, ax = plt.subplots(figsize=(max(7.5, k * 0.85), max(6.5, k * 0.72)), dpi=180)
    cmap = sns.color_palette("mako_r", as_cmap=True)
    sns.heatmap(
        res.centroid_similarity,
        annot=True,
        fmt=".2f",
        cmap=cmap,
        vmin=0.0,
        vmax=1.0,
        square=True,
        linewidths=1.0,
        linecolor="#ffffff",
        xticklabels=res.centroid_names,
        yticklabels=res.centroid_names,
        annot_kws={"fontsize": 8.5, "fontweight": "semibold"},
        cbar_kws={"shrink": 0.82, "label": "Centroid Cosine Similarity"},
        ax=ax,
    )
    ax.set_xticklabels(ax.get_xticklabels(), rotation=38, ha="right", fontsize=9)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=9)
    ax.set_title(
        f"{display} — Condition-Combo Centroid Cosine Similarity",
        fontsize=12,
        fontweight="bold",
        color=_TEXT_PRIMARY,
        pad=12,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_multi_model_comparison(
    analyses: Sequence[ModelAnalysisResult],
    records: Sequence[StudyMetadata],
    out_dir: Path,
    *,
    target_conditions: Sequence[str] = DEFAULT_CONDITIONS,
) -> list[Path]:
    """Generate cross-model Seaborn t-SNE grid, executive Thesis Scorecard heatmaps, and grouped AUROC barplot."""
    if not analyses:
        return []
    sns, plt = _import_seaborn_pyplot()
    created: list[Path] = []

    # 1. Side-by-side t-SNE across all models (colored by primary condition).
    n_models = len(analyses)
    ncols = min(3, n_models)
    nrows = (n_models + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.5 * ncols, 5.9 * nrows), dpi=180)
    axes_list = list(np.atleast_1d(axes).flat)
    cond_labels = [r.primary_condition for r in records]
    for ax, res in zip(axes_list, analyses):
        spec = MODEL_REGISTRY.get(res.model_name)
        display = spec.display_name if spec else res.model_name
        _scatter_categorical(
            sns,
            ax,
            res.coords_2d,
            cond_labels,
            title=f"{display} (D = {res.dim})",
            subtitle=_metric_subtitle(res.factors.get("condition_primary")),
            color_map=_CONDITION_COLORS,
        )
    for ax in axes_list[n_models:]:
        ax.set_axis_off()
    fig.suptitle(
        f"Cross-Model Embedding Space Comparison — Primary Condition (N = {len(records):,}, ZA)",
        fontsize=14.5,
        fontweight="bold",
        color=_TEXT_PRIMARY,
        y=0.99,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=2.4, w_pad=1.8)
    p_grid = out_dir / "multi_model_condition_grid.png"
    fig.savefig(p_grid, dpi=180, bbox_inches="tight")
    plt.close(fig)
    created.append(p_grid)

    # 2. Models x Thesis Factors separability Seaborn heatmaps (Linear Probe Macro-AUROC + kNN Purity Lift).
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

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13.8, max(7.2, 1.55 * n_models + 4.4)), dpi=180)
    col_names = [_FACTOR_DISPLAY_NAMES[k] for k in factor_keys]

    for ax, mat, title, vmin, vmax, cmap_obj, fmt, cbar_label in (
        (
            ax1,
            auroc_mat,
            "5-Fold High-D Linear Probe Macro-AUROC  (0.50 = chance · 1.00 = perfect zone separation)",
            0.48,
            1.0,
            sns.color_palette("mako_r", as_cmap=True),
            ".3f",
            "Macro-AUROC",
        ),
        (
            ax2,
            lift_mat,
            "Cosine k-NN Purity Lift Above Class-Prior Chance  (k = 15)",
            -0.05,
            0.45,
            sns.color_palette("crest", as_cmap=True),
            "+.3f",
            "k-NN Purity Lift",
        ),
    ):
        mask = np.isnan(mat)
        ax.set_facecolor("#f1f5f9")
        sns.heatmap(
            mat,
            mask=mask,
            annot=True,
            fmt=fmt,
            cmap=cmap_obj,
            vmin=vmin,
            vmax=vmax,
            linewidths=1.1,
            linecolor="#ffffff",
            xticklabels=col_names,
            yticklabels=model_labels,
            annot_kws={"fontsize": 9.0, "fontweight": "semibold"},
            cbar_kws={"shrink": 0.85, "pad": 0.02, "label": cbar_label},
            ax=ax,
        )
        # Mark masked NaN cells explicitly with muted "n/a".
        for r_idx in range(n_models):
            for c_idx in range(len(col_names)):
                if mask[r_idx, c_idx]:
                    ax.text(c_idx + 0.5, r_idx + 0.5, "n/a", ha="center", va="center", fontsize=8.2, color="#94a3b8")
        ax.set_xticklabels(ax.get_xticklabels(), rotation=26, ha="right", fontsize=9.2)
        ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=9.8, fontweight="bold")
        ax.set_title(title, fontsize=11, fontweight="bold", color=_TEXT_PRIMARY, pad=10, loc="left")

    fig.suptitle(
        "Thesis Scorecard: Do CXR Embeddings Separate Conditions, Laterality, Certainty, Gender & Descriptors?",
        fontsize=13.5,
        fontweight="bold",
        color=_TEXT_PRIMARY,
        y=0.99,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96), h_pad=2.6)
    p_heat = out_dir / "multi_model_factors_heatmap.png"
    fig.savefig(p_heat, dpi=180, bbox_inches="tight")
    plt.close(fig)
    created.append(p_heat)

    # 3. Per-condition binary linear probe AUROC grouped Seaborn barplot across models.
    bar_conds: list[str] = []
    bar_models: list[str] = []
    bar_vals: list[float] = []
    for i, res in enumerate(analyses):
        m_lbl = model_labels[i]
        for cond in target_conditions:
            val = ((res.per_condition_auroc.get(cond) or {}).get("overall") or {}).get("auroc")
            bar_conds.append(cond.title())
            bar_models.append(m_lbl)
            bar_vals.append(float(val) if val is not None else np.nan)

    with sns.axes_style("whitegrid", {"axes.facecolor": _BG_PANEL, "grid.color": _BORDER_SUBTLE}):
        fig, ax = plt.subplots(figsize=(11.2, 5.6), dpi=180)
        palette = [_FALLBACK_PALETTE[i % len(_FALLBACK_PALETTE)] for i in range(max(1, n_models))]
        sns.barplot(
            x=bar_conds,
            y=bar_vals,
            hue=bar_models,
            hue_order=model_labels,
            palette=palette,
            edgecolor="#ffffff",
            linewidth=0.8,
            ax=ax,
        )
        for container in ax.containers:
            for bar in container:
                h = bar.get_height()
                if np.isfinite(h) and h > 0:
                    ax.text(
                        bar.get_x() + bar.get_width() / 2.0,
                        h + 0.012,
                        f"{h:.2f}",
                        ha="center",
                        va="bottom",
                        fontsize=8.0,
                        fontweight="semibold",
                        color=_TEXT_PRIMARY,
                    )
        ax.axhline(0.5, color="#64748b", linestyle="--", linewidth=1.1, label="Chance (0.50)")
        ax.set_ylim(0.40, 1.07)
        ax.set_xlabel("")
        ax.set_ylabel("5-Fold Linear Probe Binary AUROC", fontsize=10.5, fontweight="semibold")
        ax.set_title(
            "Per-Condition Separability in Frozen Embedding Space  (All South Africa Studies)",
            fontsize=12.5,
            fontweight="bold",
            color=_TEXT_PRIMARY,
            pad=12,
            loc="left",
        )
        ax.tick_params(axis="x", labelsize=10.5)
        sns.despine(ax=ax)
        leg = ax.legend(title="Embedding Model", loc="lower right", fontsize=8.8, title_fontsize=9.0, frameon=True)
        leg.get_frame().set_edgecolor(_BORDER_SUBTLE)
        fig.tight_layout()
        p_bar = out_dir / "multi_model_condition_auroc.png"
        fig.savefig(p_bar, dpi=180, bbox_inches="tight")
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
    """Render all per-model and cross-model Seaborn EDA plots into ``plots_dir``."""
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
