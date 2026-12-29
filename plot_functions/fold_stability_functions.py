from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ==============================================================================
# VISUAL STYLE CONFIGURATION
# ==============================================================================
TOP_REGION_COLORS: tuple[str, ...] = (
    "#1f77b4",  # Blue
    "#ff7f0e",  # Orange
    "#d62728",  # Red
    "#17becf",  # Cyan-Teal
    "#9467bd",  # Purple
    "#8c564b",  # Brown
    "#e377c2",  # Pink
    "#bcbd22",  # Olive
)

OTHER_REGION_COLOR: str = "#bdbdbd"


def compute_fold_region_ranks(
    region_means_df: pd.DataFrame,
    records: Sequence[Mapping[str, Any]] | None = None,
    checkpoint_dir: str | Path | None = None,
    n_folds: int = 5,
    region_names: Sequence[str] | None = None,
    y_true_filter: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute per-fold regional rankings (1 = highest mean LRP attribution density)
    from an already computed `region_means_df`, along with the overall aggregated
    ranking matching the violin plot ordering.

    Args:
        region_means_df: DataFrame returned by `collect_inter_patient_region_means`.
        records: Optional list of prediction dicts (e.g. `matched_records`) used to
            map each `filename` to its validation `fold` if `'fold'` is not already
            a column of `region_means_df`.
        checkpoint_dir: Fallback path to `checkpoints_LRP_5fold` if neither
            `region_means_df['fold']` nor `records` is provided.
        n_folds: Number of cross-validation folds (used only with `checkpoint_dir`).
        region_names: Explicit list of atlas region columns to rank. If None, uses
            all columns except metadata (`filename`, `y_true`, `fold`).
        y_true_filter: Optional diagnosis filter (e.g., `1` for AD patients only,
            `0` for Healthy Controls only). Defaults to `None` (all subjects,
            matching the violin plot row order).

    Returns:
        fold_ranks_df: DataFrame indexed by `region` with integer rank columns
            `fold_0`, `fold_1`, ... (`1` = top region in that fold).
        overall_summary_df: DataFrame indexed by `region` (sorted from overall rank
            `1` to `M`) with columns `['overall_rank', 'overall_mean', 'mean_fold_rank', 'rank_std']`.
    """
    if region_means_df.empty:
        raise ValueError("`region_means_df` cannot be empty.")
    if "filename" not in region_means_df.columns:
        raise KeyError("`region_means_df` must contain a `'filename'` column.")

    df = region_means_df.copy()

    # Attach `fold` column if not already present in `region_means_df`
    if "fold" not in df.columns:
        source_records: Sequence[Mapping[str, Any]] = []
        if records is not None:
            source_records = records
        elif checkpoint_dir is not None:
            from plot_functions.violin_plot_functions import load_oof_prediction_records
            source_records = load_oof_prediction_records(
                checkpoint_root=checkpoint_dir,
                n_folds=n_folds,
            )
        else:
            raise ValueError(
                "Provide `records=matched_records` (or `checkpoint_dir=...`) so each scan "
                "can be assigned to its validation fold."
            )

        fold_by_stem: dict[str, int] = {}
        for rec in source_records:
            fname = str(rec["filename"])
            stem = fname[:-7] if fname.endswith(".nii.gz") else Path(fname).stem
            fold_by_stem[stem] = int(rec["fold"])

        stems = df["filename"].astype(str).map(
            lambda f: f[:-7] if f.endswith(".nii.gz") else Path(f).stem
        )
        missing = [s for s in stems if s not in fold_by_stem]
        if missing:
            raise KeyError(f"Scans missing fold assignment in `records`: {missing[:5]}")
        df["fold"] = [fold_by_stem[s] for s in stems]

    if y_true_filter is not None:
        if "y_true" not in df.columns:
            raise KeyError("`region_means_df` must contain `'y_true'` when `y_true_filter` is set.")
        df = df[df["y_true"] == y_true_filter].copy()
        if df.empty:
            raise ValueError(f"No rows left after filtering `y_true == {y_true_filter}`.")

    meta_cols = {"filename", "fold", "y_true", "y_pred", "prob_cn", "prob_ad"}
    if region_names is None:
        regions = [c for c in df.columns if c not in meta_cols]
    else:
        missing_cols = [r for r in region_names if r not in df.columns]
        if missing_cols:
            raise KeyError(f"Regions missing from `region_means_df`: {missing_cols}")
        regions = list(region_names)

    if not regions:
        raise ValueError("No region columns available to rank.")

    # Overall ranking across all pooled subjects (matches violin plot top-to-bottom order)
    overall_means = pd.Series(
        {r: float(df[r].mean()) for r in regions},
        name="overall_mean",
    ).sort_values(ascending=False)

    ordered_regions = overall_means.index.tolist()

    folds = sorted(int(k) for k in df["fold"].unique())
    fold_rank_cols: dict[str, pd.Series] = {}

    for k in folds:
        fold_sub = df[df["fold"] == k]
        fold_means = pd.Series({r: float(fold_sub[r].mean()) for r in ordered_regions})
        # Rank 1 = highest mean LRP attribution density in fold k
        ranks = fold_means.rank(ascending=False, method="min").astype(int)
        fold_rank_cols[f"fold_{k}"] = ranks

    fold_ranks_df = pd.DataFrame(fold_rank_cols, index=ordered_regions)
    fold_ranks_df.index.name = "region"

    overall_summary_df = pd.DataFrame(
        {
            "overall_rank": np.arange(1, len(ordered_regions) + 1, dtype=int),
            "overall_mean": overall_means.values,
            "mean_fold_rank": fold_ranks_df.mean(axis=1).values,
            "rank_std": fold_ranks_df.std(axis=1, ddof=0).values,
        },
        index=ordered_regions,
    )
    overall_summary_df.index.name = "region"

    return fold_ranks_df, overall_summary_df


def plot_fold_rank_bump_chart(
    fold_ranks_df: pd.DataFrame,
    overall_summary_df: pd.DataFrame,
    top_k: int = 4,
    filename: str | Path | None = None,
    plot: bool = True,
    title: str | None = None,
) -> plt.Figure:
    """
    Plot a Bump Chart showing how regional LRP importance rankings change across
    cross-validation folds. The top `top_k` regions from the overall aggregated
    violin plot are highlighted with thicker colored lines and larger circles,
    while remaining regions are drawn in light grey for full context.
    """
    if filename is None and not plot:
        raise ValueError("At least one of `filename` or `plot=True` must be specified.")
    if fold_ranks_df.empty or overall_summary_df.empty:
        raise ValueError("`fold_ranks_df` and `overall_summary_df` cannot be empty.")
    if top_k < 1:
        raise ValueError("`top_k` must be at least 1.")

    fold_cols = list(fold_ranks_df.columns)
    n_folds = len(fold_cols)
    n_regions = len(fold_ranks_df)
    effective_top_k = min(top_k, n_regions)

    # Regions ordered by overall rank (#1 = top of violin plot)
    ordered_by_overall = overall_summary_df.sort_values("overall_rank", ascending=True).index.tolist()
    top_regions = ordered_by_overall[:effective_top_k]
    other_regions = ordered_by_overall[effective_top_k:]

    overall_rank_map = overall_summary_df["overall_rank"].to_dict()

    color_map = {
        reg: TOP_REGION_COLORS[i % len(TOP_REGION_COLORS)]
        for i, reg in enumerate(top_regions)
    }

    fig_height = max(6.4, 0.42 * n_regions + 1.0)
    fig, ax = plt.subplots(figsize=(12.0, fig_height))

    x_positions = np.arange(n_folds, dtype=np.float64)

    # 1. Draw non-highlighted regions in light grey in the background
    for reg in other_regions:
        y_vals = fold_ranks_df.loc[reg, fold_cols].to_numpy(dtype=np.float64)
        ax.plot(
            x_positions,
            y_vals,
            color=OTHER_REGION_COLOR,
            marker="o",
            markersize=4.5,
            linewidth=1.2,
            alpha=0.55,
            zorder=2,
        )

    # 2. Draw the top_k regions with thicker colored lines and larger circles
    for reg in top_regions:
        y_vals = fold_ranks_df.loc[reg, fold_cols].to_numpy(dtype=np.float64)
        ax.plot(
            x_positions,
            y_vals,
            color=color_map[reg],
            marker="o",
            markersize=8.2,
            markeredgecolor="white",
            markeredgewidth=0.9,
            linewidth=2.7,
            alpha=0.95,
            zorder=4,
        )

    # Invert Y-axis so Rank #1 is at the top
    ax.set_ylim(n_regions + 0.6, 0.4)
    ax.set_xlim(-0.25, n_folds - 0.75)

    # X-axis formatting
    fold_labels = [f"Fold {int(col.replace('fold_', '')) + 1}" for col in fold_cols]
    ax.set_xticks(x_positions)
    ax.set_xticklabels(fold_labels, fontsize=10.0, fontweight="bold")
    ax.set_xlabel("Validation Fold", fontsize=10.5, labelpad=12)

    # Left Y-axis: aligned with Fold 0 ranks
    first_col = fold_cols[0]
    left_sorted = fold_ranks_df[first_col].sort_values(ascending=True)
    ax.set_yticks(left_sorted.values)
    ax.set_yticklabels(
        [f"{reg} (#{int(overall_rank_map[reg])})" for reg in left_sorted.index],
        fontsize=9.3,
    )
    for tick_label, reg in zip(ax.get_yticklabels(), left_sorted.index):
        if reg in color_map:
            tick_label.set_color(color_map[reg])
            tick_label.set_fontweight("bold")

    # Right Y-axis: aligned with last Fold ranks
    ax_right = ax.twinx()
    ax_right.set_ylim(ax.get_ylim())
    last_col = fold_cols[-1]
    right_sorted = fold_ranks_df[last_col].sort_values(ascending=True)
    ax_right.set_yticks(right_sorted.values)
    ax_right.set_yticklabels(
        [f"(#{int(overall_rank_map[reg])}) {reg}" for reg in right_sorted.index],
        fontsize=9.3,
    )
    for tick_label, reg in zip(ax_right.get_yticklabels(), right_sorted.index):
        if reg in color_map:
            tick_label.set_color(color_map[reg])
            tick_label.set_fontweight("bold")

    ax.grid(axis="x", linestyle=":", alpha=0.6)
    ax.grid(axis="y", linestyle=":", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax_right.spines["top"].set_visible(False)

    resolved_title = title or f"Regional Importance Rank Across {n_folds} Cross Validation Folds"
    subtitle = (
        f"Regions ranked #1 to #{n_regions} based on highest mean LRP attribution density in each fold"
    )

    ax.annotate(
        resolved_title,
        xy=(0.5, 1.0),
        xycoords="axes fraction",
        xytext=(0, 26),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=12.5,
        color="#111111",
    )
    ax.annotate(
        subtitle,
        xy=(0.5, 1.0),
        xycoords="axes fraction",
        xytext=(0, 8),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=9.4,
        color="#555555",
    )

    fig.tight_layout()

    if filename is not None:
        out_path = Path(filename)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=300, bbox_inches="tight")

    if plot:
        plt.show()
    else:
        plt.close(fig)

    return fig

