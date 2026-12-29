from pathlib import Path
from typing import Any, Sequence
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from matplotlib.colors import to_rgba

from my_utils import load_and_align_heatmap, validate_heatmap


# visualization parameters

GROUP_VIOLIN_STYLES: dict[str, dict[str, Any]] = {
    "diseased": {
        "label": "AD Patients",
        "face_color": "#7b3294",   
        "edge_color": "#5e1f75",
        "line_color": "#6a1b9a",   
        "face_alpha": 0.15,        
        "edge_alpha": 0.90,        
        "edge_width": 1.25,
    },
    "healthy": {
        "label": "Healthy Controls",
        "face_color": "#2ca02c",   
        "edge_color": "#1b781b",
        "line_color": "#1b8a1b",  
        "face_alpha": 0.15,
        "edge_alpha": 0.90,
        "edge_width": 1.25,
    },
}
MEAN_LINE_STYLE: str = "-"
MEAN_LINE_WIDTH: float = 1.9
MEDIAN_LINE_STYLE: str = "--"
MEDIAN_LINE_WIDTH: float = 1.5
TRAJECTORY_STYLES: dict[str, dict[str, str]] = {
    "healthy_correct": {
        "color": "#157a15",  # Deep green
        "marker": "s",       # Square
        "title": "Healthy Control",
    },
    "diseased_correct": {
        "color": "#5e167a",  # Deep purple
        "marker": "^",       # Triangle
        "title": "AD Patient",
    },
    "misclassified": {
        "color": "#d62728",  # Red
        "marker": "X",       # X marker
        "title": "Misclassified",
    },
}
DEFAULT_METHODOLOGY_NOTES: str = (
    "Each subject is evaluated out-of-fold using that fold's best checkpoint.\n"
    "Then, LRP attribution maps are computed on every validation scan.\n"
    "For each scan and atlas region, attributions are averaged per voxel count in each region.\n"
    "Lines trace the most confident prediction in each case (correct CN, correct AD, error)."
)


# ==============================================================================
# PRIVATE VALIDATION & NAMING HELPERS
# ==============================================================================

def _validate_atlas_and_labels(
    atlas: np.ndarray,
    zone_names: dict[int, str],
) -> list[int]:
    """
    Validate the 3D integer atlas and its label dictionary, returning sorted
    foreground region IDs (> 0).

    Designed for: `compute_subject_region_means` and `collect_inter_patient_region_means`.
    """
    if not isinstance(atlas, np.ndarray):
        raise TypeError(f"`atlas` must be a numpy.ndarray, got {type(atlas).__name__}.")
    if atlas.ndim != 3:
        raise ValueError(f"`atlas` must be 3D, got shape {atlas.shape}.")
    if not np.issubdtype(atlas.dtype, np.integer):
        raise TypeError(
            f"`atlas` must have an integer dtype (no silent float casting), got {atlas.dtype}."
        )
    if atlas.size == 0:
        raise ValueError("`atlas` cannot be empty.")
    if int(atlas.min()) < 0:
        raise ValueError(f"`atlas` cannot contain negative labels, found min={atlas.min()}.")

    unique_ids = sorted(int(z) for z in np.unique(atlas) if z != 0)
    if not unique_ids:
        raise ValueError("`atlas` contains no foreground regions (all voxels are 0).")

    if not isinstance(zone_names, dict):
        raise TypeError(f"`zone_names` must be a dict, got {type(zone_names).__name__}.")

    seen_names: set[str] = set()
    for z_id in unique_ids:
        if z_id not in zone_names:
            raise KeyError(
                f"Region ID {z_id} is present in `atlas` but missing from `zone_names`."
            )
        name = zone_names[z_id]
        if not isinstance(name, str) or not name.strip():
            raise ValueError(
                f"Region name for ID {z_id} must be a non-empty string, got {name!r}."
            )
        if name in seen_names:
            raise ValueError(
                f"Duplicate region name {name!r} in `zone_names` would overwrite results."
            )
        seen_names.add(name)

    return unique_ids





def _nifti_to_heatmap_filename(nifti_filename: str) -> str:
    """
    Convert an input NIfTI filename (e.g., `scan.nii` or `scan.nii.gz`) into
    the standardized LRP heatmap filename `<stem>_lrp_heatmap.npy`.

    Designed for: `collect_inter_patient_region_means`.
    """
    name = Path(nifti_filename).name
    if name.endswith(".nii.gz"):
        stem = name[:-7]
    else:
        stem = Path(name).stem
    return f"{stem}_lrp_heatmap.npy"


def _masked_neuron_score(
    probs: Sequence[float],
    ignored_classes: Sequence[int],
) -> float:
    """
    Zero out the post-softmax probabilities corresponding to `ignored_classes`
    and return the maximum probability among the remaining neurons.

    Designed for: `select_representative_patients`.
    """
    prob_arr = np.asarray(probs, dtype=np.float64).copy()
    if prob_arr.ndim != 1 or prob_arr.size < 2:
        raise ValueError(
            f"Expected 1D `y_prob` vector with at least 2 classes, got shape {prob_arr.shape}."
        )
    for cls_idx in ignored_classes:
        if not (0 <= int(cls_idx) < prob_arr.size):
            raise IndexError(
                f"Class index {cls_idx} out of bounds for probability vector of length {prob_arr.size}."
            )
        prob_arr[int(cls_idx)] = 0.0
    return float(np.max(prob_arr))


# ==============================================================================
# PUBLIC DATA LOADING & REGIONAL AGGREGATION FUNCTIONS
# ==============================================================================



def compute_subject_region_means(
    heatmap: np.ndarray,
    atlas: np.ndarray,
    zone_names: dict[int, str],
    positive_only: bool = False,
) -> dict[str, float]:
    """
    Compute the mean LRP relevance density for every anatomical region in `atlas`
    for a single subject: `R_bar_k = (1 / N_k) * sum_{i in k} R_i`.

    Parameters
    ----------
    heatmap : np.ndarray
        3D float array aligned to `atlas`.
    atlas : np.ndarray
        3D integer array of anatomical region IDs (0 = background).
    zone_names : dict[int, str]
        Complete `{region_id: region_name}` mapping for all non-zero labels.
    positive_only : bool, default=False
        If True, clip negative LRP relevance values to 0 before averaging.

    Returns
    -------
    dict[str, float]
        Mapping `{region_name: mean_relevance}`.
    """
    unique_ids = _validate_atlas_and_labels(atlas, zone_names)
    validate_heatmap(heatmap, expected_shape=atlas.shape)

    vol = np.maximum(heatmap, 0.0) if positive_only else heatmap
    return {
        zone_names[z_id]: float(vol[atlas == z_id].mean())
        for z_id in unique_ids
    }


def collect_inter_patient_region_means(
    records: Sequence[dict[str, Any]],
    lrp_dir: str | Path,
    atlas: np.ndarray,
    zone_names: dict[int, str],
    positive_only: bool = False,
) -> pd.DataFrame:
    """
    Load every subject's LRP heatmap from `lrp_dir` (matching `<stem>_lrp_heatmap.npy`),
    align it to `atlas`, and build an inter-patient DataFrame of regional means.

    Parameters
    ----------
    records : Sequence[dict[str, Any]]
        Per-subject prediction records (each with `"filename"`, `"y_true"`,
        `"y_pred"`, `"y_prob"`, and optional `"fold"`).
    lrp_dir : str | Path
        Directory containing `*_lrp_heatmap.npy` files.
    atlas : np.ndarray
        3D integer MNI atlas array.
    zone_names : dict[int, str]
        Complete `{region_id: region_name}` mapping.
    positive_only : bool, default=False
        If True, clip negative LRP values to 0 before computing regional means.

    Returns
    -------
    pd.DataFrame
        One row per subject with metadata columns (`filename`, `fold`, `y_true`,
        `y_pred`, `prob_cn`, `prob_ad`) followed by one column per anatomical region.
    """
    if not records:
        raise ValueError("`records` cannot be empty.")

    lrp_root = Path(lrp_dir)
    if not lrp_root.exists():
        raise FileNotFoundError(f"LRP heatmap directory not found: {lrp_root}")

    unique_ids = _validate_atlas_and_labels(atlas, zone_names)
    ordered_region_names = [zone_names[z_id] for z_id in unique_ids]

    rows: list[dict[str, Any]] = []
    seen_filenames: set[str] = set()

    for rec in records:
        fname = str(rec["filename"])
        if fname in seen_filenames:
            raise ValueError(f"Duplicate subject filename found in records: {fname!r}")
        seen_filenames.add(fname)

        hmap_path = lrp_root / _nifti_to_heatmap_filename(fname)
        aligned_hmap = load_and_align_heatmap(hmap_path, target_shape=atlas.shape)
        region_means = compute_subject_region_means(
            heatmap=aligned_hmap,
            atlas=atlas,
            zone_names=zone_names,
            positive_only=positive_only,
        )

        probs = rec["y_prob"]
        row: dict[str, Any] = {
            "filename": fname,
            "fold": int(rec.get("fold", -1)),
            "y_true": int(rec["y_true"]),
            "y_pred": int(rec["y_pred"]),
            "prob_cn": float(probs[0]),
            "prob_ad": float(probs[1]),
        }
        for r_name in ordered_region_names:
            row[r_name] = region_means[r_name]
        rows.append(row)

    return pd.DataFrame(rows)


# ==============================================================================
# PATIENT TRAJECTORY SELECTION (DECOUPLED FROM PLOTTING)
# ==============================================================================

def select_representative_patients(
    records: Sequence[dict[str, Any]],
    healthy_class: int = 0,
    diseased_class: int = 1,
) -> tuple[list[dict[str, Any]], str]:
    """
    Select 3 representative subjects from model prediction records by masking
    irrelevant post-softmax neurons and maximizing confidence in each category:
      1. Most confident Healthy Control (CN, correctly classified): highest p(CN)
      2. Most confident AD Patient (correctly classified): highest p(AD)
      3. Most confident Misclassified: highest probability assigned to a wrong class
    """
    if not records:
        raise ValueError("`records` cannot be empty.")

    healthy_candidates = [
        r for r in records
        if int(r["y_true"]) == healthy_class and int(r["y_pred"]) == healthy_class
    ]
    diseased_candidates = [
        r for r in records
        if int(r["y_true"]) == diseased_class and int(r["y_pred"]) == diseased_class
    ]
    wrong_candidates = [
        r for r in records
        if int(r["y_true"]) != int(r["y_pred"])
    ]

    if not healthy_candidates:
        raise ValueError("No correctly classified Healthy Control (CN) subjects found in `records`.")
    if not diseased_candidates:
        raise ValueError("No correctly classified AD Patient subjects found in `records`.")
    if not wrong_candidates:
        raise ValueError("No misclassified subjects found in `records`.")

    best_cn = max(
        healthy_candidates,
        key=lambda r: _masked_neuron_score(r["y_prob"], ignored_classes=[diseased_class]),
    )
    cn_score = _masked_neuron_score(best_cn["y_prob"], ignored_classes=[diseased_class])

    best_ad = max(
        diseased_candidates,
        key=lambda r: _masked_neuron_score(r["y_prob"], ignored_classes=[healthy_class]),
    )
    ad_score = _masked_neuron_score(best_ad["y_prob"], ignored_classes=[healthy_class])

    best_wrong = max(
        wrong_candidates,
        key=lambda r: _masked_neuron_score(r["y_prob"], ignored_classes=[int(r["y_true"])]),
    )
    wrong_score = _masked_neuron_score(
        best_wrong["y_prob"], ignored_classes=[int(best_wrong["y_true"])]
    )
    wrong_true_str = "AD" if int(best_wrong["y_true"]) == diseased_class else "CN"
    wrong_pred_str = "AD" if int(best_wrong["y_pred"]) == diseased_class else "CN"

    cn_style = TRAJECTORY_STYLES["healthy_correct"]
    ad_style = TRAJECTORY_STYLES["diseased_correct"]
    wrong_style = TRAJECTORY_STYLES["misclassified"]

    trajectories: list[dict[str, Any]] = [
        {
            "filename": str(best_cn["filename"]),
            "role": "healthy_correct",
            "label": f"{cn_style['title']} (p = {cn_score:.2f})",
            "color": cn_style["color"],
            "marker": cn_style["marker"],
            "y_true": int(best_cn["y_true"]),
            "y_pred": int(best_cn["y_pred"]),
            "y_prob": list(best_cn["y_prob"]),
        },
        {
            "filename": str(best_ad["filename"]),
            "role": "diseased_correct",
            "label": f"{ad_style['title']} (p = {ad_score:.2f})",
            "color": ad_style["color"],
            "marker": ad_style["marker"],
            "y_true": int(best_ad["y_true"]),
            "y_pred": int(best_ad["y_pred"]),
            "y_prob": list(best_ad["y_prob"]),
        },
        {
            "filename": str(best_wrong["filename"]),
            "role": "misclassified",
            "label": (
                f"{wrong_style['title']}: True {wrong_true_str}, "
                f"Pred {wrong_pred_str} (p = {wrong_score:.2f})"
            ),
            "color": wrong_style["color"],
            "marker": wrong_style["marker"],
            "y_true": int(best_wrong["y_true"]),
            "y_pred": int(best_wrong["y_pred"]),
            "y_prob": list(best_wrong["y_prob"]),
        },
    ]

    cn_probs = [round(float(x), 3) for x in best_cn["y_prob"]]
    ad_probs = [round(float(x), 3) for x in best_ad["y_prob"]]
    wrong_probs = [round(float(x), 3) for x in best_wrong["y_prob"]]

    caption = (
        f"Selected scans: Healthy Control: {Path(best_cn['filename']).stem} (softmax: {cn_probs}) | "
        f"AD Patient: {Path(best_ad['filename']).stem} (softmax: {ad_probs})\n"
        f"Misclassified (true {wrong_true_str}, predicted {wrong_pred_str}): "
        f"{Path(best_wrong['filename']).stem} (softmax: {wrong_probs})"
    )

    return trajectories, caption


# ==============================================================================
# PUBLIC INTER-PATIENT VIOLIN PLOTTING FUNCTION
# ==============================================================================

def _handle_figure_output(
    fig: plt.Figure,
    filename: str | Path | None,
    plot: bool,
) -> None:
    """Save figure to disk and/or display it interactively."""
    if filename is None and not plot:
        plt.close(fig)
        raise ValueError("At least one of `filename` or `plot=True` must be specified.")

    if filename is not None:
        out_path = Path(filename)
        if not out_path.parent.exists():
            plt.close(fig)
            raise FileNotFoundError(
                f"Target directory does not exist: {out_path.parent}"
            )
        fig.savefig(out_path, dpi=300, bbox_inches="tight")

    if plot:
        plt.show()
    else:
        plt.close(fig)


def _plot_group_violins(
    ax: plt.Axes,
    distributions: list[np.ndarray],
    positions: np.ndarray,
    style: dict[str, Any],
    zorder: int = 2,
) -> None:
    """
    Render semi-transparent horizontal violins for a single diagnostic group
    with group-colored solid mean and dashed median lines.
    """
    parts = ax.violinplot(
        distributions,
        positions=positions,
        vert=False,
        widths=0.76,
        showmeans=True,
        showmedians=True,
        showextrema=True,
    )

    for body in parts["bodies"]:
        body.set_alpha(None)  # disattiva l'alpha=0.3 di default di violinplot
        body.set_facecolor(to_rgba(style["face_color"], style["face_alpha"]))
        body.set_edgecolor(to_rgba(style["edge_color"], style["edge_alpha"]))
        body.set_linewidth(style["edge_width"])
        body.set_zorder(zorder)

    parts["cmeans"].set_color(style["line_color"])
    parts["cmeans"].set_linestyle(MEAN_LINE_STYLE)
    parts["cmeans"].set_linewidth(MEAN_LINE_WIDTH)
    parts["cmeans"].set_zorder(4)

    parts["cmedians"].set_color(style["line_color"])
    parts["cmedians"].set_linestyle(MEDIAN_LINE_STYLE)
    parts["cmedians"].set_linewidth(MEDIAN_LINE_WIDTH)
    parts["cmedians"].set_zorder(4)

    for key in ("cbars", "cmins", "cmaxes"):
        parts[key].set_color(style["edge_color"])
        parts[key].set_linewidth(0.85)
        parts[key].set_alpha(0.75)
        parts[key].set_zorder(zorder)


def plot_inter_patient_violin(
    region_means_df: pd.DataFrame,
    region_names: Sequence[str],
    trajectories: Sequence[dict[str, Any]] | None = None,
    caption: str | None = None,
    info_text: str | None = DEFAULT_METHODOLOGY_NOTES,
    healthy_class: int = 0,
    diseased_class: int = 1,
    sort_by_mean: bool = True,
    row_height: float = 0.65,
    filename: str | Path | None = None,
    plot: bool = True,
    title: str | None = None,
) -> plt.Figure:
    """
    Plot overlapping horizontal violin distributions of regional LRP attribution
    density split by ground-truth diagnosis (AD Patients vs. Healthy Controls),
    with group-colored solid mean / dashed median lines, optional overlaid
    patient trajectories, and a step-by-step methodological note in the bottom right.
    """
    if filename is None and not plot:
        raise ValueError("At least one of `filename` or `plot=True` must be specified.")
    if region_means_df.empty:
        raise ValueError("`region_means_df` cannot be empty.")
    if row_height <= 0:
        raise ValueError("`row_height` must be positive.")

    required_cols = {"filename", "y_true"}
    missing_meta = required_cols - set(region_means_df.columns)
    if missing_meta:
        raise KeyError(f"`region_means_df` is missing required columns: {sorted(missing_meta)}")

    if not region_names:
        raise ValueError("`region_names` cannot be empty.")

    missing_cols = [r for r in region_names if r not in region_means_df.columns]
    if missing_cols:
        raise KeyError(f"Regions missing from `region_means_df`: {missing_cols}")

    cn_df = region_means_df[region_means_df["y_true"] == healthy_class]
    ad_df = region_means_df[region_means_df["y_true"] == diseased_class]
    if cn_df.empty:
        raise ValueError(f"No Healthy Control rows (`y_true == {healthy_class}`) found.")
    if ad_df.empty:
        raise ValueError(f"No AD Patient rows (`y_true == {diseased_class}`) found.")

    ordered_regions = list(region_names)
    if sort_by_mean:
        # Ascending sort so highest overall mean sits at the top of the horizontal y-axis
        ordered_regions.sort(key=lambda r: float(region_means_df[r].mean()))
    else:
        ordered_regions.reverse()

    cn_distributions = [cn_df[r].to_numpy(dtype=np.float64) for r in ordered_regions]
    ad_distributions = [ad_df[r].to_numpy(dtype=np.float64) for r in ordered_regions]

    n_total = len(region_means_df)
    resolved_title = title or f"Distribution of Regional LRP Attribution Across Patients (N = {n_total})"

    n_regions = len(ordered_regions)
    extra_bottom = 1.65 if (trajectories or caption) else 0.9
    fig_height = max(7.2, row_height * n_regions + extra_bottom)
    fig, ax = plt.subplots(figsize=(12.0, fig_height))

    positions = np.arange(1, n_regions + 1)
    ad_style = GROUP_VIOLIN_STYLES["diseased"]
    cn_style = GROUP_VIOLIN_STYLES["healthy"]

    # Draw semi-transparent overlapping violins for AD Patients (purple) and Healthy Controls (green)
    _plot_group_violins(ax, ad_distributions, positions, style=ad_style, zorder=2)
    _plot_group_violins(ax, cn_distributions, positions, style=cn_style, zorder=3)

    legend_handles = [
        Patch(
            facecolor=to_rgba(ad_style["face_color"], ad_style["face_alpha"]),
            edgecolor=to_rgba(ad_style["edge_color"], ad_style["edge_alpha"]),
            linewidth=ad_style["edge_width"],
            label=f"{ad_style['label']} (n = {len(ad_df)})",
        ),
        Patch(
            facecolor=to_rgba(cn_style["face_color"], cn_style["face_alpha"]),
            edgecolor=to_rgba(cn_style["edge_color"], cn_style["edge_alpha"]),
            linewidth=cn_style["edge_width"],
            label=f"{cn_style['label']} (n = {len(cn_df)})",
        ),
        plt.Line2D(
            [0], [0],
            color="#333333",
            lw=MEAN_LINE_WIDTH,
            ls=MEAN_LINE_STYLE,
            label="Group Mean",
        ),
        plt.Line2D(
            [0], [0],
            color="#333333",
            lw=MEDIAN_LINE_WIDTH,
            ls=MEDIAN_LINE_STYLE,
            label="Group Median",
        ),
    ]

    if trajectories:
        indexed_df = region_means_df.set_index("filename")
        for traj in trajectories:
            subj_file = str(traj["filename"])
            if subj_file not in indexed_df.index:
                raise KeyError(
                    f"Trajectory subject {subj_file!r} not found in `region_means_df['filename']`."
                )

            subj_row = indexed_df.loc[subj_file]
            if isinstance(subj_row, pd.DataFrame):
                raise ValueError(f"Duplicate rows found for subject {subj_file!r}.")

            x_vals = np.array([float(subj_row[r]) for r in ordered_regions], dtype=np.float64)
            color = str(traj.get("color", "#222222"))
            marker = str(traj.get("marker", "o"))
            label = str(traj.get("label", subj_file))

            (line_handle,) = ax.plot(
                x_vals,
                positions,
                color=color,
                marker=marker,
                linestyle="-",
                linewidth=1.5,
                markersize=7.2,
                markeredgecolor="white",
                markeredgewidth=0.8,
                alpha=0.95,
                zorder=5,
                label=label,
            )
            legend_handles.append(line_handle)

    ax.set_yticks(positions)
    ax.set_yticklabels(ordered_regions, fontsize=9.5)
    ax.set_xlabel("LRP Attribution Density", fontsize=10.5)
    ax.set_title(resolved_title, fontsize=12.5, pad=12)
    ax.grid(axis="x", linestyle=":", alpha=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Step-by-step explanation box in the bottom-right corner of the plot
    if info_text:
        ax.text(
            0.985,
            0.02,
            info_text,
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=8.2,
            color="#555555",
            linespacing=1.35,
            bbox=dict(
                boxstyle="round,pad=0.55",
                facecolor="#f8f9fa",
                edgecolor="#dcdcdc",
                alpha=0.92,
            ),
            zorder=6,
        )

    ncol = 2 if len(legend_handles) <= 4 else 3
    ax.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.085),
        ncol=ncol,
        frameon=True,
        fontsize=8.8,
    )

    bottom_margin = min(0.21, 2.3 / fig_height) if caption else min(0.15, 1.5 / fig_height)
    fig.tight_layout(rect=[0.0, bottom_margin, 1.0, 0.98])

    if caption:
        fig.text(
            0.5,
            0.015,
            caption,
            ha="center",
            va="bottom",
            fontsize=8.3,
            color="#555555",
        )

    _handle_figure_output(fig=fig, filename=filename, plot=plot)
    return fig


