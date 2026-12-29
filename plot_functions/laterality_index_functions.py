from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.transforms import ScaledTranslation
import nibabel as nib
import numpy as np
import pandas as pd

from my_utils import load_and_align_heatmap
from atlas_visualization.atlas_util_functions import load_atlas_labels


AD_PATIENT_COLOR = "#7b3294"        
HEALTHY_CONTROL_COLOR = "#2ca02c"   
VOLUME_BAR_COLOR = "#111111"       
UNKNOWN_DIAGNOSIS_COLOR = "#7f7f7f" # just a fallback todo magari togliere non succederà mai


def extract_homologous_region_pairs(
    zone_names: Mapping[int, str],
) -> list[dict[str, Any]]:
    """
    Pair homologous Left/Right atlas regions from `zone_names`
    (Left Hippocampus and Right Hippocampus) and skip midline structures (Brain-Stem).
    """
    left_map: dict[str, int] = {}
    right_map: dict[str, int] = {}

    for z_id, raw_name in zone_names.items():
        name = str(raw_name).strip()
        lower = name.lower()
        if lower.startswith("left "):
            base = name[5:].strip()
            left_map[base] = int(z_id)
        elif lower.startswith("right "):
            base = name[6:].strip()
            right_map[base] = int(z_id)

    pairs: list[dict[str, Any]] = []
    for base_name in left_map:
        if base_name in right_map:
            pairs.append({
                "region": base_name,
                "left_id": left_map[base_name],
                "right_id": right_map[base_name],
            })

    if not pairs:
        raise ValueError("No homologous 'Left ...' / 'Right ...' region pairs found in `zone_names`.")

    return pairs


def _resolve_diagnosis_lookup(
    records: Sequence[Mapping[str, Any]] | None,
    checkpoint_dir: str | Path | None,
    n_folds: int,
) -> dict[str, int]:
    """
    Build a mapping from scan stem to ground-truth diagnosis (`y_true`: 0 = CN, 1 = AD)
    using either preloaded prediction `records` or fold `history.json` files.
    """
    source_records: Sequence[Mapping[str, Any]] = []
    if records is not None:
        source_records = records
    elif checkpoint_dir is not None:
        from my_utils import load_oof_prediction_records
        source_records = load_oof_prediction_records(
            checkpoint_root=checkpoint_dir,
            n_folds=n_folds,
        )

    lookup: dict[str, int] = {}
    for rec in source_records:
        fname = str(rec["filename"])
        stem = fname[:-7] if fname.endswith(".nii.gz") else Path(fname).stem
        lookup[stem] = int(rec["y_true"])
    return lookup


def collect_laterality_indices(
    lrp_dir: str | Path = Path("lrp_results"),
    atlas: np.ndarray | None = None,
    zone_names: Mapping[int, str] | None = None,
    records: Sequence[Mapping[str, Any]] | None = None,
    checkpoint_dir: str | Path | None = None,
    n_folds: int = 5,
    filenames: Sequence[str] | None = None,
    positive_only: bool = True,
    eps: float = 1e-12,
    atlas_path: str | Path = "/home/liam/fsl/data/atlases/HarvardOxford/HarvardOxford-sub-maxprob-thr0-2mm.nii.gz",
    xml_path: str | Path = "/home/liam/fsl/data/atlases/HarvardOxford-Subcortical.xml",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute per-scan Laterality Index LI = (S_R - S_L) / (S_R + S_L) and the
    atlas volumetric baseline (V_R - V_L) / (V_R + V_L) for every homologous
    Left/Right region pair, attaching each scan's ground-truth diagnosis (`y_true`).

    Returns:
        li_df: DataFrame with columns ['filename', 'y_true', <region_1>, <region_2>, ...]
        baseline_df: DataFrame with columns ['region', 'left_voxels', 'right_voxels', 'vol_ai']
    """
    lrp_path = Path(lrp_dir)
    if atlas is None:
        atlas = nib.load(atlas_path).get_fdata().astype(np.int32)
    if zone_names is None:
        zone_names = load_atlas_labels(xml_path)

    if filenames is None:
        heatmap_paths = sorted(lrp_path.glob("*_lrp_heatmap.npy"))
        if not heatmap_paths:
            raise FileNotFoundError(f"No '*_lrp_heatmap.npy' files found in {lrp_path}.")
    else:
        heatmap_paths = []
        for fname in filenames:
            stem = fname[:-7] if fname.endswith(".nii.gz") else Path(fname).stem
            h_path = lrp_path / f"{stem}_lrp_heatmap.npy"
            if not h_path.exists():
                raise FileNotFoundError(f"Missing heatmap file: {h_path}")
            heatmap_paths.append(h_path)

    y_true_by_stem = _resolve_diagnosis_lookup(
        records=records,
        checkpoint_dir=checkpoint_dir,
        n_folds=n_folds,
    )

    pairs = extract_homologous_region_pairs(zone_names)
    atlas_int = atlas.astype(np.int32, copy=False)

    left_masks: dict[str, np.ndarray] = {}
    right_masks: dict[str, np.ndarray] = {}
    baseline_rows: list[dict[str, Any]] = []

    for pair in pairs:
        reg = pair["region"]
        l_mask = atlas_int == pair["left_id"]
        r_mask = atlas_int == pair["right_id"]
        v_left = int(np.sum(l_mask))
        v_right = int(np.sum(r_mask))
        if v_left == 0 or v_right == 0:
            raise ValueError(f"Region '{reg}' has zero voxels in the atlas.")

        vol_ai = float((v_right - v_left) / (v_right + v_left))
        left_masks[reg] = l_mask
        right_masks[reg] = r_mask
        baseline_rows.append({
            "region": reg,
            "left_voxels": v_left,
            "right_voxels": v_right,
            "vol_ai": vol_ai,
        })

    baseline_df = pd.DataFrame(baseline_rows)

    rows: list[dict[str, Any]] = []
    for h_path in heatmap_paths:
        hmap = load_and_align_heatmap(h_path, target_shape=atlas_int.shape)

        stem = h_path.name[: -len("_lrp_heatmap.npy")]
        if stem in y_true_by_stem:
            y_true = y_true_by_stem[stem]
        elif records is None and checkpoint_dir is None:
            if stem.endswith("_AD"):
                y_true = 1
            elif stem.endswith("_CN"):
                y_true = 0
            else:
                raise ValueError(
                    f"Cannot infer diagnosis for '{h_path.name}'. Pass `records=...` or "
                    "`checkpoint_dir=...` to `collect_laterality_indices`."
                )
        else:
            raise KeyError(f"Heatmap '{h_path.name}' has no matching diagnosis in `records`.")

        vals = np.maximum(hmap, 0.0) if positive_only else hmap
        row: dict[str, Any] = {
            "filename": f"{stem}.nii",
            "y_true": int(y_true),
        }

        for pair in pairs:
            reg = pair["region"]
            s_left = float(np.sum(vals[left_masks[reg]]))
            s_right = float(np.sum(vals[right_masks[reg]]))
            denom = s_right + s_left
            if abs(denom) <= eps:
                row[reg] = np.nan
            else:
                row[reg] = float((s_right - s_left) / denom)

        rows.append(row)

    li_df = pd.DataFrame(rows)
    return li_df, baseline_df


def plot_laterality_index(
    li_df: pd.DataFrame,
    baseline_df: pd.DataFrame,
    point_alpha: float = 0.60,
    show_zero_line: bool = True,
    healthy_class: int = 0,
    diseased_class: int = 1,
    point_size: float = 36.0,
    jitter: float = 0.16,
    sort_by: str = "asymmetry",
    filename: str | Path | None = None,
    plot: bool = True,
    title: str | None = None,
    seed: int = 42,
) -> plt.Figure:
    """
    Plot per-scan Laterality Index dots across homologous brain regions colored
    by ground-truth diagnosis (purple for AD Patients, green for Healthy Controls).
    Each row displays a solid black vertical bar at the atlas relative volume
    difference (V_R - V_L) / (V_R + V_L).
    """
    if filename is None and not plot:
        raise ValueError("At least one of `filename` or `plot=True` must be specified.")
    if li_df.empty:
        raise ValueError("`li_df` cannot be empty.")
    if "y_true" not in li_df.columns:
        raise KeyError("`li_df` must contain a `'y_true'` column for diagnosis coloring.")
    if not (0.0 < point_alpha <= 1.0):
        raise ValueError("`point_alpha` must be in (0, 1].")

    ordered_df = baseline_df.copy()
    if sort_by == "asymmetry":
        ordered_df["metric"] = [
            float(np.nanmean(np.abs(li_df[r].to_numpy(dtype=np.float64) - vai)))
            for r, vai in zip(ordered_df["region"], ordered_df["vol_ai"])
        ]
        ordered_df = ordered_df.sort_values("metric", ascending=True)
    elif sort_by == "mean":
        ordered_df["metric"] = [
            float(np.nanmean(li_df[r].to_numpy(dtype=np.float64)))
            for r in ordered_df["region"]
        ]
        ordered_df = ordered_df.sort_values("metric", ascending=True)
    elif sort_by == "atlas":
        ordered_df = ordered_df.iloc[::-1]
    else:
        raise ValueError("`sort_by` must be one of 'asymmetry', 'mean', or 'atlas'.")

    regions = ordered_df["region"].tolist()
    vol_ais = ordered_df["vol_ai"].to_numpy(dtype=np.float64)
    n_regions = len(regions)
    n_scans = len(li_df)
    n_ad = int((li_df["y_true"] == diseased_class).sum())
    n_cn = int((li_df["y_true"] == healthy_class).sum())

    fig_height = max(6.4, 0.56 * n_regions + 1.4)
    fig, ax = plt.subplots(figsize=(11.5, fig_height))

    rng = np.random.default_rng(seed)
    positions = np.arange(1, n_regions + 1, dtype=np.float64)
    bar_half_height = 0.28

    if show_zero_line:
        ax.axvline(
            0.0,
            color="#666666",
            linestyle="--",
            linewidth=1.2,
            alpha=0.55,
            zorder=1,
        )

    y_trues_all = li_df["y_true"].to_numpy(dtype=np.int64)

    for y_pos, reg, vol_ai in zip(positions, regions, vol_ais):
        vals = li_df[reg].to_numpy(dtype=np.float64)
        valid_mask = ~np.isnan(vals)
        valid_vals = vals[valid_mask]
        valid_y = y_trues_all[valid_mask]

        if valid_vals.size > 0:
            y_jittered = y_pos + rng.uniform(-jitter, jitter, size=valid_vals.size)
            colors = np.where(
                valid_y == diseased_class,
                AD_PATIENT_COLOR,
                np.where(
                    valid_y == healthy_class,
                    HEALTHY_CONTROL_COLOR,
                    UNKNOWN_DIAGNOSIS_COLOR,
                ),
            )
            ax.scatter(
                valid_vals,
                y_jittered,
                c=colors,
                s=point_size,
                alpha=point_alpha,
                edgecolors="none",
                zorder=3,
            )

        ax.vlines(
            x=vol_ai,
            ymin=y_pos - bar_half_height,
            ymax=y_pos + bar_half_height,
            colors=VOLUME_BAR_COLOR,
            linewidth=2.4,
            zorder=4,
        )

    ax.set_yticks(positions)
    ax.set_yticklabels(regions, fontsize=10.0)
    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(0.35, n_regions + 0.75)
    ax.grid(axis="x", linestyle=":", alpha=0.55)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    resolved_title = title or f"Hemispheric Asymmetry in LRP Attribution Maps, per Subject (N = {n_scans})"
    subtitle = "Sum of Voxel Intensities within each Region"

    ax.set_xlabel("Laterality Index: $(S_R - S_L) / (S_R + S_L)$", fontsize=10.5, labelpad=30)

    ax.text(
        0.5,
        1.075,
        resolved_title,
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=12.5,
        color="#111111",
    )
    ax.text(
        0.5,
        1.022,
        subtitle,
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=10.5,
        color="#444444",
    )

    # Hemisphere orientation cues positioned at a fixed point offset below the x-axis ticks
    ax.annotate(
        "Left hemisphere higher (LI < volume bar)",
        xy=(0.0, 0.0),
        xycoords="axes fraction",
        xytext=(4, -28),
        textcoords="offset points",
        ha="left",
        va="top",
        fontsize=8.8,
        color="#111111",
        fontweight="bold",
    )
    ax.annotate(
        "Right hemisphere higher (LI > volume bar)",
        xy=(1.0, 0.0),
        xycoords="axes fraction",
        xytext=(-4, -28),
        textcoords="offset points",
        ha="right",
        va="top",
        fontsize=8.8,
        color="#111111",
        fontweight="bold",
    )

    legend_handles = [
        Line2D(
            [0], [0],
            marker="o",
            color="w",
            markerfacecolor=AD_PATIENT_COLOR,
            markersize=7.5,
            alpha=min(1.0, point_alpha + 0.15),
            label=f"AD Patients (n = {n_ad})",
        ),
        Line2D(
            [0], [0],
            marker="o",
            color="w",
            markerfacecolor=HEALTHY_CONTROL_COLOR,
            markersize=7.5,
            alpha=min(1.0, point_alpha + 0.15),
            label=f"Healthy Controls (n = {n_cn})",
        ),
        Line2D(
            [0], [0],
            color=VOLUME_BAR_COLOR,
            lw=2.4,
            label="Volume Asymmetry: $(V_R - V_L) / (V_R + V_L)$",
        ),
    ]
    if show_zero_line:
        legend_handles.append(
            Line2D(
                [0], [0],
                color="#666666",
                lw=1.2,
                ls="--",
                alpha=0.75,
                label="Equal total LRP sum (LI = 0)",
            )
        )

    # Anchor legend at a fixed point distance below the x-axis label to prevent overlap
    legend_transform = ax.transAxes + ScaledTranslation(0.0, -72.0 / 72.0, fig.dpi_scale_trans)
    ax.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.0),
        bbox_transform=legend_transform,
        ncol=2,
        frameon=True,
        fontsize=8.8,
    )

    fig.tight_layout()
    fig.subplots_adjust(bottom=0.22)

    if filename is not None:
        out_path = Path(filename)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=300, bbox_inches="tight")

    if plot:
        plt.show()
    else:
        plt.close(fig)

    return fig

