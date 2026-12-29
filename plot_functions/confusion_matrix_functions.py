from __future__ import annotations

from collections.abc import Sequence
import json
from pathlib import Path

from matplotlib.colors import LinearSegmentedColormap
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

from plot_functions.train_plots import FOLD_COLORS


def plot_cv_confusion_matrices(
    checkpoint_dir: str | Path,
    n_folds: int = 5,
    class_names: Sequence[str] = ("CN", "AD"),
    fold_colors: Sequence[str] = FOLD_COLORS,
    oof_cmap: str = "Greys",
    per_fold_filename: str | Path | None = None,
    oof_filename: str | Path | None = None,
    plot: bool = True,
) -> tuple[plt.Figure, plt.Figure]:
    """
    Generate and optionally save:
      1. A 1 x `n_folds` grid of per-fold validation confusion matrices (best checkpoints),
         each colored using the corresponding fold color.
      2. The aggregated out-of-fold validation confusion matrix obtained by summing counts
         across all `n_folds` validation splits.

    Returns
    -------
    tuple[matplotlib.figure.Figure, matplotlib.figure.Figure]
        `(fig_per_fold, fig_oof)`.
    """
    if per_fold_filename is None and oof_filename is None and not plot:
        raise ValueError(
            "At least one of `per_fold_filename`, `oof_filename`, or `plot=True` must be specified."
        )
    if n_folds < 1:
        raise ValueError("`n_folds` must be at least 1.")

    ckpt_root = Path(checkpoint_dir)
    labels = list(range(len(class_names)))
    y_true_oof: list[int] = []
    y_pred_oof: list[int] = []

    # 1. Per-fold confusion matrices
    fig_folds, axes = plt.subplots(1, n_folds, figsize=(3.4 * n_folds, 3.4))
    if n_folds == 1:
        axes = [axes]

    for k in range(n_folds):
        history_path = ckpt_root / f"fold_{k}" / "history.json"
        if not history_path.is_file():
            plt.close(fig_folds)
            raise FileNotFoundError(f"Missing fold history file: {history_path}")

        with open(history_path, "r", encoding="utf-8") as f:
            preds = json.load(f)["best_val_predictions"]

        y_true = preds["y_true"]
        y_pred = preds["y_pred"]

        y_true_oof.extend(y_true)
        y_pred_oof.extend(y_pred)

        fold_color = fold_colors[k % len(fold_colors)]
        fold_cmap = LinearSegmentedColormap.from_list(
            f"fold_{k}_cmap", ["#ffffff", fold_color]
        )

        cm_fold = confusion_matrix(y_true, y_pred, labels=labels)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm_fold, display_labels=class_names)
        disp.plot(ax=axes[k], cmap=fold_cmap, colorbar=False, values_format="d")
        axes[k].set_title(f"Fold {k + 1}", color=fold_color, fontweight="bold")
        if k > 0:
            axes[k].set_ylabel("")

    fig_folds.suptitle("Validation Confusion Matrices for Each Fold (Best Checkpoints)", y=1.02)
    fig_folds.tight_layout()

    if per_fold_filename is not None:
        out_path = Path(per_fold_filename)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig_folds.savefig(out_path, dpi=300, bbox_inches="tight")

    if plot:
        plt.show()
    else:
        plt.close(fig_folds)

    # 2. Aggregated out-of-fold confusion matrix
    cm_oof = confusion_matrix(y_true_oof, y_pred_oof, labels=labels)

    fig_oof, ax_oof = plt.subplots(figsize=(4.8, 4.3))
    disp_oof = ConfusionMatrixDisplay(confusion_matrix=cm_oof, display_labels=class_names)
    disp_oof.plot(ax=ax_oof, cmap=oof_cmap, colorbar=False, values_format="d")

    ax_oof.annotate(
        f"Aggregated Validation Confusion Matrix (N={len(y_true_oof)})",
        xy=(0.5, 1.0),
        xycoords="axes fraction",
        xytext=(0, 22),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=11.5,
        color="#111111",
    )
    ax_oof.annotate(
        f"Sum of counts across {n_folds} validation splits (best ckpt per fold)",
        xy=(0.5, 1.0),
        xycoords="axes fraction",
        xytext=(0, 7),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=8.8,
        color="#555555",
    )

    fig_oof.tight_layout(rect=[0.0, 0.0, 1.0, 0.86])

    if oof_filename is not None:
        out_path = Path(oof_filename)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig_oof.savefig(out_path, dpi=300, bbox_inches="tight")

    if plot:
        plt.show()
    else:
        plt.close(fig_oof)

    return fig_folds, fig_oof

    