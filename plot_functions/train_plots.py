from dataclasses import asdict, is_dataclass
import json
from pathlib import Path
from typing import Any, Sequence
from sklearn.metrics import auc, roc_curve

import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np


# style constants
FOLD_COLORS: tuple[str, ...] = (
    "#1f77b4",  # Fold 0 - Blue
    "#ff7f0e",  # Fold 1 - Orange
    "#2ca02c",  # Fold 2 - Green
    "#d62728",  # Fold 3 - Red
    "#9467bd",  # Fold 4 - Purple
    "#8c564b",  # Fold 5 - Brown
    "#e377c2",  # Fold 6 - Pink
    "#17becf",  # Fold 7 - Cyan
)

FOLD_LINE_STYLE: str = "--"
FOLD_LINE_WIDTH: float = 1.3
FOLD_LINE_ALPHA: float = 0.45

MEAN_LINE_COLOR: str = "#000000"
MEAN_LINE_STYLE: str = "-"
MEAN_LINE_WIDTH: float = 2.2
MEAN_LINE_ALPHA: float = 1.0

STD_BAND_COLOR: str = "#808080"
STD_BAND_ALPHA: float = 0.22

BEST_MARKER_STYLE: str = "*"      # "*" for star, "X" for filled cross, "P" for plus
BEST_MARKER_SIZE: float = 95.0    # Marker area in points^2
BEST_MARKER_ALPHA: float = 0.95
BEST_MARKER_EDGE_COLOR: str = "#111111"
BEST_MARKER_EDGE_WIDTH: float = 0.6

GRID_ALPHA: float = 0.30
SUBPLOT_WIDTH: float = 4.6
SUBPLOT_HEIGHT: float = 3.8
SAVE_DPI: int = 300

LOSS_YLIM_PAD_RATIO: float = 0.05


def load_fold_histories(
    history_sources: Sequence[str | Path | dict[str, Any]],
    best_epochs: Sequence[int] | None = None,
) -> list[dict[str, Any]]:
    """
    Load and validate per-fold training histories from `history.json` file paths,
    fold checkpoint directories, or already-loaded history dictionaries.

    Parameters
    ----------
    history_sources : Sequence[str | Path | dict[str, Any]]
        Sequence of K items (one per fold). Each item can be:
        - Path to a `history.json` file,
        - Path to a fold directory containing `history.json`,
        - An in-memory dictionary with keys `"train"`, `"val"`, and `"best_epoch"`.
    best_epochs : Sequence[int] | None, default=None
        Optional sequence of 1-based best epoch numbers (length K). Required if
        in-memory history dictionaries do not already contain `"best_epoch"`.

    Returns
    -------
    list[dict[str, Any]]
        Validated list of K normalized history dictionaries, each guaranteed to
        have `"train"` (list[dict]), `"val"` (list[dict]), and `"best_epoch"` (int).

    Data Transformation
    -------------------
    Sequence[Path | dict] -> validated list[dict] of length K with uniform
    epoch count and 1-based `best_epoch` integers.
    """
    if not isinstance(history_sources, Sequence) or isinstance(history_sources, (str, bytes)):
        raise TypeError("`history_sources` must be a sequence of file paths or dicts.")
    if len(history_sources) == 0:
        raise ValueError("`history_sources` cannot be empty.")

    if best_epochs is not None and len(best_epochs) != len(history_sources):
        raise ValueError(
            f"`best_epochs` length ({len(best_epochs)}) must match "
            f"`history_sources` length ({len(history_sources)})."
        )

    loaded: list[dict[str, Any]] = []
    expected_epochs: int | None = None

    for fold_idx, source in enumerate(history_sources):
        raw_hist = _read_single_history_source(source, fold_idx)
        override_best = int(best_epochs[fold_idx]) if best_epochs is not None else None
        normalized = _validate_and_normalize_history(
            raw_hist=raw_hist,
            fold_idx=fold_idx,
            override_best_epoch=override_best,
        )

        n_epochs = len(normalized["train"])
        if expected_epochs is None:
            expected_epochs = n_epochs
        elif n_epochs != expected_epochs:
            raise ValueError(
                f"All folds must have the same number of epochs for epoch-wise aggregation: "
                f"fold 0 has {expected_epochs} epochs, but fold {fold_idx} has {n_epochs}."
            )

        loaded.append(normalized)

    return loaded


# functions to read and load files

def _read_single_history_source(
    source: str | Path | dict[str, Any],
    fold_idx: int,
) -> dict[str, Any]:
    """
    Resolve one history source (JSON path, directory path, or dict) into a raw dict.

    Designed for: `load_fold_histories`.

    Data Transformation
    -------------------
    (str | Path | dict) -> dict[str, Any].
    """
    if isinstance(source, dict):
        return source

    if isinstance(source, (str, Path)):
        path = Path(source)
        if path.is_dir():
            path = path / "history.json"
        if not path.exists():
            raise FileNotFoundError(
                f"History file not found for fold {fold_idx}: {path}"
            )
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise TypeError(
                f"Expected JSON object in {path} for fold {fold_idx}, got {type(data).__name__}."
            )
        return data

    raise TypeError(
        f"Unsupported history source type at fold {fold_idx}: {type(source).__name__}."
    )


def _validate_and_normalize_history(
    raw_hist: dict[str, Any],
    fold_idx: int,
    override_best_epoch: int | None,
) -> dict[str, Any]:
    """
    Validate `"train"`, `"val"`, and `"best_epoch"` fields for a single fold and
    convert dataclass entries (`EpochMetrics`) into plain dicts if needed.

    Designed for: `load_fold_histories`.

    Data Transformation
    -------------------
    dict[str, Any] -> normalized dict with keys `"train"`, `"val"`, `"best_epoch"`.
    """
    for split in ("train", "val"):
        if split not in raw_hist:
            raise KeyError(f"Missing required key {split!r} in history for fold {fold_idx}.")
        if not isinstance(raw_hist[split], list) or len(raw_hist[split]) == 0:
            raise ValueError(
                f"`history[{split!r}]` for fold {fold_idx} must be a non-empty list."
            )

    if len(raw_hist["train"]) != len(raw_hist["val"]):
        raise ValueError(
            f"Epoch count mismatch in fold {fold_idx}: train has {len(raw_hist['train'])}, "
            f"val has {len(raw_hist['val'])}."
        )

    best_epoch = (
        override_best_epoch
        if override_best_epoch is not None
        else raw_hist.get("best_epoch")
    )
    if best_epoch is None:
        raise KeyError(
            f"Missing `'best_epoch'` in history for fold {fold_idx}. "
            f"Save `best_epoch` in `history.json` or pass `best_epochs=[...]` explicitly."
        )
    if isinstance(best_epoch, bool) or not isinstance(best_epoch, (int, np.integer)):
        raise TypeError(
            f"`best_epoch` for fold {fold_idx} must be an integer, got {type(best_epoch).__name__}."
        )

    best_epoch_int = int(best_epoch)
    n_epochs = len(raw_hist["train"])
    if not (1 <= best_epoch_int <= n_epochs):
        raise ValueError(
            f"`best_epoch` ({best_epoch_int}) out of valid 1-based range [1, {n_epochs}] "
            f"for fold {fold_idx}."
        )

    normalized_splits: dict[str, list[dict[str, float]]] = {}
    for split in ("train", "val"):
        records: list[dict[str, float]] = []
        for ep_idx, entry in enumerate(raw_hist[split]):
            if is_dataclass(entry):
                records.append(asdict(entry))
            elif isinstance(entry, dict):
                records.append(entry)
            else:
                raise TypeError(
                    f"Invalid epoch entry at fold {fold_idx}, split {split!r}, "
                    f"index {ep_idx}: expected dict or dataclass, got {type(entry).__name__}."
                )
        normalized_splits[split] = records

    return {
        "train": normalized_splits["train"],
        "val": normalized_splits["val"],
        "best_epoch": best_epoch_int,
    }


def _extract_metric_matrix(
    histories: list[dict[str, Any]],
    split: str,
    metric: str,
) -> np.ndarray:
    """
    Extract a 2D float array of shape (n_folds, n_epochs) for one split and one metric.

    Designed for: `plot_cv_histories`.

    Data Transformation
    -------------------
    list[dict] (length K) -> np.ndarray of shape (K, E) [float64].
    """
    n_folds = len(histories)
    n_epochs = len(histories[0][split])
    matrix = np.empty((n_folds, n_epochs), dtype=np.float64)

    for fold_idx, hist in enumerate(histories):
        for ep_idx, ep_record in enumerate(hist[split]):
            if metric not in ep_record:
                available = sorted(ep_record.keys())
                raise KeyError(
                    f"Metric {metric!r} not found in fold {fold_idx}, split {split!r}, "
                    f"epoch {ep_idx + 1}. Available keys: {available}."
                )
            val = float(ep_record[metric])
            if not np.isfinite(val):
                raise ValueError(
                    f"Non-finite value ({val}) for metric {metric!r} in fold {fold_idx}, "
                    f"split {split!r}, epoch {ep_idx + 1}."
                )
            matrix[fold_idx, ep_idx] = val

    return matrix


def _get_fold_color(fold_idx: int) -> str:
    """
    Return a deterministic color hex string for `fold_idx` across all subplots.

    Designed for: `_plot_metric_panel` and `_build_shared_legend`.

    Data Transformation
    -------------------
    int -> str (hex color code).
    """
    return FOLD_COLORS[fold_idx % len(FOLD_COLORS)]


def _compute_shared_loss_ylim(
    train_matrix: np.ndarray,
    val_matrix: np.ndarray,
) -> tuple[float, float]:
    """
    Compute shared (ymin, ymax) bounds across both train and validation loss
    matrices (including individual fold curves and ±1 std shaded bands).

    Designed for: `plot_cv_histories`.

    Data Transformation
    -------------------
    (train_matrix (K, E), val_matrix (K, E)) -> tuple[float, float] (ymin, ymax).
    """
    train_mean = train_matrix.mean(axis=0)
    train_std = train_matrix.std(axis=0)
    val_mean = val_matrix.mean(axis=0)
    val_std = val_matrix.std(axis=0)

    raw_min = min(
        float(train_matrix.min()),
        float(val_matrix.min()),
        float((train_mean - train_std).min()),
        float((val_mean - val_std).min()),
    )
    raw_max = max(
        float(train_matrix.max()),
        float(val_matrix.max()),
        float((train_mean + train_std).max()),
        float((val_mean + val_std).max()),
    )

    span = raw_max - raw_min
    if span == 0.0:
        margin = 0.05
        ymin = max(0.0, raw_min - margin) if raw_min >= 0.0 else raw_min - margin
        return ymin, raw_max + margin

    pad = LOSS_YLIM_PAD_RATIO * span
    ymin = max(0.0, raw_min - pad) if raw_min >= 0.0 else raw_min - pad
    ymax = raw_max + pad
    return ymin, ymax





# some helpers for the visualization

def _plot_metric_panel(
    ax: plt.Axes,
    epochs: np.ndarray,
    metric_matrix: np.ndarray,
    best_epochs: list[int],
    panel_title: str,
    ylabel: str,
    ylim: tuple[float, float],
    show_xlabel: bool,
) -> None:
    """
    Render one subplot showing all K dashed fold curves, best-epoch star markers,
    mean solid black curve, ±1 std shaded band, and explicit y-axis limits.

    Designed for: `plot_cv_histories`.

    Data Transformation
    -------------------
    metric_matrix (K, E) + best_epochs (list[int] of length K) + ylim (ymin, ymax)
        -> populates Matplotlib `Axes` in place.
    """
    n_folds = metric_matrix.shape[0]
    mean_curve = metric_matrix.mean(axis=0)
    std_curve = metric_matrix.std(axis=0)

    # 1. Shaded ±1 standard deviation band behind curves
    ax.fill_between(
        epochs,
        mean_curve - std_curve,
        mean_curve + std_curve,
        color=STD_BAND_COLOR,
        alpha=STD_BAND_ALPHA,
        zorder=1,
    )

    # 2. Individual fold dashed curves + best-epoch markers
    for fold_idx in range(n_folds):
        color = _get_fold_color(fold_idx)
        fold_curve = metric_matrix[fold_idx]

        ax.plot(
            epochs,
            fold_curve,
            color=color,
            linestyle=FOLD_LINE_STYLE,
            linewidth=FOLD_LINE_WIDTH,
            alpha=FOLD_LINE_ALPHA,
            zorder=2,
        )

        best_ep = best_epochs[fold_idx]
        best_val = fold_curve[best_ep - 1]
        ax.scatter(
            [best_ep],
            [best_val],
            color=color,
            marker=BEST_MARKER_STYLE,
            s=BEST_MARKER_SIZE,
            alpha=BEST_MARKER_ALPHA,
            edgecolors=BEST_MARKER_EDGE_COLOR,
            linewidths=BEST_MARKER_EDGE_WIDTH,
            clip_on=False,
            zorder=4,
        )

    # 3. Bold mean curve across folds
    ax.plot(
        epochs,
        mean_curve,
        color=MEAN_LINE_COLOR,
        linestyle=MEAN_LINE_STYLE,
        linewidth=MEAN_LINE_WIDTH,
        alpha=MEAN_LINE_ALPHA,
        zorder=3,
    )

    ax.set_title(panel_title, fontsize=11, pad=8)
    ax.set_ylabel(ylabel, fontsize=10)
    if show_xlabel:
        ax.set_xlabel("Epoch", fontsize=10)

    ax.set_xlim(int(epochs[0]), int(epochs[-1]))
    ax.set_ylim(ylim[0], ylim[1])
    ax.grid(True, linestyle=":", alpha=GRID_ALPHA)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _build_shared_legend(fig: plt.Figure, n_folds: int) -> None:
    """
    Attach a single figure-level legend explaining fold colors, best-epoch markers,
    the mean curve, and the ±1 std shaded region.

    Designed for: `plot_cv_histories`.

    Data Transformation
    -------------------
    (matplotlib.figure.Figure, int) -> attaches shared legend to `fig`.
    """
    handles: list[Any] = []

    for fold_idx in range(n_folds):
        color = _get_fold_color(fold_idx)
        handles.append(
            mlines.Line2D(
                [],
                [],
                color=color,
                linestyle=FOLD_LINE_STYLE,
                linewidth=FOLD_LINE_WIDTH,
                alpha=FOLD_LINE_ALPHA,
                marker=BEST_MARKER_STYLE,
                markersize=8,
                markerfacecolor=color,
                markeredgecolor=BEST_MARKER_EDGE_COLOR,
                markeredgewidth=BEST_MARKER_EDGE_WIDTH,
                label=f"Fold {fold_idx + 1}",
            )
        )

    handles.append(
        mlines.Line2D(
            [],
            [],
            color=MEAN_LINE_COLOR,
            linestyle=MEAN_LINE_STYLE,
            linewidth=MEAN_LINE_WIDTH,
            alpha=MEAN_LINE_ALPHA,
            label="Mean",
        )
    )
    handles.append(
        mpatches.Patch(
            facecolor=STD_BAND_COLOR,
            alpha=STD_BAND_ALPHA,
            edgecolor="none",
            label="±1 Std",
        )
    )
    handles.append(
        mlines.Line2D(
            [],
            [],
            color="none",
            marker=BEST_MARKER_STYLE,
            markersize=9,
            markerfacecolor="#777777",
            markeredgecolor=BEST_MARKER_EDGE_COLOR,
            markeredgewidth=BEST_MARKER_EDGE_WIDTH,
            label="Best checkpoint epoch",
        )
    )

    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.96),
        ncol=min(len(handles), 5),
        frameon=True,
        fontsize=9,
    )


def _handle_figure_output(
    fig: plt.Figure,
    filename: str | Path | None,
    plot: bool,
) -> None:
    """
    Save the figure to disk and/or display it interactively, closing the figure
    when not displayed to prevent memory leaks.

    Designed for: `plot_cv_histories`.

    Data Transformation
    -------------------
    matplotlib.figure.Figure -> optional image file on disk and/or GUI window.
    """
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
        fig.savefig(out_path, dpi=SAVE_DPI, bbox_inches="tight")

    if plot:
        plt.show()
    else:
        plt.close(fig)



# main exportable function for the plot

def plot_cv_histories(
    history_sources: Sequence[str | Path | dict[str, Any]],
    metrics_to_plot: Sequence[str] = (
        "loss",
        "accuracy",
        "auc",
        "f1",
        "sensitivity",
        "specificity",
    ),
    best_epochs: Sequence[int] | None = None,
    metric_ylim_min: float = 0.0,
    filename: str | Path | None = None,
    plot: bool = True,
    suptitle: str = "Stratified K-Fold Cross-Validation Training Curves",
) -> plt.Figure:
    """
    Plot a 2-row grid (Row 1: Train, Row 2: Validation) across all requested metrics,
    displaying individual dashed fold trajectories, best-epoch star markers, the
    epoch-wise mean curve, and the ±1 standard deviation band.

    All bounded metrics (everything except `"loss"`) share the y-axis range
    `[metric_ylim_min, 1.0]`, whereas `"loss"` uses dynamically computed shared
    `(ymin, ymax)` limits across both Train and Validation panels.

    Parameters
    ----------
    history_sources : Sequence[str | Path | dict[str, Any]]
        Sequence of K fold history sources (`history.json` paths, fold directories,
        or already-loaded history dicts).
    metrics_to_plot : Sequence[str], default=("loss", "accuracy", "auc", "f1", "sensitivity", "specificity")
        Metric keys to plot as columns across the 2 rows.
    best_epochs : Sequence[int] | None, default=None
        Optional explicit 1-based best epoch per fold. If None, read from each
        history's `"best_epoch"` field.
    metric_ylim_min : float, default=0.4
        Lower y-axis bound applied to all bounded metrics (all metrics except
        `"loss"`), which are plotted in `[metric_ylim_min, 1.0]`. Must satisfy
        `0.0 <= metric_ylim_min < 1.0`.
    filename : str | Path | None, default=None
        Optional output path to save the figure (e.g., `"results/cv_curves.png"`).
    plot : bool, default=True
        If True, display the figure interactively via `plt.show()`.
    suptitle : str, default="Stratified K-Fold Cross-Validation Training Curves"
        Overall figure title.

    Returns
    -------
    matplotlib.figure.Figure
        The generated 2 x M Matplotlib Figure.

    Data Transformation
    -------------------
    history_sources (K items)
        -> validated list[dict] via `load_fold_histories`
        -> per-(split, metric) matrices of shape (K, E) via `_extract_metric_matrix`
        -> shared y-axis bounds per metric column (`[metric_ylim_min, 1.0]` or
           shared loss bounds via `_compute_shared_loss_ylim`)
        -> 2 x M Matplotlib grid rendered via `_plot_metric_panel`
        -> saved and/or shown via `_handle_figure_output`.
    """
    if filename is None and not plot:
        raise ValueError("At least one of `filename` or `plot=True` must be specified.")
    if not metrics_to_plot:
        raise ValueError("`metrics_to_plot` cannot be empty.")
    if isinstance(metric_ylim_min, bool) or not isinstance(metric_ylim_min, (int, float)):
        raise TypeError(
            f"`metric_ylim_min` must be a float in [0.0, 1.0), got {type(metric_ylim_min).__name__}."
        )
    if not np.isfinite(metric_ylim_min) or not (0.0 <= float(metric_ylim_min) < 1.0):
        raise ValueError(
            f"`metric_ylim_min` must be finite and satisfy 0.0 <= metric_ylim_min < 1.0, "
            f"got {metric_ylim_min!r}."
        )

    histories = load_fold_histories(history_sources, best_epochs=best_epochs)
    n_folds = len(histories)
    n_epochs = len(histories[0]["train"])
    epochs = np.arange(1, n_epochs + 1)
    resolved_best_epochs = [int(h["best_epoch"]) for h in histories]

    n_metrics = len(metrics_to_plot)
    fig, axes = plt.subplots(
        nrows=2,
        ncols=n_metrics,
        figsize=(SUBPLOT_WIDTH * n_metrics, SUBPLOT_HEIGHT * 2 + 0.8),
        squeeze=False,
    )

    for col_idx, metric in enumerate(metrics_to_plot):
        train_matrix = _extract_metric_matrix(
            histories=histories,
            split="train",
            metric=metric,
        )
        val_matrix = _extract_metric_matrix(
            histories=histories,
            split="val",
            metric=metric,
        )

        if metric == "loss":
            shared_ylim = _compute_shared_loss_ylim(train_matrix, val_matrix)
        else:
            shared_ylim = (float(metric_ylim_min), 1.0)

        split_panels = (
            (0, "Train", train_matrix),
            (1, "Validation", val_matrix),
        )
        for row_idx, split_label, metric_matrix in split_panels:
            _plot_metric_panel(
                ax=axes[row_idx, col_idx],
                epochs=epochs,
                metric_matrix=metric_matrix,
                best_epochs=resolved_best_epochs,
                panel_title=f"{split_label} — {metric.capitalize()}",
                ylabel=metric.capitalize() if col_idx == 0 else "",
                ylim=shared_ylim,
                show_xlabel=(row_idx == 1),
            )

    fig.suptitle(suptitle, fontsize=14, y=0.995)
    _build_shared_legend(fig, n_folds=n_folds)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.90])

    _handle_figure_output(fig=fig, filename=filename, plot=plot)
    return fig



def plot_cv_roc_curves(
    checkpoint_dir: str | Path,
    n_folds: int = 5,
    pos_class: int = 1,
    filename: str | Path | None = None,
    plot: bool = True,
    fold_alpha: float = 0.80,
    std_alpha: float = 0.12,
    title: str = "Validation ROC Curves for Each Fold (Best Checkpoints)",
) -> plt.Figure:
    """
    Plot per-fold ROC curves from each fold's `history.json`
    (`best_val_predictions`), along with the chance diagonal, mean ROC curve,
    ±1 std shaded band, and each fold's argmax operating point (~0.50).
    """
    checkpoint_root = Path(checkpoint_dir)
    mean_fpr = np.linspace(0.0, 1.0, 100)

    interp_tprs: list[np.ndarray] = []
    fold_aucs: list[float] = []
    handles: list[Any] = []

    fig, ax = plt.subplots(figsize=(6.8, 6.4))

    for fold_idx in range(n_folds):
        history_path = checkpoint_root / f"fold_{fold_idx}" / "history.json"
        if not history_path.is_file():
            plt.close(fig)
            raise FileNotFoundError(f"Missing history file: {history_path}")

        with open(history_path, "r", encoding="utf-8") as f:
            preds = json.load(f)["best_val_predictions"]

        y_true = np.asarray(preds["y_true"], dtype=int)
        y_pred = np.asarray(preds["y_pred"], dtype=int)
        y_prob = np.asarray(preds["y_prob"], dtype=float)

        if y_prob.ndim != 2 or not (0 <= pos_class < y_prob.shape[1]):
            plt.close(fig)
            raise ValueError(
                f"Invalid `pos_class={pos_class}` for y_prob shape {y_prob.shape} "
                f"in fold {fold_idx}."
            )

        y_true_bin = (y_true == pos_class).astype(int)
        y_pred_bin = (y_pred == pos_class).astype(int)
        y_score = y_prob[:, pos_class]

        if len(np.unique(y_true_bin)) < 2:
            plt.close(fig)
            raise ValueError(
                f"Fold {fold_idx} validation set must contain both classes to compute ROC."
            )

        fpr, tpr, _ = roc_curve(y_true_bin, y_score)
        fold_auc = float(auc(fpr, tpr))
        fold_aucs.append(fold_auc)

        interp_tpr = np.interp(mean_fpr, fpr, tpr)
        interp_tpr[0] = 0.0
        interp_tpr[-1] = 1.0
        interp_tprs.append(interp_tpr)

        color = _get_fold_color(fold_idx)
        (line,) = ax.plot(
            fpr,
            tpr,
            color=color,
            linestyle="-",
            linewidth=1.6,
            alpha=fold_alpha,
            label=f"Fold {fold_idx + 1} (AUC = {fold_auc:.3f})",
            zorder=2,
        )
        handles.append(line)

        # Operating point corresponding to the exact argmax predictions in confusion matrix
        tp = int(((y_pred_bin == 1) & (y_true_bin == 1)).sum())
        tn = int(((y_pred_bin == 0) & (y_true_bin == 0)).sum())
        fp = int(((y_pred_bin == 1) & (y_true_bin == 0)).sum())
        fn = int(((y_pred_bin == 0) & (y_true_bin == 1)).sum())
        op_fpr = fp / (fp + tn)
        op_tpr = tp / (tp + fn)

        ax.scatter(
            [op_fpr],
            [op_tpr],
            color=color,
            marker="o",
            s=55,
            edgecolors=BEST_MARKER_EDGE_COLOR,
            linewidths=0.8,
            zorder=5,
        )

    # Mean ROC curve and ±1 std band (lighter opacity so individual folds stand out)
    mean_tpr = np.mean(interp_tprs, axis=0)
    std_tpr = np.std(interp_tprs, axis=0)
    mean_tpr[0] = 0.0
    mean_tpr[-1] = 1.0

    tprs_lower = np.clip(mean_tpr - std_tpr, 0.0, 1.0)
    tprs_upper = np.clip(mean_tpr + std_tpr, 0.0, 1.0)

    mean_auc = float(np.mean(fold_aucs))
    std_auc = float(np.std(fold_aucs))

    (mean_line,) = ax.plot(
        mean_fpr,
        mean_tpr,
        color=MEAN_LINE_COLOR,
        linestyle=MEAN_LINE_STYLE,
        linewidth=MEAN_LINE_WIDTH,
        alpha=MEAN_LINE_ALPHA,
        label=f"Mean ROC (AUC = {mean_auc:.3f} ± {std_auc:.3f})",
        zorder=4,
    )
    handles.append(mean_line)

    ax.fill_between(
        mean_fpr,
        tprs_lower,
        tprs_upper,
        color=STD_BAND_COLOR,
        alpha=std_alpha,
        zorder=1,
    )
    handles.append(
        mpatches.Patch(
            facecolor=STD_BAND_COLOR,
            alpha=std_alpha,
            edgecolor="none",
            label="±1 Std",
        )
    )

    (chance_line,) = ax.plot(
        [0.0, 1.0],
        [0.0, 1.0],
        color="#666666",
        linestyle="--",
        linewidth=1.2,
        alpha=0.85,
        label="Chance (AUC = 0.50)",
        zorder=1,
    )
    # handles.append(chance_line)

    handles.append(
        mlines.Line2D(
            [],
            [],
            color="none",
            marker="o",
            markersize=7,
            markerfacecolor="#777777",
            markeredgecolor=BEST_MARKER_EDGE_COLOR,
            markeredgewidth=0.8,
            label="Threshold 0.50 (argmax)",
        )
    )

    ax.set_title(title, fontsize=11.5, pad=10)
    ax.set_xlabel("False Positive Rate (1 − Specificity)", fontsize=10)
    ax.set_ylabel("True Positive Rate (Sensitivity)", fontsize=10)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, linestyle=":", alpha=GRID_ALPHA)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(handles=handles, loc="lower right", frameon=True, fontsize=8.5)

    fig.tight_layout()
    _handle_figure_output(fig, filename=filename, plot=plot)
    return fig


def print_cv_best_summary(
    fold_sources: Sequence[str | Path],
    metrics: Sequence[str] = (
        "loss",
        "accuracy",
        "auc",
        "f1",
        "sensitivity",
        "specificity",
    ),
    decimals: int = 3,
) -> dict[str, Any]:
    """
    Read each fold's `history.json` (without loading model checkpoints),
    extract validation metrics at `best_epoch`, and print an aligned
    summary table with per-fold values and Mean ± Std.
    """
    display_names = {
        "loss": "Loss",
        "accuracy": "Accuracy",
        "auc": "AUC-ROC",
        "f1": "F1",
        "sensitivity": "Sensitivity",
        "specificity": "Specificity",
    }

    if not fold_sources:
        raise ValueError("`fold_sources` cannot be empty.")

    rows: list[dict[str, Any]] = []
    for idx, src in enumerate(fold_sources):
        path = Path(src)
        if path.is_dir():
            path = path / "history.json"
        if not path.exists():
            raise FileNotFoundError(f"history.json not found for fold {idx + 1}: {path}")

        with open(path, "r", encoding="utf-8") as f:
            history = json.load(f)

        best_epoch = int(history["best_epoch"])
        val_list = history["val"]
        if not (1 <= best_epoch <= len(val_list)):
            raise ValueError(
                f"best_epoch ({best_epoch}) out of range [1, {len(val_list)}] in {path}."
            )

        best_metrics = val_list[best_epoch - 1]
        rows.append({
            "fold": f"Fold {idx + 1}",
            "best_epoch": best_epoch,
            **{m: float(best_metrics[m]) for m in metrics},
        })

    means = {m: float(np.mean([r[m] for r in rows])) for m in metrics}
    stds = {m: float(np.std([r[m] for r in rows], ddof=0)) for m in metrics}

    headers = ["Fold", "Best Ep", *(display_names.get(m, m.capitalize()) for m in metrics)]
    fold_lines = [
        [r["fold"], str(r["best_epoch"]), *(f"{r[m]:.{decimals}f}" for m in metrics)]
        for r in rows
    ]
    summary_line = [
        "Mean ± Std",
        "-",
        *(f"{means[m]:.{decimals}f} ± {stds[m]:.{decimals}f}" for m in metrics),
    ]

    all_lines = [headers, *fold_lines, summary_line]
    widths = [max(len(line[c]) for line in all_lines) for c in range(len(headers))]
    sep = "-+-".join("-" * w for w in widths)

    for i, line in enumerate(all_lines):
        print(
            " | ".join(
                line[c].ljust(widths[c]) if c == 0 else line[c].rjust(widths[c])
                for c in range(len(headers))
            )
        )
        if i == 0 or i == len(all_lines) - 2:
            print(sep)

    return {"folds": rows, "mean": means, "std": stds}

