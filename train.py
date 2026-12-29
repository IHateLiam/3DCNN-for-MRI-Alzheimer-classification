"""
Loop di training per AlzheimerCNN3D.

Metriche calcolate ad ogni epoca (train e validation):
    - Loss (CrossEntropyLoss)
    - Accuracy
    - Sensitivity (Recall per la classe AD = 1)
    - Specificity (Recall per la classe sana = 0)
    - AUC-ROC
    - F1-score

Features:
    - Early stopping con patience configurabile
    - LR scheduling (ReduceLROnPlateau)
    - Salvataggio del best model checkpoint
    - Log dettagliato su console (e opzionalmente su file)
"""

import os
import time
import json
import logging
from dataclasses import dataclass, field, asdict
from typing import Any, Optional, Dict, List, Tuple, Union, Sequence

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import Adam, AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau


from sklearn.metrics import roc_auc_score, f1_score





@dataclass
class TrainConfig:
    """Training hyperparameters."""

    # Ottimizzazione
    lr: float = 1e-4
    weight_decay: float = 1e-4
    optimizer: str = "adamw"          # "adam" o "adamw"
    epochs: int = 100

    # LR scheduling
    lr_patience: int = 10             # epoche senza miglioramento prima di ridurre LR
    lr_factor: float = 0.5            # moltiplicatore LR quando si riduce
    lr_min: float = 1e-7

    # Early stopping
    early_stop_patience: int = 50     # epoche senza miglioramento prima di fermarsi
    early_stop_metric: str = "val_auc"  # metrica da monitorare

    # Checkpointing
    checkpoint_dir: str = "./checkpoints"
    save_every_n_epochs: int = 0      # 0 = solo best model

    # Class imbalance
    # Se il dataset è sbilanciato puoi pesare la loss: class_weight > 1
    # aumenta il peso degli AD (classe positiva), < 1 lo riduce.
    # None = nessun peso (classi bilanciate o già gestite dal sampler)
    class_weight: Optional[Union[Sequence[float], np.ndarray, torch.Tensor]] = None

    # Logging
    log_file: Optional[str] = None    # None = solo console
    verbose: bool = True


# metrics

@dataclass
class EpochMetrics:
    loss: float = 0.0
    accuracy: float = 0.0
    sensitivity: float = 0.0     # TP / (TP + FN)
    specificity: float = 0.0     # TN / (TN + FP)
    auc: float = 0.0
    f1: float = 0.0
    n_samples: int = 0

    def to_dict(self, prefix: str = "") -> Dict[str, float]:
        return {
            f"{prefix}loss": self.loss,
            f"{prefix}acc": self.accuracy,
            f"{prefix}sensitivity": self.sensitivity,
            f"{prefix}specificity": self.specificity,
            f"{prefix}auc": self.auc,
            f"{prefix}f1": self.f1,
        }


def compute_metrics(
    labels: np.ndarray,
    probs: np.ndarray,
    pos_class: int = 1, # positive class is AD
) -> EpochMetrics:
    # labels: (N,) ints 0 / 1
    # probs: (N, 2) from softmax
    preds = probs.argmax(axis=1)
    probs_pos = probs[:, pos_class]

    tp = int(((preds == pos_class) & (labels == pos_class)).sum())
    tn = int(((preds != pos_class) & (labels != pos_class)).sum())
    fp = int(((preds == pos_class) & (labels != pos_class)).sum())
    fn = int(((preds != pos_class) & (labels == pos_class)).sum())

    if (tp + tn + fp + fn) != len(labels):
        print(f"{'-'*25}\nWARNING: predictions number doesn't match ground truth labels\n{'-'*25}")
        print(f"tp: {tp}\ntn: {tn}\nfp: {fp}\nfn: {fn}\nlabels: {len(labels)}")

    accuracy    = (tp + tn) / len(labels) if len(labels) > 0 else 0.0
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    auc = float(roc_auc_score(labels, probs_pos))
    f1  = float(f1_score(labels, preds, zero_division=0))

    return EpochMetrics(
        accuracy=accuracy,
        sensitivity=sensitivity,
        specificity=specificity,
        auc=auc,
        f1=f1,
        n_samples=len(labels),
    )



def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    device: torch.device,
    is_train: bool,
) -> EpochMetrics:
    """
    Esegue una singola epoca di training o validation.
    Se is_train=False, non fa backward pass.
    """
    model.train() if is_train else model.eval()

    total_loss = 0.0
    all_labels: List[int] = []
    all_probs: List[float] = []

    context = torch.enable_grad() if is_train else torch.no_grad()

    with context:
        for batch_idx, (volumes, labels) in enumerate(loader):
            volumes = volumes.to(device)
            labels  = labels.to(device)

            logits = model(volumes)  # (B,2)
            loss = criterion(logits, labels)

            if is_train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            total_loss += loss.item() * volumes.size(0)

            # Converti logit in probabilità per le metriche
            probs = torch.softmax(logits, dim=1).detach().cpu().numpy()
            all_probs.extend(probs.tolist())
            all_labels.extend(labels.cpu().numpy().tolist())

    avg_loss = total_loss / len(all_labels) if all_labels else 0.0

    metrics = compute_metrics(
        np.array(all_labels),
        np.array(all_probs),
    )
    metrics.loss     = avg_loss
    metrics.n_samples = len(all_labels)
    return metrics


def train(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: TrainConfig,
    device: Optional[torch.device] = None,
) -> Dict[str, List[EpochMetrics]]:
    """
    Addestra il modello e restituisce la history completa delle metriche.

    Ritorna:
        {
            "train": [EpochMetrics, ...],   # una entry per epoca
            "val":   [EpochMetrics, ...],
        }
    """


    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    logger = _setup_logger(config.log_file, config.verbose)
    logger.info(f"Training on device: {device}")
    logger.info(f"Number of parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    os.makedirs(config.checkpoint_dir, exist_ok=True)

    class_w = torch.tensor(config.class_weight, device=device) if config.class_weight is not None else None
    criterion = nn.CrossEntropyLoss(weight=class_w)

    if config.optimizer.lower() == "adamw":
        optimizer = AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    else:
        optimizer = Adam(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)

    scheduler = ReduceLROnPlateau(
        optimizer, mode="max",  
        factor=config.lr_factor,
        patience=config.lr_patience,
        min_lr=config.lr_min,
    )

    best_val_metric = -float("inf")
    epochs_no_improve = 0
    best_epoch = 0
    history: Dict[str, List[EpochMetrics]] = {"train": [], "val": []}

    for epoch in range(1, config.epochs + 1):
        t0 = time.time()

        train_metrics = run_epoch(model, train_loader, criterion, optimizer, device, is_train=True)
        val_metrics   = run_epoch(model, val_loader,   criterion, None,      device, is_train=False)

        history["train"].append(train_metrics)
        history["val"].append(val_metrics)

        monitor_value = _get_monitor_value(val_metrics, config.early_stop_metric)
        scheduler.step(monitor_value)

        elapsed = time.time() - t0
        _log_epoch(logger, epoch, config.epochs, train_metrics, val_metrics,
                   optimizer.param_groups[0]["lr"], elapsed)

        if monitor_value > best_val_metric:
            best_val_metric = monitor_value
            epochs_no_improve = 0
            best_epoch = epoch
            _save_checkpoint(model, optimizer, epoch, val_metrics, config.checkpoint_dir, tag="best")
        else:
            epochs_no_improve += 1

        if config.save_every_n_epochs > 0 and epoch % config.save_every_n_epochs == 0:
            _save_checkpoint(model, optimizer, epoch, val_metrics, config.checkpoint_dir, tag=f"epoch{epoch:04d}")

        if epochs_no_improve >= config.early_stop_patience:
            logger.info(f"\nEarly stopping at epoch {epoch} "
                        f"(no improvement since {config.early_stop_patience} epochs)")
            logger.info(f"Best epoch: {best_epoch}, best {config.early_stop_metric}: {best_val_metric:.4f}")
            break

    history["best_val_predictions"] = _evaluate_best_checkpoint(
        model=model,
        val_loader=val_loader,
        checkpoint_dir=config.checkpoint_dir,
        device=device,
    )

    _save_history(history, config.checkpoint_dir, best_epoch=best_epoch)
    logger.info(
        f"\nTraining completed. Best epoch: {best_epoch} "
        f"({config.early_stop_metric}={best_val_metric:.4f}) -> {config.checkpoint_dir}/best.pt"
    )
    return history


def _get_monitor_value(metrics: EpochMetrics, metric_name: str) -> float:
    mapping = {
        "val_auc":         metrics.auc,
        "val_acc":         metrics.accuracy,
        "val_f1":          metrics.f1,
        "val_sensitivity": metrics.sensitivity,
        "val_loss":        -metrics.loss,  # negato perché vogliamo massimizzare
    }
    if metric_name not in mapping:
        raise ValueError(f"Unknown metric: {metric_name}. "
                         f"Available metrics: {list(mapping.keys())}")
    return mapping[metric_name]


def _log_epoch(
    logger: logging.Logger,
    epoch: int,
    total_epochs: int,
    train: EpochMetrics,
    val: EpochMetrics,
    lr: float,
    elapsed: float,
):
    logger.info(
        f"Ep {epoch:4d}/{total_epochs} | "
        f"[TRAIN] loss={train.loss:.4f} acc={train.accuracy:.3f} "
        f"sens={train.sensitivity:.3f} spec={train.specificity:.3f} "
        f"auc={train.auc:.3f} f1={train.f1:.3f} | "
        f"[VAL]   loss={val.loss:.4f} acc={val.accuracy:.3f} "
        f"sens={val.sensitivity:.3f} spec={val.specificity:.3f} "
        f"auc={val.auc:.3f} f1={val.f1:.3f} | "
        f"lr={lr:.2e} | {elapsed:.1f}s"
    )


def _save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    val_metrics: EpochMetrics,
    checkpoint_dir: str,
    tag: str,
):
    path = os.path.join(checkpoint_dir, f"{tag}.pt")
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "val_metrics": asdict(val_metrics),
    }, path)


def _save_history(
    history: Dict[str, Any],
    checkpoint_dir: str,
    best_epoch: Optional[int] = None,
) -> None:
    """Serializza la history come JSON per poterla plottare in seguito."""
    history_serializable: Dict[str, Any] = {}
    if best_epoch is not None:
        history_serializable["best_epoch"] = int(best_epoch)

    for split in ("train", "val"):
        if split in history:
            history_serializable[split] = [asdict(m) for m in history[split]]

    if "best_val_predictions" in history:
        history_serializable["best_val_predictions"] = history["best_val_predictions"]

    with open(os.path.join(checkpoint_dir, "history.json"), "w", encoding="utf-8") as f:
        json.dump(history_serializable, f, indent=2)
        

def _setup_logger(log_file: Optional[str], verbose: bool) -> logging.Logger:
    logger = logging.getLogger("train")
    logger.setLevel(logging.INFO if verbose else logging.WARNING)
    logger.propagate = False # otherwise it logs two times the lines

    for handler in logger.handlers[:]:
        handler.close()
        logger.removeHandler(handler)

    fmt = logging.Formatter("%(asctime)s  %(message)s", datefmt="%H:%M:%S")

    # Handler console
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    # Handler file (opzionale)
    if log_file:
        fh = logging.FileHandler(log_file)
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    return logger


def _evaluate_best_checkpoint(
    model: nn.Module,
    val_loader: DataLoader,
    checkpoint_dir: str,
    device: torch.device,
) -> Dict[str, Any]:
    """
    Reload `best.pt`, run inference over `val_loader`, and return
    JSON-serializable predictions linked to `val_loader.dataset.filepaths`.
    """
    best_path = os.path.join(checkpoint_dir, "best.pt")
    if not os.path.exists(best_path):
        raise FileNotFoundError(
            f"Best model checkpoint not found at {best_path}; cannot run final validation inference."
        )

    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    all_labels: List[int] = []
    all_preds: List[int] = []
    all_probs: List[List[float]] = []

    with torch.no_grad():
        for volumes, labels in val_loader:
            volumes = volumes.to(device)
            logits = model(volumes)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            preds = probs.argmax(axis=1)

            all_labels.extend(labels.tolist())
            all_preds.extend(preds.tolist())
            all_probs.extend(probs.tolist())

    if not all_labels:
        raise ValueError("`val_loader` yielded 0 samples during best-model evaluation.")

    result: Dict[str, Any] = {
        "best_epoch": int(checkpoint["epoch"]),
        "y_true": all_labels,
        "y_pred": all_preds,
        "y_prob": all_probs,
    }

    resolved_paths = getattr(val_loader.dataset, "filepaths", None)
    if resolved_paths is not None:
        if not isinstance(val_loader.sampler, torch.utils.data.SequentialSampler):
            raise ValueError(
                "Cannot reliably align `filepaths` with predictions because `val_loader` "
                "does not use a `SequentialSampler` (make sure `shuffle=False` on `val_loader`)."
            )
        if len(resolved_paths) != len(all_labels):
            raise ValueError(
                f"Length mismatch between dataset `filepaths` ({len(resolved_paths)}) and "
                f"validation predictions ({len(all_labels)})."
            )

        str_paths = [str(p) for p in resolved_paths]
        result["filepaths"] = str_paths
        result["records"] = [
            {
                "filename": os.path.basename(fp),
                "filepath": fp,
                "y_true": yt,
                "y_pred": yp,
                "y_prob": prob,
            }
            for fp, yt, yp, prob in zip(str_paths, all_labels, all_preds, all_probs)
        ]

    return result




def load_best_model(model: nn.Module, checkpoint_dir: str, device: torch.device) -> nn.Module:
    """Carica i pesi del miglior checkpoint salvato."""
    path = os.path.join(checkpoint_dir, "best.pt")
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    print(f"Model loaded from epoch {checkpoint['epoch']} "
          f"(val AUC: {checkpoint['val_metrics'].get('auc', 'n/a'):.4f})")
    return model.to(device)


def plot_history(checkpoint_dir: str, metrics_to_plot = ["loss", "accuracy", "auc", "f1", "sensitivity", "specificity"]):
    """
    Plotta le curve di training e validation dalla history salvata.
    Richiede matplotlib.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("Install matplotlib: pip install matplotlib")
        return

    history_path = os.path.join(checkpoint_dir, "history.json")
    if not os.path.exists(history_path):
        print(f"history.json not found in in {checkpoint_dir}")
        return

    with open(history_path) as f:
        history = json.load(f)

    n = len(metrics_to_plot)
    if n == 0:
        print("No metrics to plot")
        return

    ncols = min(3, n)                         
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))
    axes = np.array(axes).reshape(-1)

    epochs = range(1, len(history["train"]) + 1)

    for i, metric in enumerate(metrics_to_plot):
        ax = axes[i]
        train_vals = [m[metric] for m in history["train"]]
        val_vals   = [m[metric] for m in history["val"]]
        ax.plot(epochs, train_vals, label="train", linewidth=2)
        ax.plot(epochs, val_vals,   label="val",   linewidth=2)
        ax.set_title(metric.capitalize())
        ax.set_xlabel("Epoch")
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    for ax in axes[n:]:
        ax.axis("off")

    plt.tight_layout()
    out_path = os.path.join(checkpoint_dir, "training_curves.png")
    plt.savefig(out_path, dpi=150)
    plt.show()
    print(f"Plots saved in {out_path}")




### stratified kfold
import json
import os
import pandas as pd
from sklearn.model_selection import StratifiedKFold


def make_stratified_splits(
    df: pd.DataFrame,
    n_splits: int = 5,
    random_state: int = 42,
) -> list[dict]:
    """
    Generate `n_splits` stratified train/validation splits from `df`
    (expects 'filepath' and 'label' columns).
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    splits = []

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(df, df["label"])):
        train_df = df.iloc[train_idx]
        val_df = df.iloc[val_idx]

        train_labels = train_df["label"].tolist()
        val_labels = val_df["label"].tolist()

        splits.append({
            "fold": fold_idx,
            "train_paths": train_df["filepath"].tolist(),
            "train_labels": train_labels,
            "val_paths": val_df["filepath"].tolist(),
            "val_labels": val_labels,
        })

    return splits


def save_split_info(split: dict, checkpoint_dir: str) -> None:
    """Save validation file paths and labels of a fold for later LRP analysis."""
    os.makedirs(checkpoint_dir, exist_ok=True)
    info = {
        "fold": split["fold"],
        "val_paths": split["val_paths"],
        "val_labels": split["val_labels"],
    }
    with open(os.path.join(checkpoint_dir, "split_info.json"), "w") as f:
        json.dump(info, f, indent=2)
