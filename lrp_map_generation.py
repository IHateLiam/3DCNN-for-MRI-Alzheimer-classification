from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from my_utils import load_oof_prediction_records


HEATMAP_SUFFIX = "_lrp_heatmap.npy"


def _normalize_stem(filename: str) -> str:
    """Strip '.nii.gz' or a single file extension from a NIfTI filename."""
    name = Path(filename).name
    return name[:-7] if name.endswith(".nii.gz") else Path(name).stem


def _import_innvestigate_model(lrp_repo_dir: str | Path | None) -> Any:
    """Import InnvestigateModel, adding lrp_repo_dir to the sys.path."""
    if lrp_repo_dir is not None:
        repo_path = Path(lrp_repo_dir).resolve()
        if not repo_path.is_dir():
            raise FileNotFoundError(f"`lrp_repo_dir` does not exist: {repo_path}")
        repo_str = str(repo_path)
        if repo_str not in sys.path:
            sys.path.insert(0, repo_str)

    try:
        from innvestigator import InnvestigateModel
    except ImportError as exc:
        raise ImportError("Could not import `InnvestigateModel`. Pass `lrp_repo_dir` pointing to the Pytorch-LRP repository containing `innvestigator.py`.") from exc

    return InnvestigateModel


def generate_oof_lrp_heatmaps(
    model_factory: Callable[[int], nn.Module],
    create_data_loader_fn: Callable[..., DataLoader],
    checkpoint_root: str | Path,
    output_dir: str | Path,
    n_folds: int = 5,
    lrp_repo_dir: str | Path | None = None,
    checkpoint_filename: str = "best.pt",
    target_shape: tuple[int, int, int] = (128, 128, 128),
    method: str = "b-rule",
    beta: float = 0.0,
    lrp_exponent: int = 1,
    epsilon: float = 1e-6,
    use_softmax: bool = True,
    rel_for_class: int | None = None,
    device: str | torch.device = "cpu",
    overwrite: bool = False,
    expected_num_heatmaps: int | None = None,
) -> int:
    """
    Generate raw, unnormalized out-of-fold 3D LRP heatmaps across `n_folds`
    (`checkpoint_root/fold_0` .. `fold_{n_folds - 1}`) and save them flat into
    `output_dir` as `<stem>_lrp_heatmap.npy`.

    Assumes integer ground-truth labels (`0` = CN, `1` = AD) and that
    `create_data_loader_fn` accepts `(filepaths, labels, target_shape=..., shuffle=False, batch_size=1)`.
    Returns the number of saved heatmap files.
    """
    ckpt_root = Path(checkpoint_root)
    out_dir = Path(output_dir)

    # 1. Load OOF records from fold_k/history.json and run minimal upfront checks
    all_records = load_oof_prediction_records(checkpoint_root=ckpt_root, n_folds=n_folds,)
    if expected_num_heatmaps is not None and len(all_records) != expected_num_heatmaps:
        raise ValueError(f"Expected {expected_num_heatmaps} OOF scans across {n_folds} folds, found {len(all_records)}.")

    records_by_fold: dict[int, list[dict[str, Any]]] = {k: [] for k in range(n_folds)}
    seen_stems: set[str] = set()
    existing_targets: list[Path] = []

    for rec in all_records:
        if "filepath" not in rec:
            raise KeyError(f"Record for '{rec['filename']}' (fold {rec['fold']}) is missing 'filepath'.")
        if not Path(str(rec["filepath"])).is_file():
            raise FileNotFoundError(f"Input NIfTI not found: {rec['filepath']}. Make sure training and LRP run in the same environment.")

        stem = _normalize_stem(str(rec["filename"]))
        if stem in seen_stems:
            raise ValueError(f"Duplicate subject stem '{stem}' across folds.")
        seen_stems.add(stem)

        target_path = out_dir / f"{stem}{HEATMAP_SUFFIX}"
        if target_path.exists() and not overwrite:
            existing_targets.append(target_path)

        records_by_fold[int(rec["fold"])].append(rec)

    for fold_idx in range(n_folds):
        ckpt_path = ckpt_root / f"fold_{fold_idx}" / checkpoint_filename
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")

    if existing_targets:
        raise FileExistsError(f"Found {len(existing_targets)} existing heatmap(s) in '{out_dir}' (first: '{existing_targets[0].name}'). Set `overwrite=True` to replace them.")

    # 2. Import LRP backend and create output directory
    innvestigate_cls = _import_innvestigate_model(lrp_repo_dir)
    torch_device = torch.device(device)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 3. Compute raw LRP heatmaps fold by fold (one model in memory at a time)
    saved_count = 0

    for fold_idx in range(n_folds):
        fold_records = records_by_fold[fold_idx]
        if not fold_records:
            raise ValueError(f"Fold {fold_idx} has no validation records.")

        ckpt_path = ckpt_root / f"fold_{fold_idx}" / checkpoint_filename
        print(f"\n[LRP] Fold {fold_idx + 1}/{n_folds}: loading {ckpt_path} ({len(fold_records)} scans)")

        checkpoint = torch.load(ckpt_path, map_location=torch_device, weights_only=False)

        model = model_factory(fold_idx)
        model.load_state_dict(checkpoint["model_state_dict"])
        model = model.to(torch_device)
        model.eval()

        input_paths = [str(rec["filepath"]) for rec in fold_records]
        labels = [int(rec["y_true"]) for rec in fold_records]
        val_loader = create_data_loader_fn(
            input_paths,
            labels,
            target_shape=target_shape,
            shuffle=False,
            batch_size=1,
        )

        lrp_net = nn.Sequential(model, nn.Softmax(dim=1)).to(torch_device) if use_softmax else model
        lrp_net.eval()

        inn_model = innvestigate_cls(
            the_model=lrp_net,
            lrp_exponent=lrp_exponent,
            method=method,
            beta=beta,
            epsilon=epsilon,
        )
        if torch_device.type == "cuda":
            cuda_idx = (
                torch_device.index
                if torch_device.index is not None
                else torch.cuda.current_device()
            )
            inn_model.cuda(cuda_idx)
        else:
            inn_model.cpu()
        inn_model.eval()

        for (volumes, _), rec in zip(val_loader, fold_records):
            stem = _normalize_stem(str(rec["filename"]))
            _, relevance = inn_model.innvestigate(
                in_tensor=volumes.to(torch_device),
                rel_for_class=rel_for_class,
            )

            heatmap_np = relevance[0, 0].detach().cpu().numpy().astype(np.float32, copy=False)
            if heatmap_np.shape != target_shape or not np.all(np.isfinite(heatmap_np)):
                raise ValueError(f"Invalid LRP heatmap for '{stem}': shape={heatmap_np.shape}, expected={target_shape}, finite={bool(np.all(np.isfinite(heatmap_np)))}.")

            out_path = out_dir / f"{stem}{HEATMAP_SUFFIX}"
            np.save(out_path, heatmap_np)
            saved_count += 1

        del inn_model, lrp_net, model, checkpoint, val_loader
        if torch_device.type == "cuda":
            torch.cuda.empty_cache()

    print(f"\n[LRP] Done. Saved {saved_count} heatmaps to '{out_dir}'.")
    return saved_count


