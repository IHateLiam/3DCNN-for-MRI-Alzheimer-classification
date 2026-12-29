

from pathlib import Path
from typing import Any
import json
import matplotlib.pyplot as plt
import numpy as np
import nibabel as nib
from typing import Optional, Sequence
from scipy.ndimage import zoom


def plot_three_slices(img_data, cmap='gray', title="", clip_95=False):
    data = np.clip(img_data, None, np.percentile(img_data, 95)) if clip_95 else img_data
    vmin, vmax = data.min(), data.max()

    z, y, x = data.shape
    fig, axs = plt.subplots(1, 3, figsize=(12, 4))
    axs[0].imshow(data[z // 2, :, :].T, cmap=cmap, origin='lower', vmin=vmin, vmax=vmax)
    axs[0].set_title('axis 0 (Sagittal)')
    axs[1].imshow(data[:, y // 2, :].T, cmap=cmap, origin='lower', vmin=vmin, vmax=vmax)
    axs[1].set_title('axis 1 (Coronal)')
    axs[2].imshow(data[:, :, x // 2].T, cmap=cmap, origin='lower', vmin=vmin, vmax=vmax)
    axs[2].set_title('axis 2 (Axial)')
    if title:
        fig.suptitle(title)
    plt.tight_layout()
    plt.show()




def save_nifti(
    volume: np.ndarray,
    out_path: str,
    reference_path: Optional[str] = None,
    affine: Optional[np.ndarray] = None,
    dtype=np.float32,
    transpose_axes: Optional[Sequence[int]] = None,
):
    vol = np.asarray(volume, dtype=dtype)
    if transpose_axes is not None:
        vol = np.transpose(vol, axes=transpose_axes)

    header = None
    if reference_path:
        ref = nib.load(reference_path)
        affine = ref.affine
        header = ref.header.copy()
        header.set_data_dtype(dtype)

    if affine is None:
        affine = np.eye(4)

    img = nib.Nifti1Image(vol, affine, header=header)
    nib.save(img, out_path)



import nibabel as nib
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader
from scipy.ndimage import zoom
# from nitorch.transforms import Compose, SagittalFlip, SagittalTranslate

from dataset import BrainMRIDataset
def create_data_loader(filepaths, labels, target_shape=(128, 128, 128), shuffle=False, batch_size=4):
    dataset = BrainMRIDataset(
        filepaths=filepaths,
        labels=labels,
        target_shape=target_shape,
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
    return loader


def to_one_hot(int_array, num_classes=None):
    """
    Converts an input array of integers into a one-hot encoded array.
    The output will have shape: (*original_shape, num_classes).
    """
    if num_classes is None:
        num_classes = int_array.max() + 1

    # Use np.eye to create the one-hot vectors
    one_hot = np.eye(num_classes)[int_array]
    return one_hot


from typing import Tuple

def preprocess_volume(
    volume: np.ndarray,
    target_shape: Tuple[int, int, int],
    device: torch.device,
) -> torch.Tensor:
    if volume.shape != target_shape:
        factors = tuple(t / s for t, s in zip(target_shape, volume.shape))
        volume = zoom(volume.astype(np.float32), factors, order=1)

    mask = volume > 0
    if mask.any():
        mean = volume[mask].mean()
        std = volume[mask].std() + 1e-8
        volume = np.where(mask, (volume - mean) / std, 0.0)

    tensor = torch.from_numpy(volume.astype(np.float32)).unsqueeze(0).unsqueeze(0)
    return tensor.to(device)


def load_volume(nifti_path: str) -> np.ndarray:
    """Load a NIfTI file."""
    data = np.asarray(nib.load(nifti_path).dataobj, dtype=np.float32)
    if data.ndim == 4:
        data = data[..., 0]
    print(f"[data] Loaded NIfTI: {data.shape}")
    return data



def resize_image(input_image, target_shape, order=0):
    factors = tuple(t / s for t, s in zip(target_shape, input_image.shape))
    resized_image = zoom(input_image, factors, order=order)
    return resized_image


def compute_fold_class_weight(split: dict, verbose: bool = False) -> list[float]:
    """Compute balanced [w_CN, w_AD] CrossEntropyLoss weights from a fold's train split."""
    train_labels = split["train_labels"]
    n_train = len(train_labels)
    n_train_cn = sum(y == 0 for y in train_labels)
    n_train_ad = sum(y == 1 for y in train_labels)

    if n_train_cn == 0 or n_train_ad == 0:
        raise ValueError(f"Fold {split.get('fold', '?')} train set must contain both classes (CN={n_train_cn}, AD={n_train_ad}).")

    class_weight = [
        n_train / (2 * n_train_cn),
        n_train / (2 * n_train_ad),
    ]

    if verbose:
        val_labels = split["val_labels"]
        n_val_cn = sum(y == 0 for y in val_labels)
        n_val_ad = sum(y == 1 for y in val_labels)
        print(f"Train: {n_train} (CN={n_train_cn}, AD={n_train_ad})")
        print(f"Val: {len(val_labels)} (CN={n_val_cn}, AD={n_val_ad})")
        print(f"class_weight=[{class_weight[0]:.3f}, {class_weight[1]:.3f}]")

    return class_weight

    

# lrp related functions


def validate_heatmap(
    heatmap: np.ndarray,
    expected_shape: tuple[int, int, int],
) -> None:
    """
    Validate that the 3D heatmap matches the atlas grid and contains only finite
    floating-point values.

    Designed for: `load_and_align_heatmap` and `compute_subject_region_means`.
    """
    if not isinstance(heatmap, np.ndarray):
        raise TypeError(f"`heatmap` must be a numpy.ndarray, got {type(heatmap).__name__}.")
    if heatmap.ndim != 3:
        raise ValueError(f"`heatmap` must be 3D, got shape {heatmap.shape}.")
    if not np.issubdtype(heatmap.dtype, np.floating):
        raise TypeError(
            f"`heatmap` must have a floating-point dtype, got {heatmap.dtype}."
        )
    if heatmap.shape != expected_shape:
        raise ValueError(
            f"`heatmap` shape {heatmap.shape} does not match `atlas` shape {expected_shape}."
        )
    if not np.all(np.isfinite(heatmap)):
        raise ValueError("`heatmap` contains NaN or Inf values.")

    
def load_and_align_heatmap(
    heatmap_path: str | Path,
    target_shape: tuple[int, int, int],
) -> np.ndarray:
    """
    Load a 3D `.npy` LRP heatmap and align it to `target_shape` via trilinear
    interpolation if shapes differ.

    Parameters
    ----------
    heatmap_path : str | Path
        Path to the `.npy` heatmap file.
    target_shape : tuple[int, int, int]
        Reference 3D grid shape (typically `atlas.shape`).

    Returns
    -------
    np.ndarray
        Float64 array of shape `target_shape`.
    """
    path = Path(heatmap_path)
    if not path.exists():
        raise FileNotFoundError(f"Heatmap file not found: {path}")

    raw = np.load(path).squeeze().astype(np.float64)
    if raw.ndim != 3:
        raise ValueError(f"Expected 3D heatmap in {path}, got shape {raw.shape}.")

    if raw.shape != target_shape:
        factors = [t / s for t, s in zip(target_shape, raw.shape)]
        aligned = zoom(raw, factors, order=1).astype(np.float64)
    else:
        aligned = raw

    validate_heatmap(aligned, expected_shape=target_shape)
    return aligned



def load_oof_prediction_records(
    checkpoint_root: str | Path,
    n_folds: int = 5,
) -> list[dict[str, Any]]:
    """
    Load and concatenate out-of-fold `best_val_predictions["records"]` from
    `fold_0/history.json` ... `fold_{n_folds - 1}/history.json`.

    Parameters
    ----------
    checkpoint_root : str | Path
        Root directory containing `fold_0` ... `fold_{n_folds - 1}`.
    n_folds : int, default=5
        Number of cross-validation folds to read.

    Returns
    -------
    list[dict[str, Any]]
        Flat list of per-subject prediction records enriched with `"fold"`.
    """
    root = Path(checkpoint_root)
    if not root.exists():
        raise FileNotFoundError(f"Checkpoint root directory not found: {root}")

    all_records: list[dict[str, Any]] = []
    required_keys = {"filename", "y_true", "y_pred", "y_prob"}

    for fold_idx in range(n_folds):
        history_path = root / f"fold_{fold_idx}" / "history.json"
        if not history_path.exists():
            raise FileNotFoundError(f"Missing fold history file: {history_path}")

        with open(history_path, "r", encoding="utf-8") as f:
            payload = json.load(f)

        if "best_val_predictions" not in payload or "records" not in payload["best_val_predictions"]:
            raise KeyError(
                f"`best_val_predictions['records']` not found in {history_path}."
            )

        for rec in payload["best_val_predictions"]["records"]:
            missing = required_keys - set(rec.keys())
            if missing:
                raise KeyError(
                    f"Record in {history_path} is missing required keys: {sorted(missing)}"
                )
            all_records.append({"fold": fold_idx, **rec})

    if not all_records:
        raise ValueError(f"No out-of-fold prediction records found under {root}.")

    return all_records


def match_heatmaps_to_predictions(
    lrp_dir: str | Path,
    checkpoint_dir: str | Path,
    n_folds: int = 5,
    heatmap_suffix: str = "_lrp_heatmap.npy",
) -> list[dict[str, Any]]:
    """
    Discover LRP heatmap files in `lrp_dir` and return their matching
    out-of-fold validation prediction dicts loaded from `checkpoint_dir`.

    Parameters
    ----------
    lrp_dir : str | Path
        Directory containing `*{heatmap_suffix}` files.
    checkpoint_dir : str | Path
        Root directory containing `fold_0` ... `fold_{n_folds - 1}` with `history.json`.
    n_folds : int, default=5
        Number of cross-validation folds to read.
    heatmap_suffix : str, default="_lrp_heatmap.npy"
        Filename suffix appended to each scan stem when saving heatmaps.

    Returns
    -------
    list[dict[str, Any]]
        List (sorted by heatmap filename) of OOF prediction dicts
        (`fold`, `filename`, `y_true`, `y_pred`, `y_prob`) matching the discovered heatmaps.
    """
    lrp_path = Path(lrp_dir)
    if not lrp_path.is_dir():
        raise FileNotFoundError(f"LRP heatmap directory not found: {lrp_path}")

    heatmap_files = sorted(lrp_path.glob(f"*{heatmap_suffix}"))
    if not heatmap_files:
        raise FileNotFoundError(f"No '*{heatmap_suffix}' files found in {lrp_path}.")

    oof_predictions = load_oof_prediction_records(
        checkpoint_root=checkpoint_dir,
        n_folds=n_folds,
    )

    predictions_by_stem: dict[str, dict[str, Any]] = {}
    for rec in oof_predictions:
        name = Path(str(rec["filename"])).name
        stem = name[:-7] if name.endswith(".nii.gz") else Path(name).stem
        if stem in predictions_by_stem:
            raise ValueError(f"Duplicate subject stem '{stem}' found across CV folds.")
        predictions_by_stem[stem] = rec

    matched_predictions: list[dict[str, Any]] = []
    for hmap_path in heatmap_files:
        stem = hmap_path.name[: -len(heatmap_suffix)]
        if stem not in predictions_by_stem:
            raise KeyError(
                f"Heatmap '{hmap_path.name}' has no matching prediction in {checkpoint_dir}."
            )
        matched_predictions.append(predictions_by_stem[stem])

    return matched_predictions




import os
import random
import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False