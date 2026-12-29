"""
PyTorch Dataset for volumetric T1 weighted MRI scans in NIfTI format (.nii / .nii.gz).

Expected inputs:
    Two aligned Python sequences passed to the constructor:
        - filepaths: paths to NIfTI volumes (in the pipeline, built from dataset.csv [filename, label])
        - labels:    integer class labels (0 = CN, 1 = AD)

Preprocessing per volume:
    Reorient to canonical RAS+ orientation.
    Suppress interpolation ringing in the background by setting voxels below
       0.01 * P95 (where P95 is the volume's 95th intensity percentile) to 0.0.
    Resize to target_shape via trilinear interpolation (order=1) if shapes differ.
    Z-score normalize brain voxels (clipped to [-2.5, 2.5] to limit outliers)
       and shift them by +2.5 into [0.0, 5.0]. Shifting keeps all brain values
       non negative, which avoids the dark border around the cortex caused by
       zero centered Z-scoring. Keeping the background fixed at 0.0 avoids
       eventual patient specific background values and matches Conv3d zero padding.

Output per item:
    - image: float32 tensor of shape (1, D, H, W)
    - label: int64 (`torch.long`) scalar tensor for CrossEntropyLoss
"""

import numpy as np
import torch
from torch.utils.data import Dataset
from scipy.ndimage import zoom

try:
    import nibabel as nib
except ImportError:
    raise ImportError("Install nibabel: pip install nibabel")


class BrainMRIDataset(Dataset):
    def __init__(self, filepaths, labels, target_shape=(128, 128, 128)):
        self.filepaths = filepaths
        self.labels = labels
        self.target_shape = target_shape

    def __len__(self):
        return len(self.filepaths)

    def __getitem__(self, idx):
        img = nib.as_closest_canonical(nib.load(self.filepaths[idx]))
        vol = img.get_fdata().astype(np.float32)
        
        bg_thresh = 0.01 * np.percentile(vol, 95)
        vol[vol < bg_thresh] = 0.0
        if self.target_shape is not None and vol.shape != self.target_shape:
            factors = [t / s for t, s in zip(self.target_shape, vol.shape)]
            vol = zoom(vol, factors, order=1)
        mask = vol > bg_thresh
        if mask.any():
            mean = vol[mask].mean()
            std = vol[mask].std() + 1e-8
            z = np.clip((vol - mean) / std, -2.5, 2.5) + 2.5  # range [0.0, 5.0]
            vol = np.where(mask, z, 0.0)


        tensor = torch.from_numpy(vol).float().unsqueeze(0)  # (1, D, H, W)

        return tensor, torch.tensor(self.labels[idx], dtype=torch.long) # return as long for CrossEntropyLoss
    
