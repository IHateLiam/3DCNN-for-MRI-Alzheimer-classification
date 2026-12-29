


"""
3D CNN for Alzheimer's Disease classification from volumetric T1 weighted MRI scans, designed to be compatible with Layerwise Relevance Propagation (LRP) explainability method.

Architecture:
    5x [Conv3D -> ReLU -> MaxPool3D(2)] encoder blocks, followed by a MaxPool3D(2) spatial reduction and a classification head.

Expected input: tensor of shape (B, 1, 128, 128, 128) (single-channel 3D MRI volume).
Output:         tensor of shape (B, 2): unnormalized class logits. [1, 0] means Cognitively Normal while [0, 1] means Alzheimer's Disease.
"""

import torch
import torch.nn as nn


class ConvBlock3DnoBN(nn.Module):
    """Basic convolutional block: Conv3D -> ReLU(inplace=False), repeated n_convs times, without normalization."""
    def __init__(self, in_channels: int, out_channels: int, n_convs: int = 1):
        super().__init__()
        layers = []
        for i in range(n_convs):
            layers += [
                nn.Conv3d(
                    in_channels if i == 0 else out_channels,
                    out_channels,
                    kernel_size=3,
                    padding=1,  # same padding: preserves spatial dimensions
                    bias=True, 
                ),
                nn.ReLU(inplace=False),
            ]
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)



class ConvNet3DLRP128(nn.Module):
    """
    LRP compatible 3D CNN for 128x128x128 volumetric inputs.

    Design choices for LRP compatibility:
        - No BatchNorm3d or InstanceNorm3d layers (preserves exact layer by layer relevance conservation).
        - ReLU(inplace=False) so forward activations remain intact for LRP's backward hooks.
        - Gradual MaxPool3d(2, 2) downsampling instead of Global Average Pooling.

    Spatial dimensions for an input of shape (B, 1, 128, 128, 128):
        - Stage 1: ConvBlock3DnoBN(1, c)    -> MaxPool3d(2) -> (B, c,  64, 64, 64)
        - Stage 2: ConvBlock3DnoBN(c, 2c)   -> MaxPool3d(2) -> (B, 2c, 32, 32, 32)
        - Stage 3: ConvBlock3DnoBN(2c, 4c)  -> MaxPool3d(2) -> (B, 4c, 16, 16, 16)
        - Stage 4: ConvBlock3DnoBN(4c, 8c)  -> MaxPool3d(2) -> (B, 8c,  8,  8,  8)
        - Stage 5: ConvBlock3DnoBN(8c, 8c)  -> MaxPool3d(2) -> (B, 8c,  4,  4,  4)
        - self.gap: MaxPool3d(2, 2)                         -> (B, 8c,  2,  2,  2)
        - Flatten                                           -> (B, 64c)
        - Classifier: Linear(64c, 8c) -> ReLU -> Dropout -> Linear(8c, 2) -> (B, 2)
    
    During training pass the raw output logits directly to nn.CrossEntropyLoss() (do not apply Softmax beforehand).
    For inference pass the raw output to nn.Softmax(dim=1) to obtain class probabilities in [0, 1].
    """
    def __init__(self, dropout_rate: float = 0.3, base_channels: int = 16):
        super().__init__()

        c = base_channels  # With base_channels=16, final encoder channels = 8 * 16 = 128

        # Convolutional encoder (5 pooling layers of stride 2 -> 128 / 2^5 = 4)
        self.encoder = nn.Sequential(
            ConvBlock3DnoBN(1, c),
            nn.MaxPool3d(kernel_size=2, stride=2),      # -> 64x64x64

            ConvBlock3DnoBN(c, c * 2),
            nn.MaxPool3d(kernel_size=2, stride=2),      # -> 32x32x32

            ConvBlock3DnoBN(c * 2, c * 4),
            nn.MaxPool3d(kernel_size=2, stride=2),      # -> 16x16x16

            ConvBlock3DnoBN(c * 4, c * 8),
            nn.MaxPool3d(kernel_size=2, stride=2),      # -> 8x8x8

            ConvBlock3DnoBN(c * 8, c * 8),
            nn.MaxPool3d(kernel_size=2, stride=2),      # -> 4x4x4
        )

        # must use standard MaxPool3d (not AdaptiveAvgPool3d, AvgPool3d, AdaptiveMaxPool3d)
        # as LRP relies on maxpooling indices (F.max_unpool3d) and other pooling layers raise NotImplementedError.
        self.gap = nn.MaxPool3d(kernel_size=2, stride=2)

        # Classification head: (c * 8) channels * (2 * 2 * 2) voxel = c * 64
        in_features = (c * 8) * 2 * 2 * 2
        self.classifier = nn.Sequential(
            nn.Linear(in_features, in_features // 8),
            nn.ReLU(inplace=False),
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features // 8, 2),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, (nn.BatchNorm3d, nn.InstanceNorm3d)):
                if m.weight is not None:
                    nn.init.ones_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.encoder(x)
        x = self.gap(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x





def count_parameters(model: nn.Module) -> int:
    """
    Print parameter counts for model parts and return total trainable parameters.
    Prints counts for: encoder, gap (if attribute exists), classifier, and total.
    """
    def params_of(module):
        return sum(p.numel() for p in module.parameters() if p.requires_grad)

    seen = set()

    def safe_params(module):
        total = 0
        for p in module.parameters():
            if not p.requires_grad:
                continue
            pid = id(p)
            if pid in seen:
                continue
            seen.add(pid)
            total += p.numel()
        return total

    parts = {}
    if hasattr(model, "encoder"):
        parts["encoder"] = safe_params(model.encoder)
    if hasattr(model, "gap"):
        parts["gap"] = safe_params(model.gap)
    if hasattr(model, "classifier"):
        parts["classifier"] = safe_params(model.classifier)

    # Include any remaining parameters not inside encoder/gap/classifier
    remaining = 0
    for p in model.parameters():
        if not p.requires_grad:
            continue
        pid = id(p)
        if pid in seen:
            continue
        seen.add(pid)
        remaining += p.numel()

    parts_sum = sum(parts.values())
    final_total = parts_sum + remaining

    print("Parameter counts:")
    for name, cnt in parts.items():
        print(f" - {name:12s}: {cnt:,}")
    if remaining:
        print(f" - {'other':12s}: {remaining:,}")
    print(f" => sum: {final_total:,}")

    old_params_count = params_of(model)
    print(f"old count: {old_params_count:,}")

    return final_total


