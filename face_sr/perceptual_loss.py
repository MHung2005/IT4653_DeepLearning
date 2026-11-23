"""Shared VGG-19 ImageNet perceptual loss for Track B (FP32, unclamped SR, indices [8, 17, 26])."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


VGG19_LAYER_INDICES: tuple[int, ...] = (8, 17, 26)
VGG19_LAYER_NAMES: dict[int, str] = {
    8: "relu2_2",
    17: "relu3_4",
    26: "relu4_4",
}


class VGG19PerceptualLoss(nn.Module):
    """Frozen FP32 VGG-19 L1 feature loss at [8, 17, 26] with equal 1/3 weights.

    Inputs `sr` and `hr` are expected in [-1, 1]. `sr` is mapped to [0, 1] without
    clamping so gradients flow cleanly through out-of-range predictions.
    """

    def __init__(
        self,
        layer_indices: Sequence[int] = VGG19_LAYER_INDICES,
        pretrained: bool = True,
        backbone: nn.Module | None = None,
    ):
        super().__init__()
        self.layer_indices = tuple(int(i) for i in layer_indices)
        if not self.layer_indices:
            raise ValueError("layer_indices must not be empty")
        if backbone is None:
            from torchvision.models import VGG19_Weights, vgg19

            weights = VGG19_Weights.IMAGENET1K_V1 if pretrained else None
            full = vgg19(weights=weights)
            features = full.features
        else:
            features = backbone.features if hasattr(backbone, "features") else backbone

        max_idx = max(self.layer_indices)
        if len(features) <= max_idx:
            raise ValueError(f"Feature sequence length {len(features)} <= max index {max_idx}")
        for idx in self.layer_indices:
            if not isinstance(features[idx], nn.ReLU):
                raise ValueError(
                    f"Expected nn.ReLU at VGG19 features[{idx}], got {type(features[idx]).__name__}"
                )

        # Retain only layers 0..max_idx and enforce frozen FP32 eval mode.
        self.slices = nn.ModuleList(list(features[: max_idx + 1])).float().eval()
        for param in self.slices.parameters():
            param.requires_grad = False

        mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
        self.register_buffer("imagenet_mean", mean)
        self.register_buffer("imagenet_std", std)
        self.layer_weight = 1.0 / len(self.layer_indices)
        self.eval()

    def train(self, mode: bool = True):
        # Always stay in eval mode regardless of outer train/eval calls.
        super().train(False)
        return self

    def _preprocess_unclamped(self, x_11: torch.Tensor) -> torch.Tensor:
        x_01 = (x_11.float() + 1.0) * 0.5
        return (x_01 - self.imagenet_mean) / self.imagenet_std

    def _extract_features(self, x_11: torch.Tensor) -> list[torch.Tensor]:
        h = self._preprocess_unclamped(x_11)
        target_set = set(self.layer_indices)
        feats: list[torch.Tensor] = []
        for idx, layer in enumerate(self.slices):
            h = layer(h)
            if idx in target_set:
                feats.append(h)
        return feats

    def forward(self, sr_11: torch.Tensor, hr_11: torch.Tensor) -> torch.Tensor:
        # Disable autocast so ImageNet norm, VGG convs, and L1 distance run in FP32.
        with torch.amp.autocast(device_type=sr_11.device.type, enabled=False):
            sr_fp32 = sr_11.float()
            hr_fp32 = hr_11.float()
            with torch.no_grad():
                target_feats = self._extract_features(hr_fp32)
            pred_feats = self._extract_features(sr_fp32)
            total = sr_fp32.new_zeros((), dtype=torch.float32)
            for pred_f, target_f in zip(pred_feats, target_feats):
                total = total + self.layer_weight * F.l1_loss(pred_f, target_f, reduction="mean")
            return total
