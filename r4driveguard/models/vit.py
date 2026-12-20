"""ViT-Small visual baseline (~22M params) for YZM5120 comparisons.

Enforces ``dynamic_img_size=True`` so 224x224 -> 384x384 -> 512x512 resolution
scaling benchmarks run without positional-embedding crashes.
"""

from __future__ import annotations

import timm
import torch

from r4driveguard.models.base import VisualBackbone
from r4driveguard.models.constants import VIT_SMALL_TIMM_NAME


class ViTSmallBackbone(VisualBackbone):
    """timm ViT-Small feature extractor with dynamic_img_size=True."""

    def __init__(
        self,
        pretrained: bool = True,
        timm_name: str = VIT_SMALL_TIMM_NAME,
        dynamic_img_size: bool = True,
    ) -> None:
        super().__init__()
        self.encoder = timm.create_model(
            timm_name,
            pretrained=pretrained,
            num_classes=0,
            dynamic_img_size=dynamic_img_size,
        )
        self.feature_dim = int(self.encoder.num_features)

    def forward_features(self, images: torch.Tensor) -> torch.Tensor:
        return self.encoder(images)
