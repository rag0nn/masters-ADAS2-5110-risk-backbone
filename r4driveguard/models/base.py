"""Thin base interface and registry for visual backbones."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import torch
import torch.nn as nn


class VisualBackbone(nn.Module, ABC):
    """Common interface for all M1 visual encoders (MambaVision-T, ResNet-50, ViT-Small)."""

    feature_dim: int

    @abstractmethod
    def forward_features(self, images: torch.Tensor) -> torch.Tensor:
        """Return pooled visual feature tensor of shape ``(B, feature_dim)``."""

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.forward_features(images)


def build_visual_backbone(name: str, **kwargs: Any) -> VisualBackbone:
    """Instantiate a registered visual backbone by name."""
    key = name.lower()
    if key == "mambavision_t":
        from r4driveguard.models.mambavision import MambaVisionBackbone

        return MambaVisionBackbone(**kwargs)
    if key == "resnet50":
        from r4driveguard.models.resnet import ResNet50Backbone

        return ResNet50Backbone(**kwargs)
    if key == "vit_small":
        from r4driveguard.models.vit import ViTSmallBackbone

        return ViTSmallBackbone(**kwargs)
    raise ValueError(f"Unknown visual backbone: {name}")
