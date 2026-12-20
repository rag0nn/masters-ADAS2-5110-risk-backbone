"""ResNet-50 CNN visual baseline (~25M params) for YZM5120 comparisons."""

from __future__ import annotations

import timm
import torch

from r4driveguard.models.base import VisualBackbone
from r4driveguard.models.constants import RESNET50_TIMM_NAME


class ResNet50Backbone(VisualBackbone):
    """timm ResNet-50 feature extractor (num_classes=0)."""

    def __init__(self, pretrained: bool = True, timm_name: str = RESNET50_TIMM_NAME) -> None:
        super().__init__()
        self.encoder = timm.create_model(timm_name, pretrained=pretrained, num_classes=0)
        self.feature_dim = int(self.encoder.num_features)

    def forward_features(self, images: torch.Tensor) -> torch.Tensor:
        return self.encoder(images)
