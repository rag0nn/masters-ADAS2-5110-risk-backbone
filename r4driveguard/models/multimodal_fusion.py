"""M1 Joint Multi-Head Multimodal Fusion with Modality Dropout (40%).

Architecture:
- Visual backbone -> v_img -> standalone ``camera_only_logits``
- ContextEncoder -> v_aux -> standalone ``aux_only_logits``
- Concat([v_img, v_aux]) -> Fusion MLP -> ``fusion_logits``
- During training, 40% of samples randomly replace part or all auxiliary indices with
  ``MISSING`` (index 0) for graceful degradation.
- Joint loss: ``L_total = L_fusion + lambda_vis * L_cam + lambda_aux * L_aux``.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from r4driveguard.constants import NUM_RISK_CLASSES
from r4driveguard.models.base import VisualBackbone
from r4driveguard.models.context_encoder import ContextEncoder


@dataclass
class M1ForwardOutput:
    """Raw logits returned by a single forward pass of ``M1MultimodalNet``."""

    fusion_logits: torch.Tensor
    camera_only_logits: torch.Tensor
    aux_only_logits: torch.Tensor


class M1MultimodalNet(nn.Module):
    """M1 Joint Multi-Head Concat + Modality Dropout network."""

    def __init__(
        self,
        visual_backbone: VisualBackbone,
        context_encoder: ContextEncoder,
        fusion_hidden_dim: int = 256,
        fusion_dropout: float = 0.20,
        modality_dropout_prob: float = 0.40,
        partial_dropout_prob: float = 0.50,
        num_classes: int = NUM_RISK_CLASSES,
    ) -> None:
        super().__init__()
        self.visual_backbone = visual_backbone
        self.context_encoder = context_encoder
        self.modality_dropout_prob = modality_dropout_prob
        self.partial_dropout_prob = partial_dropout_prob

        vis_dim = visual_backbone.feature_dim
        aux_dim = context_encoder.out_dim

        self.camera_head = nn.Linear(vis_dim, num_classes)
        self.fusion_mlp = nn.Sequential(
            nn.Linear(vis_dim + aux_dim, fusion_hidden_dim),
            nn.LayerNorm(fusion_hidden_dim),
            nn.GELU(),
            nn.Dropout(fusion_dropout),
            nn.Linear(fusion_hidden_dim, num_classes),
        )

    def _apply_modality_dropout(
        self,
        weather_idx: torch.Tensor,
        timeofday_idx: torch.Tensor,
        scene_idx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Randomly mask auxiliary sensor tokens to MISSING (0) during training."""
        if not self.training or self.modality_dropout_prob <= 0.0:
            return weather_idx, timeofday_idx, scene_idx

        batch_size = weather_idx.shape[0]
        device = weather_idx.device

        drop_sample = torch.rand(batch_size, device=device) < self.modality_dropout_prob
        if not drop_sample.any():
            return weather_idx, timeofday_idx, scene_idx

        w = weather_idx.clone()
        t = timeofday_idx.clone()
        s = scene_idx.clone()

        # Half of dropped samples lose ALL aux sensors; the rest lose a random subset.
        full_drop = drop_sample & (torch.rand(batch_size, device=device) >= self.partial_dropout_prob)
        partial_drop = drop_sample & (~full_drop)

        w[full_drop] = 0
        t[full_drop] = 0
        s[full_drop] = 0

        if partial_drop.any():
            mask_w = partial_drop & (torch.rand(batch_size, device=device) < 0.5)
            mask_t = partial_drop & (torch.rand(batch_size, device=device) < 0.5)
            mask_s = partial_drop & (torch.rand(batch_size, device=device) < 0.5)
            # Ensure at least one field is masked for partial_drop rows.
            none_masked = partial_drop & (~mask_w) & (~mask_t) & (~mask_s)
            mask_s = mask_s | none_masked
            w[mask_w] = 0
            t[mask_t] = 0
            s[mask_s] = 0

        return w, t, s

    def forward(
        self,
        images: torch.Tensor,
        weather_idx: torch.Tensor,
        timeofday_idx: torch.Tensor,
        scene_idx: torch.Tensor,
    ) -> M1ForwardOutput:
        w, t, s = self._apply_modality_dropout(weather_idx, timeofday_idx, scene_idx)
        v_img = self.visual_backbone(images)
        v_aux, aux_logits = self.context_encoder(w, t, s)

        cam_logits = self.camera_head(v_img)
        fusion_logits = self.fusion_mlp(torch.cat([v_img, v_aux], dim=-1))

        return M1ForwardOutput(
            fusion_logits=fusion_logits,
            camera_only_logits=cam_logits,
            aux_only_logits=aux_logits,
        )


def compute_joint_m1_loss(
    outputs: M1ForwardOutput,
    targets: torch.Tensor,
    lambda_vis: float = 0.5,
    lambda_aux: float = 0.3,
    class_weights: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Compute Joint Multi-Head Loss: L_total = L_fusion + lambda_vis*L_cam + lambda_aux*L_aux."""
    loss_fusion = F.cross_entropy(outputs.fusion_logits, targets, weight=class_weights)
    loss_cam = F.cross_entropy(outputs.camera_only_logits, targets, weight=class_weights)
    loss_aux = F.cross_entropy(outputs.aux_only_logits, targets, weight=class_weights)
    total = loss_fusion + lambda_vis * loss_cam + lambda_aux * loss_aux
    return {
        "total": total,
        "fusion": loss_fusion,
        "camera": loss_cam,
        "aux": loss_aux,
    }
