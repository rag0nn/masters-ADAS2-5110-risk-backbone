"""Auxiliary sensor encoder (weather, timeofday, scene + MISSING token).

Produces both the auxiliary representation vector ``v_aux`` and standalone
``aux_only_logits`` for joint multi-head training and dual-channel conflict detection.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from r4driveguard.constants import NUM_RISK_CLASSES
from r4driveguard.data.constants import (
    SCENE_TO_IDX,
    SCENE_VOCAB,
    TIMEOFDAY_TO_IDX,
    TIMEOFDAY_VOCAB,
    WEATHER_TO_IDX,
    WEATHER_VOCAB,
)
from r4driveguard.schemas import SensorContext


def encode_sensor_context(context: SensorContext) -> tuple[int, int, int]:
    """Map a ``SensorContext`` to integer vocabulary indices (0 = MISSING)."""
    w_idx = WEATHER_TO_IDX.get(context.weather, 0)
    t_idx = TIMEOFDAY_TO_IDX.get(context.timeofday, 0)
    s_idx = SCENE_TO_IDX.get(context.scene, 0)
    return w_idx, t_idx, s_idx


class ContextEncoder(nn.Module):
    """Categorical embedding + 2-layer MLP auxiliary encoder (~0.1M params)."""

    def __init__(
        self,
        embed_dim: int = 16,
        hidden_dim: int = 64,
        out_dim: int = 64,
        dropout: float = 0.10,
        num_classes: int = NUM_RISK_CLASSES,
    ) -> None:
        super().__init__()
        self.weather_emb = nn.Embedding(len(WEATHER_VOCAB), embed_dim)
        self.time_emb = nn.Embedding(len(TIMEOFDAY_VOCAB), embed_dim)
        self.scene_emb = nn.Embedding(len(SCENE_VOCAB), embed_dim)

        self.mlp = nn.Sequential(
            nn.Linear(embed_dim * 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )
        self.aux_head = nn.Linear(out_dim, num_classes)
        self.out_dim = out_dim

    def forward(
        self,
        weather_idx: torch.Tensor,
        timeofday_idx: torch.Tensor,
        scene_idx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(v_aux, aux_only_logits)``."""
        concat = torch.cat(
            [
                self.weather_emb(weather_idx),
                self.time_emb(timeofday_idx),
                self.scene_emb(scene_idx),
            ],
            dim=-1,
        )
        v_aux = self.mlp(concat)
        aux_logits = self.aux_head(v_aux)
        return v_aux, aux_logits
