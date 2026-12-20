"""PyTorch dummy-batch unit tests for M1 multimodal fusion and ViT dynamic resolution."""

from __future__ import annotations

import torch

from r4driveguard.models.context_encoder import ContextEncoder
from r4driveguard.models.mambavision import MambaVisionBackbone
from r4driveguard.models.multimodal_fusion import M1MultimodalNet, compute_joint_m1_loss
from r4driveguard.models.vit import ViTSmallBackbone


def test_m1_multimodal_forward_and_joint_loss_dummy_batch() -> None:
    backbone = MambaVisionBackbone(pretrained=False, use_dummy_fallback=True)
    ctx_enc = ContextEncoder()
    net = M1MultimodalNet(backbone, ctx_enc, modality_dropout_prob=0.40)
    net.train()

    imgs = torch.randn(4, 3, 224, 224)
    w = torch.tensor([1, 2, 4, 0])
    t = torch.tensor([1, 3, 3, 0])
    s = torch.tensor([2, 1, 2, 0])
    targets = torch.tensor([0, 1, 2, 1])

    out = net(imgs, w, t, s)
    assert out.fusion_logits.shape == (4, 3)
    assert out.camera_only_logits.shape == (4, 3)
    assert out.aux_only_logits.shape == (4, 3)

    losses = compute_joint_m1_loss(out, targets, lambda_vis=0.5, lambda_aux=0.3)
    assert torch.isfinite(losses["total"])
    losses["total"].backward()


def test_vit_small_supports_224_and_384_with_dynamic_img_size() -> None:
    vit = ViTSmallBackbone(pretrained=False, dynamic_img_size=True).eval()
    with torch.no_grad():
        f224 = vit(torch.randn(1, 3, 224, 224))
        f384 = vit(torch.randn(1, 3, 384, 384))
    assert f224.shape == (1, vit.feature_dim)
    assert f384.shape == (1, vit.feature_dim)
