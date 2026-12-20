"""M1 training engine (Google Colab Pro L4/A100).

Supports:
- ``multimodal``: Joint Multi-Head Concat + Modality Dropout (40%)
- ``multimodal_no_dropout``: Simple reference baseline without Modality Dropout
- ``camera_only``: Unimodal visual baseline (MambaVision-T, ResNet-50, or ViT-Small)
- ``aux_only``: Unimodal auxiliary sensor MLP baseline

Writes ONLY raw JSON metrics & checkpoints; never plots directly.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from r4driveguard.constants import NUM_RISK_CLASSES, RISK_CLASSES, RISK_CLASS_TO_IDX
from r4driveguard.data.dataset import DrivingMultimodalDataset
from r4driveguard.models.base import build_visual_backbone
from r4driveguard.models.context_encoder import ContextEncoder
from r4driveguard.models.multimodal_fusion import M1MultimodalNet, compute_joint_m1_loss
from r4driveguard.tools.metrics import compute_classification_metrics, compute_ece, compute_nll


def seed_everything(seed: int) -> None:
    """Fix Python, NumPy, and PyTorch RNG seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_class_weights_from_dataset(dataset: DrivingMultimodalDataset) -> torch.Tensor:
    """Compute inverse-frequency balanced class weights strictly from the training split."""
    counts = Counter(RISK_CLASS_TO_IDX[r["risk_class"]] for r in dataset.records)
    total = sum(counts.values())
    weights = [
        total / (NUM_RISK_CLASSES * max(counts.get(i, 1), 1))
        for i in range(NUM_RISK_CLASSES)
    ]
    return torch.tensor(weights, dtype=torch.float32)


class CameraOnlyNet(nn.Module):
    """Unimodal visual classifier for YZM5110 unimodal baseline & YZM5120 comparisons."""

    def __init__(self, backbone_name: str, pretrained: bool = True, **kwargs: Any) -> None:
        super().__init__()
        self.backbone = build_visual_backbone(backbone_name, pretrained=pretrained, **kwargs)
        self.head = nn.Linear(self.backbone.feature_dim, NUM_RISK_CLASSES)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(images))


@torch.no_grad()
def evaluate_m1_model(
    model: nn.Module,
    loader: DataLoader,
    mode: str,
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate an M1 model on a validation or test DataLoader."""
    model.eval()
    all_probs: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []

    for batch in loader:
        imgs = batch["image"].to(device, non_blocking=True)
        w = batch["weather_idx"].to(device, non_blocking=True)
        t = batch["timeofday_idx"].to(device, non_blocking=True)
        s = batch["scene_idx"].to(device, non_blocking=True)
        y = batch["target"]

        if mode in {"multimodal", "multimodal_no_dropout"}:
            out = model(imgs, w, t, s)
            logits = out.fusion_logits
        elif mode == "camera_only":
            logits = model(imgs)
        elif mode == "aux_only":
            _, logits = model(w, t, s)
        else:
            raise ValueError(f"Unsupported mode: {mode}")

        probs = F.softmax(logits, dim=-1).cpu().numpy()
        all_probs.append(probs)
        all_targets.append(y.numpy())

    probs_arr = np.concatenate(all_probs, axis=0)
    targets_arr = np.concatenate(all_targets, axis=0)
    preds_arr = np.argmax(probs_arr, axis=0 if probs_arr.ndim == 1 else 1)

    metrics = compute_classification_metrics(targets_arr, preds_arr)
    metrics["ece"] = compute_ece(probs_arr, targets_arr)
    metrics["nll"] = compute_nll(probs_arr, targets_arr)
    return metrics


def train_m1(
    cfg: dict[str, Any],
    mode: str = "multimodal",
    backbone_name: str | None = None,
    seed: int = 42,
    output_dir: Path | None = None,
    allow_local_debug: bool = False,
) -> dict[str, Any]:
    """Run full M1 training loop from YAML config and save best checkpoint + JSON history."""
    if torch.cuda.is_available() and not allow_local_debug:
        total_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if total_gb < 8.0:
            raise RuntimeError(
                f"Detected {total_gb:.1f} GB GPU. Full M1 training is reserved for Google Colab "
                "Pro (L4/A100). Pass --allow-local-debug only for tiny 1-epoch sanity checks."
            )

    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_cfg = cfg["data"]
    train_cfg = cfg["training"]
    manifest_dir = Path(data_cfg["manifest_dir"])
    image_size = int(data_cfg.get("image_size", 224))

    train_ds = DrivingMultimodalDataset(
        manifest_dir / "bdd100k_train.jsonl", image_size=image_size, is_train=True
    )
    val_ds = DrivingMultimodalDataset(
        manifest_dir / "bdd100k_val.jsonl", image_size=image_size, is_train=False
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=int(train_cfg["batch_size"]),
        shuffle=True,
        num_workers=int(data_cfg.get("num_workers", 2)),
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=int(train_cfg["batch_size"]),
        shuffle=False,
        num_workers=int(data_cfg.get("num_workers", 2)),
        pin_memory=torch.cuda.is_available(),
    )

    model_cfg = cfg.get("model", {})
    chosen_backbone = backbone_name or model_cfg.get("visual_backbone", "mambavision_t")
    pretrained = bool(model_cfg.get("pretrained", True))

    if mode in {"multimodal", "multimodal_no_dropout"}:
        vis = build_visual_backbone(chosen_backbone, pretrained=pretrained)
        aux_cfg = model_cfg.get("aux_encoder", {})
        fus_cfg = model_cfg.get("fusion", {})
        ctx_enc = ContextEncoder(
            embed_dim=int(aux_cfg.get("embed_dim", 16)),
            hidden_dim=int(aux_cfg.get("hidden_dim", 64)),
            out_dim=int(aux_cfg.get("out_dim", 64)),
            dropout=float(aux_cfg.get("dropout", 0.10)),
        )
        drop_prob = 0.0 if mode == "multimodal_no_dropout" else float(
            fus_cfg.get("modality_dropout_prob", 0.40)
        )
        model: nn.Module = M1MultimodalNet(
            visual_backbone=vis,
            context_encoder=ctx_enc,
            fusion_hidden_dim=int(fus_cfg.get("hidden_dim", 256)),
            fusion_dropout=float(fus_cfg.get("dropout", 0.20)),
            modality_dropout_prob=drop_prob,
            partial_dropout_prob=float(fus_cfg.get("partial_dropout_prob", 0.50)),
        ).to(device)
    elif mode == "camera_only":
        kwargs: dict[str, Any] = {}
        if chosen_backbone == "vit_small":
            kwargs["dynamic_img_size"] = True
        model = CameraOnlyNet(chosen_backbone, pretrained=pretrained, **kwargs).to(device)
    elif mode == "aux_only":
        aux_cfg = model_cfg.get("aux_encoder", {})
        model = ContextEncoder(
            embed_dim=int(aux_cfg.get("embed_dim", 16)),
            hidden_dim=int(aux_cfg.get("hidden_dim", 64)),
            out_dim=int(aux_cfg.get("out_dim", 64)),
            dropout=float(aux_cfg.get("dropout", 0.10)),
        ).to(device)
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    class_weights = (
        compute_class_weights_from_dataset(train_ds).to(device)
        if train_cfg.get("use_class_weights", True)
        else None
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg["lr"]),
        weight_decay=float(train_cfg.get("weight_decay", 1e-2)),
    )
    epochs = int(train_cfg["epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())

    loss_w = train_cfg.get("loss_weights", {})
    lambda_vis = float(loss_w.get("lambda_vis", 0.5))
    lambda_aux = float(loss_w.get("lambda_aux", 0.3))

    run_dir = (output_dir or Path(cfg["experiment"]["output_dir"])) / f"{mode}_{chosen_backbone}_seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)

    best_val_f1 = -1.0
    history: list[dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        steps = 0

        pbar = tqdm(
            train_loader,
            desc=f"[{mode}/{chosen_backbone}/s{seed}] Ep {epoch:02d}/{epochs:02d}",
            leave=False,
        )
        for batch in pbar:
            imgs = batch["image"].to(device, non_blocking=True)
            w = batch["weather_idx"].to(device, non_blocking=True)
            t = batch["timeofday_idx"].to(device, non_blocking=True)
            s = batch["scene_idx"].to(device, non_blocking=True)
            y = batch["target"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                if mode in {"multimodal", "multimodal_no_dropout"}:
                    out = model(imgs, w, t, s)
                    loss = compute_joint_m1_loss(
                        out,
                        y,
                        lambda_vis=lambda_vis,
                        lambda_aux=lambda_aux,
                        class_weights=class_weights,
                    )["total"]
                elif mode == "camera_only":
                    logits = model(imgs)
                    loss = F.cross_entropy(logits, y, weight=class_weights)
                else:
                    _, logits = model(w, t, s)
                    loss = F.cross_entropy(logits, y, weight=class_weights)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += float(loss.item())
            steps += 1
            pbar.set_postfix(loss=f"{running_loss / steps:.4f}")

        scheduler.step()
        val_metrics = evaluate_m1_model(model, val_loader, mode=mode, device=device)
        epoch_record = {
            "epoch": epoch,
            "train_loss": round(running_loss / max(steps, 1), 5),
            "val": val_metrics,
        }
        history.append(epoch_record)

        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "mode": mode,
                    "backbone": chosen_backbone,
                    "seed": seed,
                    "best_val_macro_f1": best_val_f1,
                    "risk_classes": RISK_CLASSES,
                },
                run_dir / "best.pt",
            )

    summary = {
        "mode": mode,
        "backbone": chosen_backbone,
        "seed": seed,
        "best_val_macro_f1": round(best_val_f1, 4),
        "history": history,
    }
    (run_dir / "train_history.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary
