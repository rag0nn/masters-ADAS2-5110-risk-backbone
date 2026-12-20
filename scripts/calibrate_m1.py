"""CLI entrypoint: calibrate M1 on validation set and export M1Output JSONL logs for M2."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from r4driveguard.config import load_config
from r4driveguard.models.base import build_visual_backbone
from r4driveguard.models.context_encoder import ContextEncoder
from r4driveguard.models.multimodal_fusion import M1MultimodalNet
from r4driveguard.models.safety_lock import SafetyLockConfig
from r4driveguard.training.calibrate_m1 import calibrate_m1_on_val, export_m1_outputs


def _load_m1_from_checkpoint(cfg: dict, ckpt_path: Path, device: torch.device) -> M1MultimodalNet:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model_cfg = cfg["model"]
    backbone_name = ckpt.get("backbone", model_cfg["visual_backbone"])
    vis = build_visual_backbone(backbone_name, pretrained=False)
    aux_cfg = model_cfg["aux_encoder"]
    fus_cfg = model_cfg["fusion"]
    ctx_enc = ContextEncoder(
        embed_dim=int(aux_cfg["embed_dim"]),
        hidden_dim=int(aux_cfg["hidden_dim"]),
        out_dim=int(aux_cfg["out_dim"]),
        dropout=float(aux_cfg["dropout"]),
    )
    net = M1MultimodalNet(
        visual_backbone=vis,
        context_encoder=ctx_enc,
        fusion_hidden_dim=int(fus_cfg["hidden_dim"]),
        fusion_dropout=float(fus_cfg["dropout"]),
        modality_dropout_prob=0.0,
    ).to(device)
    net.load_state_dict(ckpt["model_state_dict"])
    net.eval()
    return net


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate M1 on val and export M1Output logs.")
    parser.add_argument("--config", type=Path, default=Path("configs/m1_base.yaml"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("data/m1_outputs"))
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _load_m1_from_checkpoint(cfg, args.checkpoint, device)

    manifest_dir = Path(cfg["data"]["manifest_dir"])
    base_lock = SafetyLockConfig.from_dict(cfg["safety_lock"])
    image_size = int(cfg["data"]["image_size"])
    batch_size = int(cfg["training"]["batch_size"])

    cal_info = calibrate_m1_on_val(
        model=model,
        val_manifest=manifest_dir / "bdd100k_val.jsonl",
        base_lock_cfg=base_lock,
        image_size=image_size,
        batch_size=batch_size,
        device=device,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "calibration.json").write_text(
        json.dumps(cal_info, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    cal_lock = SafetyLockConfig.from_dict(cal_info["calibrated_safety_lock"])
    for split_name, fname in (
        ("train", "bdd100k_train.jsonl"),
        ("val", "bdd100k_val.jsonl"),
        ("test", "bdd100k_test.jsonl"),
        ("adverse_test", "adverse_test.jsonl"),
    ):
        src = manifest_dir / fname
        if not src.exists():
            continue
        count = export_m1_outputs(
            model=model,
            manifest_path=src,
            output_jsonl=args.output_dir / f"m1_outputs_{split_name}.jsonl",
            lock_cfg=cal_lock,
            temperature_fusion=cal_info["temperature_fusion"],
            temperature_camera=cal_info["temperature_camera"],
            image_size=image_size,
            batch_size=batch_size,
            device=device,
        )
        print(f"[OK] Exported {count} M1Output records for {split_name}.")


if __name__ == "__main__":
    main()
