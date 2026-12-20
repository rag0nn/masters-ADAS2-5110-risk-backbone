"""CLI entrypoint for M1 training (designed for Google Colab Pro L4/A100)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from r4driveguard.config import load_config
from r4driveguard.training.train_m1 import train_m1


def main() -> None:
    parser = argparse.ArgumentParser(description="Train M1 DriveGuard model (Colab Pro L4/A100).")
    parser.add_argument("--config", type=Path, default=Path("configs/m1_base.yaml"))
    parser.add_argument(
        "--mode",
        choices=["multimodal", "multimodal_no_dropout", "camera_only", "aux_only"],
        default="multimodal",
    )
    parser.add_argument("--backbone", default=None, help="Override visual backbone name.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--allow-local-debug", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    summary = train_m1(
        cfg=cfg,
        mode=args.mode,
        backbone_name=args.backbone,
        seed=args.seed,
        output_dir=args.output_dir,
        allow_local_debug=args.allow_local_debug,
    )
    print(json.dumps({"best_val_macro_f1": summary["best_val_macro_f1"]}, indent=2))


if __name__ == "__main__":
    main()
