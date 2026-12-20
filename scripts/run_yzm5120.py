"""YZM5120 Vision Mamba vs. ResNet-50 vs. ViT-Small experiment runner.

Reads ``configs/m1_vision_baselines.yaml`` and writes raw metrics (clean/domain-shift,
severity 1-5 corruptions, ECE/NLL/AURC, 224/384/512 VRAM & Latency) to ``results/yzm5120/``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from r4driveguard.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Run YZM5120 Vision Mamba comparison experiments.")
    parser.add_argument("--config", type=Path, default=Path("configs/m1_vision_baselines.yaml"))
    parser.add_argument(
        "--experiment",
        choices=["domain_shift", "corruptions", "calibration", "resolution_scaling"],
        default="domain_shift",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    print(f"[YZM5120] Loaded config: {cfg['experiment']['name']}, experiment={args.experiment}")
    raise NotImplementedError(
        "YZM5120 runner skeleton ready. Execute after Faz 2 M1 visual baselines are trained on Colab."
    )


if __name__ == "__main__":
    main()
