"""M2 Türkçe Qwen2.5-1.5B-Instruct LoRA eğitim CLI çalıştırıcısı (Colab Pro L4/A100)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from r4driveguard.config import load_config
from r4driveguard.training.train_m2_lora import train_m2_lora


def main() -> None:
    """YAML yapılandırmasını okuyup M2 LoRA eğitimini başlatır."""
    parser = argparse.ArgumentParser(description="M2 Qwen2.5-1.5B Türkçe LoRA eğitimi.")
    parser.add_argument("--config", type=Path, default=Path("configs/m2_llm.yaml"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--allow-local-debug", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    summary = train_m2_lora(
        cfg=cfg,
        seed=args.seed,
        output_dir=args.output_dir,
        allow_local_debug=args.allow_local_debug,
    )
    print(json.dumps({"best_val_loss": summary["best_val_loss"], "adapter_dir": summary["adapter_dir"]}, indent=2))


if __name__ == "__main__":
    main()
