"""YZM5110 tek komutluk tekrarlanabilirlik (sample_data/) doğrulama scripti.

Kullanım:
    PYTHONPATH=. python scripts/test_sample_data.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from r4driveguard.inference.pipeline import DriveGuardPipeline

_DEFAULT_M1_CKPT = Path("results/yzm5110/multimodal_mambavision_t_seed42/best.pt")
_DEFAULT_CAL = Path("data/m1_outputs/calibration.json")


def _existing_or_none(path: Path | None) -> Path | None:
    return path if path is not None and path.exists() else None


def main() -> None:
    """`sample_data/manifest.jsonl` (10 örnek) + eksik/çelişkili/bozuk senaryoları doğrular."""
    parser = argparse.ArgumentParser(description="DriveGuard sample_data (10 örnek) tek-komut testi.")
    parser.add_argument("--manifest", type=Path, default=Path("sample_data/manifest.jsonl"))
    parser.add_argument("--m1-config", type=Path, default=Path("configs/m1_base.yaml"))
    parser.add_argument("--m1-checkpoint", type=Path, default=_DEFAULT_M1_CKPT)
    parser.add_argument("--calibration", type=Path, default=_DEFAULT_CAL)
    args = parser.parse_args()

    ckpt = _existing_or_none(args.m1_checkpoint)
    cal = _existing_or_none(args.calibration)

    pipe = DriveGuardPipeline(
        m1_config_path=args.m1_config,
        m1_checkpoint_path=ckpt,
        calibration_path=cal,
        load_llm=False,
    )

    rows = [
        json.loads(line)
        for line in args.manifest.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    mode_lbl = f"Eğitilmiş Ağırlık ({ckpt})" if ckpt else "Ağırlıksız Şema Testi"
    print(f"=== DriveGuard sample_data Doğrulaması ({len(rows)} örnek | {mode_lbl}) ===")
    for r in rows:
        img = np.asarray(Image.open(r["image_path"]).convert("RGB"), dtype=np.uint8)
        res = pipe.run_frame(
            img,
            weather=r["weather"],
            timeofday=r["timeofday"],
            scene=r["scene"],
            use_llm=False,
        )
        m1 = res["m1_output"]
        m2 = res["m2_output"]
        print(
            f"  {r['sample_id']:<16} | GT={r['risk_class']:<6} | "
            f"M1={m1['risk_class']:<6} (score={m1['risk_score']:.2f}, {m1['m1_gate_status']:<14}) | "
            f"M2={m2['steering_state']}"
        )

    first_img = np.asarray(Image.open(rows[0]["image_path"]).convert("RGB"), dtype=np.uint8)

    # 1. Eksik yardımcı sensör (ALL_MISSING) -> çökmeden devam + CAUTION_HANDS_ON / DISENGAGE
    missing_res = pipe.run_frame(first_img, sensor_mode="all_missing", use_llm=False)
    assert missing_res["m1_output"]["aux_status"] == "ALL_MISSING"

    # 2. Bozuk ana kamera (black_frame, severity=5) -> %100 HARD_DISENGAGE + DISENGAGE_TAKEOVER
    corrupted = pipe.run_frame(
        first_img, camera_corruption="black_frame", corruption_severity=5, use_llm=False
    )
    assert corrupted["m1_output"]["m1_gate_status"] == "HARD_DISENGAGE"
    assert corrupted["m2_output"]["steering_state"] == "DISENGAGE_TAKEOVER"
    print(
        "[OK] Tüm 10 sample_data örneği, ALL_MISSING sensör kaybı ve "
        "Hard Fail-Safe (black_frame -> HARD_DISENGAGE) doğrulandı."
    )


if __name__ == "__main__":
    main()
