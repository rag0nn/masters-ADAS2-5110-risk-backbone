"""YZM5110 6'lı M1 değerlendirme ve stres testi CLI çalıştırıcısı.

Kullanım (Colab veya lokal):
    python scripts/run_yzm5110.py \
      --m1-config configs/m1_base.yaml \
      --results-dir results/yzm5110 \
      --calibration data/m1_outputs/calibration.json \
      --seed 42
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from r4driveguard.config import load_config
from r4driveguard.data.dataset import DrivingMultimodalDataset
from r4driveguard.evaluation.eval_yzm5110 import (
    evaluate_camera_corruption_failsafe,
    evaluate_sensor_conflict_detection,
    extract_top_failure_cases,
    load_trained_m1_model,
    predict_manifest_logits,
    save_json_report,
    summarize_predictions,
)
from r4driveguard.models.multimodal_fusion import M1MultimodalNet
from r4driveguard.models.safety_lock import SafetyLockConfig


def _run_clean_and_domain_shift(
    cfg: dict[str, Any],
    results_dir: Path,
    seed: int,
    temp_fusion: float,
    device: torch.device,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """4 M1 modelini BDD100K-Test (temiz), DAWN (domain shift) ve MISSING sensörde değerlendirir."""
    manifest_dir = Path(cfg["data"]["manifest_dir"])
    test_manifest = manifest_dir / "bdd100k_test.jsonl"
    adverse_manifest = manifest_dir / "adverse_test.jsonl"
    image_size = int(cfg["data"]["image_size"])
    batch_size = int(cfg["training"]["batch_size"])
    backbone = str(cfg["model"]["visual_backbone"])

    table: dict[str, Any] = {}
    failures: list[dict[str, Any]] = []

    for mode in ("aux_only", "camera_only", "multimodal_no_dropout", "multimodal"):
        ckpt = results_dir / f"{mode}_{backbone}_seed{seed}" / "best.pt"
        if not ckpt.exists():
            print(f"[ATLA] Checkpoint bulunamadı: {ckpt}")
            continue

        model, loaded_mode = load_trained_m1_model(cfg, ckpt, device)
        temp = temp_fusion if mode == "multimodal" else 1.0
        entry: dict[str, Any] = {}

        # 1. Temiz BDD100K-Test
        ds_clean = DrivingMultimodalDataset(test_manifest, image_size=image_size, is_train=False)
        out_clean = predict_manifest_logits(model, loaded_mode, ds_clean, batch_size, device, f"{mode}:clean")
        entry["bdd100k_test_clean"] = summarize_predictions(out_clean["fusion_logits"], out_clean["targets"], temp)

        # 2. Yardımcı sensör tamamen silindiğinde (ALL_MISSING — Modality Dropout ablasyonu!)
        ds_missing = DrivingMultimodalDataset(
            test_manifest, image_size=image_size, is_train=False, sensor_corruption="all_missing"
        )
        out_miss = predict_manifest_logits(model, loaded_mode, ds_missing, batch_size, device, f"{mode}:missing")
        entry["bdd100k_test_all_missing_aux"] = summarize_predictions(
            out_miss["fusion_logits"], out_miss["targets"], temp
        )

        # 3. DAWN / ACDC alan dışı (zero-shot domain shift)
        if adverse_manifest.exists() and adverse_manifest.stat().st_size > 0:
            ds_adv = DrivingMultimodalDataset(adverse_manifest, image_size=image_size, is_train=False)
            out_adv = predict_manifest_logits(model, loaded_mode, ds_adv, batch_size, device, f"{mode}:adverse")
            entry["adverse_domain_shift"] = summarize_predictions(
                out_adv["fusion_logits"], out_adv["targets"], temp
            )

        if mode == "multimodal":
            failures = extract_top_failure_cases(
                test_manifest, out_clean["fusion_logits"], out_clean["targets"], temperature=temp, top_k=12
            )
        table[mode] = entry

    return table, failures


def main() -> None:
    """YZM5110 M1 değerlendirme paketini çalıştırır ve JSON raporunu kaydeder."""
    parser = argparse.ArgumentParser(description="YZM5110 6'lı M1 değerlendirme ve stres testi.")
    parser.add_argument("--m1-config", type=Path, default=Path("configs/m1_base.yaml"))
    parser.add_argument("--results-dir", type=Path, default=Path("results/yzm5110"))
    parser.add_argument("--calibration", type=Path, default=Path("data/m1_outputs/calibration.json"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = load_config(args.m1_config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cal = json.loads(args.calibration.read_text(encoding="utf-8")) if args.calibration.exists() else {}
    temp_fusion = float(cal.get("temperature_fusion", 1.0))
    temp_camera = float(cal.get("temperature_camera", 1.0))
    lock_cfg = SafetyLockConfig.from_dict(cal.get("calibrated_safety_lock", cfg["safety_lock"]))

    model_table, failure_cases = _run_clean_and_domain_shift(
        cfg, args.results_dir, args.seed, temp_fusion, device
    )

    # Stres testleri (ana multimodal model üzerinde kamera bozulması + sensör çelişkisi)
    backbone = str(cfg["model"]["visual_backbone"])
    mm_ckpt = args.results_dir / f"multimodal_{backbone}_seed{args.seed}" / "best.pt"
    stress_results: dict[str, Any] = {}

    if mm_ckpt.exists():
        mm_model, _ = load_trained_m1_model(cfg, mm_ckpt, device)
        assert isinstance(mm_model, M1MultimodalNet)
        test_manifest = Path(cfg["data"]["manifest_dir"]) / "bdd100k_test.jsonl"
        image_size = int(cfg["data"]["image_size"])
        batch_size = int(cfg["training"]["batch_size"])

        stress_results["camera_corruptions"] = {}
        for ctype in ("black_frame", "motion_blur", "fog", "low_light", "occlusion"):
            stress_results["camera_corruptions"][ctype] = evaluate_camera_corruption_failsafe(
                model=mm_model,
                manifest_path=test_manifest,
                lock_cfg=lock_cfg,
                corruption_type=ctype,
                severity=5,
                temperature_fusion=temp_fusion,
                temperature_camera=temp_camera,
                image_size=image_size,
                batch_size=batch_size,
                device=device,
            )

        stress_results["sensor_conflict"] = evaluate_sensor_conflict_detection(
            model=mm_model,
            manifest_path=test_manifest,
            lock_cfg=lock_cfg,
            temperature_fusion=temp_fusion,
            temperature_camera=temp_camera,
            image_size=image_size,
            batch_size=batch_size,
            device=device,
        )

    summary = {
        "seed": args.seed,
        "calibration": cal,
        "models_evaluation": model_table,
        "stress_tests": stress_results,
    }
    save_json_report(summary, args.results_dir / f"yzm5110_m1_summary_seed{args.seed}.json")
    save_json_report({"failure_cases": failure_cases}, args.results_dir / f"failure_cases_seed{args.seed}.json")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
