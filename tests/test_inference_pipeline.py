"""Uçtan uca M1 -> M2 çıkarım boru hattı (DriveGuardPipeline) birim testleri."""

from __future__ import annotations

import numpy as np

from r4driveguard.constants import CONFIGS_DIR
from r4driveguard.inference.pipeline import DriveGuardPipeline


def test_driveguard_pipeline_clean_v2x_and_corrupted_scenarios() -> None:
    """Temiz Yeşil, V2X Sarı ve Bozuk Kamera Kırmızı senaryolarını doğrular."""
    pipe = DriveGuardPipeline(
        m1_config_path=CONFIGS_DIR / "m1_base.yaml",
        m1_checkpoint_path=None,
        load_llm=False,
    )
    rng = np.random.default_rng(42)
    clean_img = rng.integers(120, 230, size=(224, 224, 3), dtype=np.uint8)

    # 1. Temiz senaryo -> KEEP_ACTIVE
    res_green = pipe.run_frame(clean_img, use_llm=False)
    assert res_green["m2_output"]["steering_state"] == "KEEP_ACTIVE"

    # 2. V2X + ağır vasıta yükseltme -> CAUTION_HANDS_ON
    res_yellow = pipe.run_frame(
        clean_img,
        vehicle_type="heavy_truck",
        v2x_alert_text="300m ileride yol çalışması ve şerit daralması bildirildi.",
        use_llm=False,
    )
    assert res_yellow["m2_output"]["steering_state"] == "CAUTION_HANDS_ON"

    # 3. Bozuk kamera (black_frame) -> HARD_DISENGAGE + DISENGAGE_TAKEOVER
    res_red = pipe.run_frame(
        clean_img, camera_corruption="black_frame", corruption_severity=5, use_llm=False
    )
    assert res_red["m1_output"]["m1_gate_status"] == "HARD_DISENGAGE"
    assert res_red["m2_output"]["steering_state"] == "DISENGAGE_TAKEOVER"
