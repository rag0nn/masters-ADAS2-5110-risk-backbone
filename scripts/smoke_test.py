"""End-to-end M1 -> M2 smoke test (safe for local RTX 3050 & Google Colab).

Default mode runs a fast offline dummy-batch check of:
- YAML config loading
- M1SafetyLock (clean, corrupted camera, dual-channel conflict)
- Deterministic M2 policy & Post-LLM Safety Clamp
- Optional PyTorch M1MultimodalNet forward + joint loss (if torch is installed)

Pass ``--with-mambavision`` and/or ``--with-qwen-nf4`` to verify real HuggingFace
model forward passes and Peak VRAM (< 3 GB target on RTX 3050).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from r4driveguard.config import load_config
from r4driveguard.data.corruptions import apply_camera_corruption, simulate_temporal_window
from r4driveguard.data.m2_dataset import derive_deterministic_m2_target
from r4driveguard.models.llm_advisor import (
    M2LLMAdvisor,
    apply_post_llm_safety_clamp,
    build_m2_messages,
)
from r4driveguard.models.safety_lock import M1SafetyLock, SafetyLockConfig
from r4driveguard.schemas import M2Input, M2Output, SensorContext, VehicleDriverProfile
from r4driveguard.tools.profiling import get_peak_vram_mb, reset_peak_vram


def run_core_smoke_test(config_path: Path) -> None:
    cfg = load_config(config_path)
    lock = M1SafetyLock(SafetyLockConfig.from_dict(cfg["safety_lock"]))

    # Synthetic textured daytime frame (high Laplacian variance, bright).
    rng = np.random.default_rng(42)
    clean_img = rng.integers(100, 220, size=(224, 224, 3), dtype=np.uint8)
    corrupted_img = apply_camera_corruption(clean_img, "black_frame", severity=5)

    ctx_clean = SensorContext(weather="clear", timeofday="daytime", scene="highway")
    frames, delta, flicker = simulate_temporal_window(0.20, mode="stable")

    m1_clean = lock.build_m1_output(
        sample_id="smoke_clean_001",
        image_rgb=clean_img,
        fusion_probs=np.array([0.82, 0.14, 0.04]),
        camera_only_probs=np.array([0.80, 0.16, 0.04]),
        aux_only_probs=np.array([0.85, 0.12, 0.03]),
        sensor_context=ctx_clean,
        temporal_window=frames,
        risk_delta=delta,
        flicker_flag=flicker,
    )
    assert m1_clean.m1_gate_status == "PASS", f"Expected PASS, got {m1_clean.m1_gate_status}"

    m1_corrupted = lock.build_m1_output(
        sample_id="smoke_corrupted_002",
        image_rgb=corrupted_img,
        fusion_probs=np.array([0.70, 0.20, 0.10]),
        camera_only_probs=np.array([0.70, 0.20, 0.10]),
        aux_only_probs=np.array([0.80, 0.15, 0.05]),
        sensor_context=ctx_clean,
    )
    assert m1_corrupted.m1_gate_status == "HARD_DISENGAGE"

    # Verify Post-LLM Safety Clamp prevents softening HARD_DISENGAGE.
    m2_in_hard = M2Input(
        m1_output=m1_corrupted,
        sensor_context=ctx_clean,
        vehicle_profile=VehicleDriverProfile(),
        v2x_alert_text="",
    )
    bad_llm_output = M2Output(
        steering_state="KEEP_ACTIVE",
        escalated_by_context=False,
        primary_factors=["wrong_llm_decision"],
        driver_alert="Yol temiz, devam.",
        reason="Model yanıldı.",
    )
    clamped = apply_post_llm_safety_clamp(m2_in_hard, bad_llm_output)
    assert clamped.steering_state == "DISENGAGE_TAKEOVER"

    # Verify Turkish prompt & deterministic policy target.
    m2_in_v2x = M2Input(
        m1_output=m1_clean,
        sensor_context=ctx_clean,
        vehicle_profile=VehicleDriverProfile(vehicle_type="heavy_truck"),
        v2x_alert_text="300m ileride yol çalışması ve şerit daralması bildirildi.",
    )
    target = derive_deterministic_m2_target(m2_in_v2x)
    assert target.steering_state == "CAUTION_HANDS_ON"
    msgs = build_m2_messages(m2_in_v2x, prompt_mode="rubric")
    assert len(msgs) == 2

    print("[OK] Core M1 Safety Lock + M2 Schema/Policy/Clamp smoke test passed.")


def run_torch_dummy_smoke_test() -> None:
    import torch

    from r4driveguard.models.context_encoder import ContextEncoder
    from r4driveguard.models.mambavision import MambaVisionBackbone
    from r4driveguard.models.multimodal_fusion import M1MultimodalNet, compute_joint_m1_loss

    device = "cuda" if torch.cuda.is_available() else "cpu"
    backbone = MambaVisionBackbone(pretrained=False, use_dummy_fallback=True)
    ctx_enc = ContextEncoder()
    net = M1MultimodalNet(backbone, ctx_enc).to(device)
    net.train()

    imgs = torch.randn(2, 3, 224, 224, device=device)
    w = torch.tensor([1, 4], device=device)
    t = torch.tensor([1, 3], device=device)
    s = torch.tensor([2, 1], device=device)
    y = torch.tensor([0, 2], device=device)

    out = net(imgs, w, t, s)
    losses = compute_joint_m1_loss(out, y)
    losses["total"].backward()
    print(f"[OK] PyTorch M1MultimodalNet dummy-batch forward+backward passed on {device}.")


def run_hf_smoke_tests(with_mambavision: bool, with_qwen_nf4: bool) -> None:
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if with_mambavision:
        from r4driveguard.models.mambavision import MambaVisionBackbone

        reset_peak_vram()
        backbone = MambaVisionBackbone(pretrained=True).to(device).eval()
        with torch.no_grad():
            feats = backbone(torch.randn(1, 3, 224, 224, device=device))
        print(
            f"[OK] MambaVision-T HF forward passed: shape={tuple(feats.shape)}, "
            f"peak_vram_mb={get_peak_vram_mb()}"
        )

    if with_qwen_nf4:
        reset_peak_vram()
        advisor = M2LLMAdvisor(quantization="nf4", prompt_mode="rubric", max_new_tokens=96)
        advisor.load()
        lock = M1SafetyLock()
        img = np.full((224, 224, 3), 140, dtype=np.uint8)
        m1_out = lock.build_m1_output(
            sample_id="qwen_smoke",
            image_rgb=img,
            fusion_probs=np.array([0.8, 0.15, 0.05]),
            camera_only_probs=np.array([0.8, 0.15, 0.05]),
            aux_only_probs=np.array([0.8, 0.15, 0.05]),
            sensor_context=SensorContext(weather="clear", timeofday="daytime", scene="highway"),
        )
        m2_in = M2Input(
            m1_output=m1_out,
            sensor_context=SensorContext(weather="clear", timeofday="daytime", scene="highway"),
            v2x_alert_text="300m ileride yol çalışması ve şerit daralması bildirildi.",
        )
        res = advisor.predict(m2_in)
        print(
            f"[OK] Qwen2.5-1.5B NF4 passed: json_valid={res['json_valid']}, "
            f"latency_sec={res['latency_sec']}, tok/s={res['tokens_per_sec']}, "
            f"peak_vram_mb={get_peak_vram_mb()}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="DriveGuard M1 -> M2 smoke test")
    parser.add_argument("--config", type=Path, default=Path("configs/m1_base.yaml"))
    parser.add_argument("--skip-torch", action="store_true")
    parser.add_argument("--with-mambavision", action="store_true")
    parser.add_argument("--with-qwen-nf4", action="store_true")
    args = parser.parse_args()

    run_core_smoke_test(args.config)
    if not args.skip_torch:
        try:
            run_torch_dummy_smoke_test()
        except ImportError:
            print("[SKIP] PyTorch not installed in this environment; skipped tensor smoke test.")

    if args.with_mambavision or args.with_qwen_nf4:
        run_hf_smoke_tests(args.with_mambavision, args.with_qwen_nf4)


if __name__ == "__main__":
    main()
