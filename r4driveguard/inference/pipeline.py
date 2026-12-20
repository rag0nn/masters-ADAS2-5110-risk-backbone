"""M1 -> M2 Tek Yönlü Güvenlik Kaskadı uçtan uca çıkarım boru hattı.

Lokal RTX 3050 (4 GB VRAM) üzerinde `< 3 GB` Peak VRAM hedefiyle çalışacak şekilde
tasarlanmıştır: M1 (`MambaVision-T + Aux MLP`) refleks kilidini milisaniyeler içinde
uygular, ardından M2 (`Qwen2.5-1.5B` 4-bit NF4 + LoRA) bağlamsal Türkçe JSON kararı
üretir ve Post-LLM Safety Clamp ile kararın yumuşatılmasını engeller.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from r4driveguard.config import load_config
from r4driveguard.data.corruptions import (
    apply_camera_corruption,
    corrupt_sensor_context,
    simulate_temporal_window,
)
from r4driveguard.data.dataset import build_image_transform
from r4driveguard.data.m2_dataset import derive_deterministic_m2_target
from r4driveguard.evaluation.eval_yzm5110 import load_trained_m1_model
from r4driveguard.models.context_encoder import encode_sensor_context
from r4driveguard.models.llm_advisor import M2LLMAdvisor, apply_post_llm_safety_clamp
from r4driveguard.models.multimodal_fusion import M1MultimodalNet
from r4driveguard.models.safety_lock import M1SafetyLock, SafetyLockConfig
from r4driveguard.schemas import M2Input, M2Output, SensorContext, VehicleDriverProfile
from r4driveguard.tools.profiling import get_peak_vram_mb, reset_peak_vram
from r4driveguard.training.calibrate_m1 import apply_temperature


class DriveGuardPipeline:
    """M1 algı + sert emniyet kilidi ve M2 Türkçe LLM'i birleştiren çıkarım sınıfı."""

    def __init__(
        self,
        m1_config_path: Path,
        m1_checkpoint_path: Path | None = None,
        calibration_path: Path | None = None,
        m2_config_path: Path | None = None,
        lora_adapter_path: Path | None = None,
        load_llm: bool = True,
        quantization: str = "nf4",
    ) -> None:
        self.m1_cfg = load_config(m1_config_path)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.image_size = int(self.m1_cfg["data"]["image_size"])
        self.transform = build_image_transform(image_size=self.image_size, is_train=False)

        cal = (
            json.loads(calibration_path.read_text(encoding="utf-8"))
            if calibration_path and calibration_path.exists()
            else {}
        )
        self.temp_fusion = float(cal.get("temperature_fusion", 1.0))
        self.temp_camera = float(cal.get("temperature_camera", 1.0))
        self.safety_lock = M1SafetyLock(
            SafetyLockConfig.from_dict(cal.get("calibrated_safety_lock", self.m1_cfg["safety_lock"]))
        )

        self.m1_model: M1MultimodalNet | None = None
        if m1_checkpoint_path and m1_checkpoint_path.exists():
            loaded, _ = load_trained_m1_model(self.m1_cfg, m1_checkpoint_path, self.device)
            assert isinstance(loaded, M1MultimodalNet)
            self.m1_model = loaded

        self.m2_advisor: M2LLMAdvisor | None = None
        if load_llm:
            m2_cfg = load_config(m2_config_path) if m2_config_path and m2_config_path.exists() else {}
            model_id = str(m2_cfg.get("model", {}).get("base_model_id", "Qwen/Qwen2.5-1.5B-Instruct"))
            max_new = int(m2_cfg.get("decoding", {}).get("max_new_tokens", 160))
            self.m2_advisor = M2LLMAdvisor(
                model_id=model_id,
                quantization=quantization,
                prompt_mode="rubric",
                lora_adapter_path=str(lora_adapter_path) if lora_adapter_path else None,
                enforce_post_llm_clamp=True,
                max_new_tokens=max_new,
            )
            self.m2_advisor.load()

    @torch.no_grad()
    def _run_m1_forward(
        self,
        image_rgb: np.ndarray,
        sensor_context: SensorContext,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """M1 modelini tek kare üzerinde çalıştırıp kalibre olasılıkları ve gecikmeyi döndürür."""
        t0 = time.perf_counter()
        if self.m1_model is None:
            # Ağırlık verilmeden arayüz testi yapılıyorsa deterministik örnek olasılıklar döner.
            return np.array([0.82, 0.14, 0.04]), np.array([0.80, 0.16, 0.04]), np.array([0.85, 0.12, 0.03]), 1.0

        img_t = self.transform(Image.fromarray(image_rgb)).unsqueeze(0).to(self.device)
        w_i, t_i, s_i = encode_sensor_context(sensor_context)
        w = torch.tensor([w_i], dtype=torch.long, device=self.device)
        t = torch.tensor([t_i], dtype=torch.long, device=self.device)
        s = torch.tensor([s_i], dtype=torch.long, device=self.device)

        out = self.m1_model(img_t, w, t, s)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        f_probs = apply_temperature(out.fusion_logits.cpu().numpy(), self.temp_fusion)[0]
        c_probs = apply_temperature(out.camera_only_logits.cpu().numpy(), self.temp_camera)[0]
        a_probs = F.softmax(out.aux_only_logits, dim=-1).cpu().numpy()[0]
        return f_probs, c_probs, a_probs, round(elapsed_ms, 2)

    def run_frame(
        self,
        image_rgb: np.ndarray,
        weather: str = "clear",
        timeofday: str = "daytime",
        scene: str = "highway",
        camera_corruption: str = "none",
        corruption_severity: int = 5,
        sensor_mode: str = "normal",
        temporal_mode: str = "stable",
        vehicle_type: str = "sedan",
        tire_condition: str = "standard",
        driver_mode: str = "normal",
        v2x_alert_text: str = "",
        use_llm: bool = True,
    ) -> dict[str, Any]:
        """Tek bir sürüş karesi için M1 -> M2 uçtan uca karar ve donanım telemetrisi üretir."""
        reset_peak_vram()
        proc_img = image_rgb.astype(np.uint8).copy()
        if camera_corruption != "none":
            proc_img = apply_camera_corruption(
                proc_img, corruption_type=camera_corruption, severity=corruption_severity
            )

        ctx = SensorContext(weather=weather, timeofday=timeofday, scene=scene)
        if sensor_mode != "normal":
            ctx = corrupt_sensor_context(ctx, mode=sensor_mode)

        f_probs, c_probs, a_probs, m1_ms = self._run_m1_forward(proc_img, ctx)
        expected_risk = float(0.5 * f_probs[1] + 1.0 * f_probs[2])
        frames, delta, flicker = simulate_temporal_window(expected_risk, mode=temporal_mode)

        m1_out = self.safety_lock.build_m1_output(
            sample_id="live_frame",
            image_rgb=proc_img,
            fusion_probs=f_probs,
            camera_only_probs=c_probs,
            aux_only_probs=a_probs,
            sensor_context=ctx,
            temporal_window=frames,
            risk_delta=delta,
            flicker_flag=flicker,
        )

        m2_in = M2Input(
            m1_output=m1_out,
            sensor_context=ctx,
            vehicle_profile=VehicleDriverProfile(
                vehicle_type=vehicle_type,  # type: ignore[arg-type]
                tire_condition=tire_condition,  # type: ignore[arg-type]
                driver_mode=driver_mode,  # type: ignore[arg-type]
            ),
            v2x_alert_text=v2x_alert_text,
        )

        if use_llm and self.m2_advisor is not None:
            llm_res = self.m2_advisor.predict(m2_in)
            final_m2: M2Output = llm_res["final_output"]
            m2_latency_s = float(llm_res["latency_sec"])
            m2_tps = float(llm_res["tokens_per_sec"])
            json_valid = bool(llm_res["json_valid"])
        else:
            t0 = time.perf_counter()
            policy_out = derive_deterministic_m2_target(m2_in)
            final_m2 = apply_post_llm_safety_clamp(m2_in, policy_out)
            m2_latency_s = round(time.perf_counter() - t0, 4)
            m2_tps = 0.0
            json_valid = True

        return {
            "processed_image": proc_img,
            "m1_output": m1_out.model_dump(),
            "m2_output": final_m2.model_dump(),
            "telemetry": {
                "m1_latency_ms": m1_ms,
                "m2_latency_sec": m2_latency_s,
                "m2_tokens_per_sec": m2_tps,
                "m2_json_valid": json_valid,
                "peak_vram_mb": get_peak_vram_mb(),
            },
        }
