"""Unit tests for M1 Safety Lock, Dual-Channel Conflict, M2 Policy, and Post-LLM Clamp."""

from __future__ import annotations

import numpy as np

from r4driveguard.data.corruptions import apply_camera_corruption
from r4driveguard.data.m2_dataset import derive_deterministic_m2_target
from r4driveguard.models.llm_advisor import (
    apply_post_llm_safety_clamp,
    build_m2_messages,
    parse_m2_json,
)
from r4driveguard.models.safety_lock import M1SafetyLock
from r4driveguard.schemas import M2Input, M2Output, SensorContext, VehicleDriverProfile
from r4driveguard.tools.metrics import compute_ece, compute_m2_safety_metrics


def _textured_day_frame() -> np.ndarray:
    rng = np.random.default_rng(123)
    return rng.integers(120, 235, size=(224, 224, 3), dtype=np.uint8)


def test_m1_hard_disengage_on_corrupted_camera_or_high_risk() -> None:
    lock = M1SafetyLock()
    ctx = SensorContext(weather="clear", timeofday="daytime", scene="highway")

    black = apply_camera_corruption(_textured_day_frame(), "black_frame", severity=5)
    m1_black = lock.build_m1_output(
        sample_id="s1",
        image_rgb=black,
        fusion_probs=np.array([0.85, 0.10, 0.05]),
        camera_only_probs=np.array([0.85, 0.10, 0.05]),
        aux_only_probs=np.array([0.85, 0.10, 0.05]),
        sensor_context=ctx,
    )
    assert m1_black.m1_gate_status == "HARD_DISENGAGE"
    assert "camera_corrupted" in m1_black.m1_gate_reasons

    m1_high = lock.build_m1_output(
        sample_id="s2",
        image_rgb=_textured_day_frame(),
        fusion_probs=np.array([0.05, 0.20, 0.75]),
        camera_only_probs=np.array([0.05, 0.20, 0.75]),
        aux_only_probs=np.array([0.10, 0.30, 0.60]),
        sensor_context=ctx,
    )
    assert m1_high.m1_gate_status == "HARD_DISENGAGE"
    assert "high_risk_prob_exceeded" in m1_high.m1_gate_reasons


def test_m1_dual_channel_conflict_detects_day_image_with_night_fog_sensor() -> None:
    lock = M1SafetyLock()
    day_img = _textured_day_frame()
    conflicting_ctx = SensorContext(weather="foggy", timeofday="night", scene="highway")

    m1_out = lock.build_m1_output(
        sample_id="conflict_1",
        image_rgb=day_img,
        fusion_probs=np.array([0.60, 0.30, 0.10]),
        camera_only_probs=np.array([0.88, 0.10, 0.02]),
        aux_only_probs=np.array([0.05, 0.25, 0.70]),
        sensor_context=conflicting_ctx,
    )
    assert m1_out.modality_conflict_js > 0.4
    assert m1_out.modality_conflict_physical > 0.4
    assert m1_out.modality_conflict_flag is True
    assert m1_out.m1_gate_status == "PASS"  # graceful degradation, not hard lock


def test_post_llm_safety_clamp_blocks_softening_hard_disengage() -> None:
    lock = M1SafetyLock()
    ctx = SensorContext(weather="clear", timeofday="daytime", scene="highway")
    m1_hard = lock.build_m1_output(
        sample_id="hard_1",
        image_rgb=_textured_day_frame(),
        fusion_probs=np.array([0.05, 0.15, 0.80]),
        camera_only_probs=np.array([0.05, 0.15, 0.80]),
        aux_only_probs=np.array([0.20, 0.40, 0.40]),
        sensor_context=ctx,
    )
    m2_in = M2Input(m1_output=m1_hard, sensor_context=ctx)

    hallucinated_green = M2Output(
        steering_state="KEEP_ACTIVE",
        escalated_by_context=False,
        primary_factors=["none"],
        driver_alert="Her şey yolunda.",
        reason="Yanlış değerlendirme.",
    )
    clamped = apply_post_llm_safety_clamp(m2_in, hallucinated_green)
    assert clamped.steering_state == "DISENGAGE_TAKEOVER"


def test_m2_json_parsing_and_turkish_prompt_and_metrics() -> None:
    lock = M1SafetyLock()
    ctx = SensorContext(weather="rainy", timeofday="night", scene="highway")
    m1_med = lock.build_m1_output(
        sample_id="med_1",
        image_rgb=_textured_day_frame(),
        fusion_probs=np.array([0.12, 0.78, 0.10]),
        camera_only_probs=np.array([0.12, 0.78, 0.10]),
        aux_only_probs=np.array([0.15, 0.70, 0.15]),
        sensor_context=ctx,
    )
    assert m1_med.m1_gate_status == "PASS"
    m2_in = M2Input(
        m1_output=m1_med,
        sensor_context=ctx,
        vehicle_profile=VehicleDriverProfile(vehicle_type="heavy_truck"),
        v2x_alert_text="200m ileride zincirleme trafik kazası ve yol kapalı bildirildi.",
    )
    target = derive_deterministic_m2_target(m2_in)
    assert target.steering_state == "DISENGAGE_TAKEOVER"
    assert target.escalated_by_context is True

    msgs = build_m2_messages(m2_in, prompt_mode="rubric")
    assert "Seviye-2" in msgs[0]["content"]
    assert "heavy_truck" in msgs[1]["content"]

    raw_json = f"```json\n{target.model_dump_json()}\n```"
    parsed, err = parse_m2_json(raw_json)
    assert err is None
    assert parsed is not None
    assert parsed.steering_state == "DISENGAGE_TAKEOVER"

    metrics = compute_m2_safety_metrics(
        [
            {
                "gt_state": "DISENGAGE_TAKEOVER",
                "pred_state": "KEEP_ACTIVE",
                "json_valid": True,
                "gt_escalated": True,
                "is_flicker": False,
            },
            {
                "gt_state": "CAUTION_HANDS_ON",
                "pred_state": "CAUTION_HANDS_ON",
                "json_valid": True,
                "gt_escalated": False,
                "is_flicker": True,
            },
        ]
    )
    assert metrics["json_schema_validity_pct"] == 100.0
    assert metrics["false_green_on_disengage_pct"] == 100.0
    assert metrics["anti_flicker_acc_pct"] == 100.0

    ece = compute_ece(np.array([[0.9, 0.1, 0.0], [0.1, 0.8, 0.1]]), np.array([0, 1]))
    assert 0.0 <= ece <= 1.0
