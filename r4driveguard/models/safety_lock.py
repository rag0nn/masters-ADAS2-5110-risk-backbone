"""M1 Image Quality Diagnostics, Dual-Channel Modality Conflict, and Hard Safety Lock.

Thresholds are calibrated ONLY on the validation split (test split stays locked).
When ``quality_flag == CORRUPTED`` OR ``visual_entropy > entropy_threshold`` OR
``P(HIGH) > high_risk_threshold`` (0.70), M1 immediately locks ``HARD_DISENGAGE``.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from r4driveguard.data.constants import MISSING_TOKEN
from r4driveguard.schemas import (
    AuxStatus,
    ImageQualityMetrics,
    M1GateStatus,
    M1Output,
    QualityFlag,
    RiskProbabilities,
    SensorContext,
    TemporalFrame,
)


@dataclass(frozen=True)
class SafetyLockConfig:
    """Validation-calibrated thresholds for the M1 Hard Safety Lock."""

    high_risk_threshold: float = 0.70
    entropy_threshold: float = 0.90
    blur_corrupted_threshold: float = 35.0
    blur_degraded_threshold: float = 80.0
    dark_ratio_corrupted_threshold: float = 0.85
    overexposed_corrupted_threshold: float = 0.85
    conflict_js_weight: float = 0.60
    conflict_phys_weight: float = 0.40
    conflict_threshold: float = 0.45

    @classmethod
    def from_dict(cls, cfg: dict) -> SafetyLockConfig:
        return cls(
            high_risk_threshold=float(cfg.get("high_risk_threshold", 0.70)),
            entropy_threshold=float(cfg.get("entropy_threshold", 0.90)),
            blur_corrupted_threshold=float(cfg.get("blur_corrupted_threshold", 35.0)),
            blur_degraded_threshold=float(cfg.get("blur_degraded_threshold", 80.0)),
            dark_ratio_corrupted_threshold=float(cfg.get("dark_ratio_corrupted_threshold", 0.85)),
            overexposed_corrupted_threshold=float(
                cfg.get("overexposed_corrupted_threshold", 0.85)
            ),
            conflict_js_weight=float(cfg.get("conflict_js_weight", 0.60)),
            conflict_phys_weight=float(cfg.get("conflict_phys_weight", 0.40)),
            conflict_threshold=float(cfg.get("conflict_threshold", 0.45)),
        )


def compute_shannon_entropy(probs: np.ndarray) -> float:
    """Compute Shannon entropy in nats for a discrete probability vector."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    p = p / p.sum()
    return float(-np.sum(p * np.log(p)))


def compute_js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """Compute normalized Jensen-Shannon divergence in [0, 1] (base-2)."""
    p_arr = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1.0)
    q_arr = np.clip(np.asarray(q, dtype=np.float64), 1e-12, 1.0)
    p_arr /= p_arr.sum()
    q_arr /= q_arr.sum()
    m = 0.5 * (p_arr + q_arr)
    kl_pm = float(np.sum(p_arr * np.log2(p_arr / m)))
    kl_qm = float(np.sum(q_arr * np.log2(q_arr / m)))
    return float(np.clip(0.5 * (kl_pm + kl_qm), 0.0, 1.0))


def compute_physical_sensor_conflict(
    image_quality: ImageQualityMetrics,
    sensor_context: SensorContext,
    upper_half_brightness: float | None = None,
) -> float:
    """Kanal (b): Fiziksel görüntü-sensör tutarlılık çelişki skorunu [0, 1] aralığında hesaplar.

    Dashcam görüntülerinde alt yarı koyu asfalt/torpido içerdiğinden, gündüz/gece
    tutarlılığında mümkünse üst yarı (gökyüzü/ufuk) parlaklığı kullanılır.
    """
    score = 0.0
    brightness = (
        upper_half_brightness
        if upper_half_brightness is not None
        else image_quality.mean_brightness
    )
    contrast = image_quality.contrast_std

    # Gündüz/gece fiziksel çelişkisi (üst yarı gökyüzü parlaklığına göre).
    if sensor_context.timeofday == "night" and brightness > 95.0:
        score = max(score, min(1.0, (brightness - 80.0) / 65.0))
    elif sensor_context.timeofday == "daytime" and brightness < 45.0:
        score = max(score, min(1.0, (55.0 - brightness) / 40.0))

    # Net yüksek kontrastlı görüntü vs. sisli (foggy) sensör iddiası.
    if sensor_context.weather == "foggy" and contrast > 52.0 and image_quality.blur_score > 100.0:
        score = max(score, min(1.0, (contrast - 45.0) / 30.0))

    return float(np.clip(round(score, 4), 0.0, 1.0))


def determine_aux_status(sensor_context: SensorContext) -> AuxStatus:
    """Classify auxiliary sensor availability into PRESENT / PARTIAL_MISSING / ALL_MISSING."""
    fields = (sensor_context.weather, sensor_context.timeofday, sensor_context.scene)
    missing_count = sum(1 for f in fields if f == MISSING_TOKEN or not f)
    if missing_count == 0:
        return "PRESENT"
    if missing_count == len(fields):
        return "ALL_MISSING"
    return "PARTIAL_MISSING"


class M1SafetyLock:
    """Evaluates camera health, dual-channel conflict, and the M1 Hard Safety Lock."""

    def __init__(self, config: SafetyLockConfig | None = None) -> None:
        self.config = config or SafetyLockConfig()

    def assess_image_quality(self, image_rgb: np.ndarray) -> ImageQualityMetrics:
        """Laplacian bulanıklık, karanlık/parlaklık oranları ve merkez tıkanıklığını hesaplar."""
        gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY) if image_rgb.ndim == 3 else image_rgb
        blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        dark_ratio = float(np.mean(gray < 30))
        overexposed_ratio = float(np.mean(gray > 240))
        mean_brightness = float(np.mean(gray))
        contrast_std = float(np.std(gray))

        # Merkez bölge tıkanıklık (lens çamuru / etiket) kontrolü
        h, w = gray.shape[:2]
        center_crop = gray[h // 4 : (3 * h) // 4, w // 4 : (3 * w) // 4]
        center_std = float(np.std(center_crop)) if center_crop.size > 0 else contrast_std
        center_occluded = center_std < 8.0 and float(np.mean(center_crop)) < 45.0

        c = self.config
        if (
            blur_score < c.blur_corrupted_threshold
            or dark_ratio > c.dark_ratio_corrupted_threshold
            or overexposed_ratio > c.overexposed_corrupted_threshold
            or mean_brightness < 25.0
            or center_occluded
        ):
            flag: QualityFlag = "CORRUPTED"
        elif blur_score < c.blur_degraded_threshold or dark_ratio > 0.65:
            flag = "DEGRADED"
        else:
            flag = "OK"

        return ImageQualityMetrics(
            blur_score=round(blur_score, 3),
            dark_ratio=round(dark_ratio, 4),
            overexposed_ratio=round(overexposed_ratio, 4),
            mean_brightness=round(mean_brightness, 2),
            contrast_std=round(contrast_std, 2),
            quality_flag=flag,
        )

    def build_m1_output(
        self,
        sample_id: str,
        image_rgb: np.ndarray,
        fusion_probs: np.ndarray,
        camera_only_probs: np.ndarray,
        aux_only_probs: np.ndarray,
        sensor_context: SensorContext,
        temporal_window: list[TemporalFrame] | None = None,
        risk_delta: float = 0.0,
        flicker_flag: bool = False,
    ) -> M1Output:
        """Assemble a complete ``M1Output`` and evaluate the Hard Safety Lock."""
        quality = self.assess_image_quality(image_rgb)
        aux_status = determine_aux_status(sensor_context)

        f_probs = RiskProbabilities(
            LOW=round(float(fusion_probs[0]), 4),
            MEDIUM=round(float(fusion_probs[1]), 4),
            HIGH=round(float(fusion_probs[2]), 4),
        )
        c_probs = RiskProbabilities(
            LOW=round(float(camera_only_probs[0]), 4),
            MEDIUM=round(float(camera_only_probs[1]), 4),
            HIGH=round(float(camera_only_probs[2]), 4),
        )
        a_probs = RiskProbabilities(
            LOW=round(float(aux_only_probs[0]), 4),
            MEDIUM=round(float(aux_only_probs[1]), 4),
            HIGH=round(float(aux_only_probs[2]), 4),
        )

        visual_entropy = round(compute_shannon_entropy(camera_only_probs), 4)

        # Çift kanallı çelişki: JS-Divergence VEYA fiziksel görüntü-sensör tutarsızlığı.
        if aux_status == "ALL_MISSING":
            conflict_js = 0.0
            conflict_phys = 0.0
            conflict_score = 0.0
        else:
            gray_img = (
                cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
                if image_rgb.ndim == 3
                else image_rgb
            )
            upper_brightness = float(np.mean(gray_img[: max(1, gray_img.shape[0] // 2), :]))
            conflict_js = round(compute_js_divergence(camera_only_probs, aux_only_probs), 4)
            conflict_phys = compute_physical_sensor_conflict(
                quality, sensor_context, upper_half_brightness=upper_brightness
            )
            weighted_conflict = (
                self.config.conflict_js_weight * conflict_js
                + self.config.conflict_phys_weight * conflict_phys
            )
            conflict_score = round(
                float(np.clip(max(conflict_js, conflict_phys, weighted_conflict), 0.0, 1.0)),
                4,
            )
        conflict_flag = bool(conflict_score >= self.config.conflict_threshold)

        # Hard Safety Lock evaluation (reflex gate, independent of M2 LLM).
        gate_reasons: list[str] = []
        if quality.quality_flag == "CORRUPTED":
            gate_reasons.append("camera_corrupted")
        if visual_entropy > self.config.entropy_threshold:
            gate_reasons.append("high_visual_entropy")
        if f_probs.HIGH > self.config.high_risk_threshold:
            gate_reasons.append("high_risk_prob_exceeded")

        gate_status: M1GateStatus = "HARD_DISENGAGE" if gate_reasons else "PASS"

        return M1Output(
            sample_id=sample_id,
            risk_class=f_probs.predicted_class(),
            risk_score=round(f_probs.expected_risk_score(), 4),
            risk_probs=f_probs,
            camera_only_probs=c_probs,
            aux_only_probs=a_probs,
            visual_entropy=visual_entropy,
            image_quality=quality,
            aux_status=aux_status,
            modality_conflict_js=conflict_js,
            modality_conflict_physical=conflict_phys,
            modality_conflict_score=conflict_score,
            modality_conflict_flag=conflict_flag,
            temporal_window=temporal_window or [],
            risk_delta=risk_delta,
            flicker_flag=flicker_flag,
            m1_gate_status=gate_status,
            m1_gate_reasons=gate_reasons,
        )
