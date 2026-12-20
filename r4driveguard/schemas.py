"""Strict Pydantic v2 data contracts for the M1 -> M2 unidirectional safety cascade."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

RiskClass = Literal["LOW", "MEDIUM", "HIGH"]
SteeringState = Literal["KEEP_ACTIVE", "CAUTION_HANDS_ON", "DISENGAGE_TAKEOVER"]
M1GateStatus = Literal["PASS", "HARD_DISENGAGE"]
QualityFlag = Literal["OK", "DEGRADED", "CORRUPTED"]
AuxStatus = Literal["PRESENT", "PARTIAL_MISSING", "ALL_MISSING"]


class RiskProbabilities(BaseModel):
    """Normalized probability distribution over LOW / MEDIUM / HIGH risk."""

    LOW: float = Field(..., ge=0.0, le=1.0)
    MEDIUM: float = Field(..., ge=0.0, le=1.0)
    HIGH: float = Field(..., ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _check_sum(self) -> RiskProbabilities:
        total = self.LOW + self.MEDIUM + self.HIGH
        if abs(total - 1.0) > 1e-2:
            raise ValueError(f"Risk probabilities must sum to ~1.0, got {total:.4f}")
        return self

    def expected_risk_score(self) -> float:
        """Scalar risk score in [0, 1] computed as 0.0*LOW + 0.5*MEDIUM + 1.0*HIGH."""
        return float(0.5 * self.MEDIUM + 1.0 * self.HIGH)

    def predicted_class(self) -> RiskClass:
        """Argmax risk class."""
        probs = {"LOW": self.LOW, "MEDIUM": self.MEDIUM, "HIGH": self.HIGH}
        return max(probs, key=probs.get)  # type: ignore[return-value, arg-type]


class ImageQualityMetrics(BaseModel):
    """Low-level camera health diagnostics used by the M1 Hard Safety Lock."""

    blur_score: float = Field(..., ge=0.0, description="Variance of Laplacian; lower means blurrier")
    dark_ratio: float = Field(..., ge=0.0, le=1.0, description="Fraction of near-black pixels")
    overexposed_ratio: float = Field(..., ge=0.0, le=1.0, description="Fraction of saturated pixels")
    mean_brightness: float = Field(..., ge=0.0, le=255.0)
    contrast_std: float = Field(..., ge=0.0)
    quality_flag: QualityFlag


class TemporalFrame(BaseModel):
    """Single step in the controlled 3-frame temporal window (t-2, t-1, t)."""

    step: Literal["t-2", "t-1", "t"]
    risk_class: RiskClass
    risk_score: float = Field(..., ge=0.0, le=1.0)


class M1Output(BaseModel):
    """Structured perception & safety-gate output emitted by M1."""

    sample_id: str
    risk_class: RiskClass
    risk_score: float = Field(..., ge=0.0, le=1.0)
    risk_probs: RiskProbabilities
    camera_only_probs: RiskProbabilities
    aux_only_probs: RiskProbabilities

    visual_entropy: float = Field(..., ge=0.0, description="Shannon entropy of camera_only_probs")
    image_quality: ImageQualityMetrics

    aux_status: AuxStatus
    modality_conflict_js: float = Field(..., ge=0.0, le=1.0)
    modality_conflict_physical: float = Field(..., ge=0.0, le=1.0)
    modality_conflict_score: float = Field(..., ge=0.0, le=1.0)
    modality_conflict_flag: bool

    temporal_window: list[TemporalFrame] = Field(default_factory=list, max_length=3)
    risk_delta: float = Field(default=0.0, ge=-1.0, le=1.0)
    flicker_flag: bool = False

    m1_gate_status: M1GateStatus
    m1_gate_reasons: list[str] = Field(default_factory=list)


class SensorContext(BaseModel):
    """Structured auxiliary sensor readings (weather, timeofday, scene)."""

    weather: str = "MISSING"
    timeofday: str = "MISSING"
    scene: str = "MISSING"


class VehicleDriverProfile(BaseModel):
    """Extra vehicle/driver context visible ONLY to M2 (never fed to M1)."""

    vehicle_type: Literal["sedan", "suv", "heavy_truck"] = "sedan"
    tire_condition: Literal["standard", "winter", "worn_summer"] = "standard"
    driver_mode: Literal["normal", "novice", "fatigued"] = "normal"


class M2Input(BaseModel):
    """Complete input contract consumed by the M2 Turkish Structured-Output LLM."""

    m1_output: M1Output
    sensor_context: SensorContext
    vehicle_profile: VehicleDriverProfile = Field(default_factory=VehicleDriverProfile)
    v2x_alert_text: str = Field(
        default="",
        description="Live Turkish V2X / navigation free-text alert (empty if none)",
    )


class M2Output(BaseModel):
    """Strict JSON output contract produced by M2 (and clamped by Post-LLM Safety Clamp)."""

    steering_state: SteeringState
    escalated_by_context: bool
    primary_factors: list[str] = Field(default_factory=list)
    driver_alert: str = Field(..., min_length=1, max_length=120)
    reason: str = Field(..., min_length=1)

    @field_validator("driver_alert", "reason")
    @classmethod
    def _strip_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Text field must not be blank")
        return cleaned
