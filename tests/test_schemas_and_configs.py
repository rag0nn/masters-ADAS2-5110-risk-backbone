"""Unit tests for YAML configs and Pydantic v2 M1 -> M2 data contracts."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from r4driveguard.config import load_config
from r4driveguard.constants import CONFIGS_DIR, SEEDS
from r4driveguard.schemas import M2Output, RiskProbabilities


@pytest.mark.parametrize(
    "filename",
    ["m1_base.yaml", "m1_vision_baselines.yaml", "m2_llm.yaml"],
)
def test_yaml_configs_load(filename: str) -> None:
    cfg = load_config(CONFIGS_DIR / filename)
    assert isinstance(cfg, dict)
    assert "experiment" in cfg


def test_vit_small_dynamic_img_size_enforced() -> None:
    cfg = load_config(CONFIGS_DIR / "m1_vision_baselines.yaml")
    vit_entries = [m for m in cfg["models"] if m["name"] == "vit_small"]
    assert len(vit_entries) == 1
    assert vit_entries[0]["dynamic_img_size"] is True


def test_seeds_match_global_constant() -> None:
    m1_cfg = load_config(CONFIGS_DIR / "m1_base.yaml")
    m2_cfg = load_config(CONFIGS_DIR / "m2_llm.yaml")
    assert tuple(m1_cfg["experiment"]["seeds"]) == SEEDS
    assert tuple(m2_cfg["experiment"]["lora_seeds"]) == SEEDS


def test_risk_probabilities_validation() -> None:
    valid = RiskProbabilities(LOW=0.2, MEDIUM=0.3, HIGH=0.5)
    assert valid.predicted_class() == "HIGH"
    assert abs(valid.expected_risk_score() - 0.65) < 1e-6

    with pytest.raises(ValidationError):
        RiskProbabilities(LOW=0.5, MEDIUM=0.5, HIGH=0.5)


def test_m2_output_driver_alert_max_length() -> None:
    ok = M2Output(
        steering_state="CAUTION_HANDS_ON",
        escalated_by_context=True,
        primary_factors=["v2x_moderate"],
        driver_alert="300m ileride şerit daralması var; ellerinizi direksiyona alın.",
        reason="V2X uyarısı nedeniyle dikkat moduna geçildi.",
    )
    assert ok.steering_state == "CAUTION_HANDS_ON"

    with pytest.raises(ValidationError):
        M2Output(
            steering_state="CAUTION_HANDS_ON",
            escalated_by_context=True,
            primary_factors=["v2x_moderate"],
            driver_alert="A" * 121,
            reason="Too long alert.",
        )
