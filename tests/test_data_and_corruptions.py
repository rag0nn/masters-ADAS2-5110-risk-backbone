"""Unit tests for deterministic risk labeler, dataset adapters, corruptions, and V2X splits."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from r4driveguard.data.constants import (
    MISSING_TOKEN,
    V2X_CRITICAL_TEST,
    V2X_CRITICAL_TRAIN,
    V2X_MODERATE_TEST,
    V2X_MODERATE_TRAIN,
)
from r4driveguard.data.corruptions import (
    apply_camera_corruption,
    corrupt_sensor_context,
    simulate_temporal_window,
)
from r4driveguard.data.prepare_adverse import parse_acdc_mask
from r4driveguard.data.prepare_bdd100k import parse_bdd100k_item
from r4driveguard.data.risk_labeler import RiskSignals, compute_deterministic_risk
from r4driveguard.schemas import SensorContext


def test_risk_labeler_missing_context_is_neutral() -> None:
    base = RiskSignals(vru_count=1, vru_area_ratio=0.04, vehicle_count=2, vehicle_area_ratio=0.08)
    clear = RiskSignals(
        vru_count=1,
        vru_area_ratio=0.04,
        vehicle_count=2,
        vehicle_area_ratio=0.08,
        weather="clear",
        timeofday="daytime",
    )
    assert compute_deterministic_risk(base) == compute_deterministic_risk(clear)


def test_risk_labeler_empty_road_stays_low_even_in_fog_night() -> None:
    empty_adverse = RiskSignals(
        vru_count=0,
        vru_area_ratio=0.0,
        vehicle_count=0,
        vehicle_area_ratio=0.0,
        weather="foggy",
        timeofday="night",
    )
    label, score = compute_deterministic_risk(empty_adverse)
    assert label == "LOW"
    assert score == 0.0


def test_risk_labeler_close_vru_triggers_high_risk() -> None:
    close_ped = RiskSignals(
        vru_count=2,
        vru_area_ratio=0.12,
        vehicle_count=3,
        vehicle_area_ratio=0.15,
        weather="rainy",
        timeofday="night",
    )
    label, score = compute_deterministic_risk(close_ped)
    assert label == "HIGH"
    assert score >= 0.60


def test_bdd100k_and_acdc_parsers_share_contract() -> None:
    bdd_item = {
        "name": "abc123.jpg",
        "attributes": {"weather": "rainy", "timeofday": "night", "scene": "city street"},
        "labels": [
            {"category": "person", "box2d": {"x1": 100, "y1": 100, "x2": 300, "y2": 500}},
            {"category": "car", "box2d": {"x1": 400, "y1": 200, "x2": 700, "y2": 500}},
        ],
    }
    rec_bdd = parse_bdd100k_item(bdd_item, Path("data/bdd100k/images"))
    assert rec_bdd["risk_class"] in {"LOW", "MEDIUM", "HIGH"}
    assert rec_bdd["weather"] == "rainy"

    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[:30, :30] = 11  # person trainId
    rec_acdc = parse_acdc_mask("acdc_01", Path("data/acdc/fog/01.png"), mask, "fog")
    assert rec_acdc["weather"] == "foggy"
    assert rec_acdc["scene"] == MISSING_TOKEN
    assert rec_acdc["risk_class"] in {"MEDIUM", "HIGH"}


def test_camera_and_sensor_corruptions_and_flicker() -> None:
    rng = np.random.default_rng(7)
    img = rng.integers(80, 200, size=(128, 128, 3), dtype=np.uint8)
    for ctype in ("motion_blur", "fog", "low_light", "occlusion", "black_frame"):
        out = apply_camera_corruption(img, ctype, severity=4, rng=rng)
        assert out.shape == img.shape
        assert out.dtype == np.uint8

    ctx = SensorContext(weather="clear", timeofday="daytime", scene="highway")
    missing = corrupt_sensor_context(ctx, "all_missing")
    assert missing.weather == MISSING_TOKEN and missing.timeofday == MISSING_TOKEN

    frames, delta, flicker = simulate_temporal_window(0.62, mode="single_frame_flicker")
    assert len(frames) == 3
    assert delta >= 0.35
    assert flicker is True


def test_v2x_train_test_paraphrase_pools_are_disjoint() -> None:
    assert set(V2X_CRITICAL_TRAIN).isdisjoint(set(V2X_CRITICAL_TEST))
    assert set(V2X_MODERATE_TRAIN).isdisjoint(set(V2X_MODERATE_TEST))
