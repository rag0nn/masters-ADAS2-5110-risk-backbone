"""Unit tests for M1 validation calibration, M1Output export, and M2 dataset builder."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from r4driveguard.data.constants import V2X_CRITICAL_TRAIN, V2X_MODERATE_TRAIN
from r4driveguard.data.prepare_bdd100k import build_bdd100k_manifests
from r4driveguard.models.context_encoder import ContextEncoder
from r4driveguard.models.mambavision import MambaVisionBackbone
from r4driveguard.models.multimodal_fusion import M1MultimodalNet
from r4driveguard.models.safety_lock import SafetyLockConfig
from r4driveguard.training.calibrate_m1 import (
    calibrate_m1_on_val,
    export_m1_outputs,
    fit_temperature_scaling,
)
from scripts.build_m2_dataset import build_m2_examples_from_m1_logs


def test_temperature_scaling_and_m1_export_to_m2_dataset(tmp_path: Path) -> None:
    # 1. Verify temperature scaling returns bounded positive T.
    rng = np.random.default_rng(0)
    logits = rng.normal(0, 3.0, size=(60, 3))
    targets = rng.integers(0, 3, size=(60,))
    t_opt = fit_temperature_scaling(logits, targets)
    assert 0.2 <= t_opt <= 5.0

    # 2. Build tiny synthetic manifest -> calibrate -> export M1Output -> build M2 test examples.
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    manifests_dir = tmp_path / "manifests"
    raw_items = []
    for i in range(18):
        img_name = f"cal_{i:02d}.jpg"
        arr = rng.integers(90, 220, size=(64, 64, 3), dtype=np.uint8)
        Image.fromarray(arr).save(images_dir / img_name)
        labels = [] if i < 6 else (
            [{"category": "person", "box2d": {"x1": 100, "y1": 100, "x2": 300, "y2": 400}}]
            if i < 12
            else [
                {"category": "person", "box2d": {"x1": 50, "y1": 50, "x2": 500, "y2": 650}},
                {"category": "car", "box2d": {"x1": 100, "y1": 100, "x2": 900, "y2": 650}},
            ]
        )
        raw_items.append(
            {
                "name": img_name,
                "attributes": {"weather": "clear", "timeofday": "daytime", "scene": "highway"},
                "labels": labels,
            }
        )

    labels_path = tmp_path / "labels.json"
    labels_path.write_text(json.dumps(raw_items), encoding="utf-8")
    build_bdd100k_manifests(labels_path, images_dir, manifests_dir, subset_size=18)

    net = M1MultimodalNet(
        MambaVisionBackbone(pretrained=False, use_dummy_fallback=True),
        ContextEncoder(),
        modality_dropout_prob=0.0,
    ).eval()

    cal_info = calibrate_m1_on_val(
        model=net,
        val_manifest=manifests_dir / "bdd100k_val.jsonl",
        base_lock_cfg=SafetyLockConfig(),
        image_size=64,
        batch_size=4,
    )
    assert "temperature_fusion" in cal_info
    assert "calibrated_safety_lock" in cal_info

    m1_out_path = tmp_path / "m1_outputs_test.jsonl"
    exported_n = export_m1_outputs(
        model=net,
        manifest_path=manifests_dir / "bdd100k_train.jsonl",
        output_jsonl=m1_out_path,
        lock_cfg=SafetyLockConfig.from_dict(cal_info["calibrated_safety_lock"]),
        image_size=64,
        batch_size=4,
    )
    assert exported_n > 0

    m2_test = build_m2_examples_from_m1_logs(m1_out_path, split="test", target_count=10, seed=42)
    assert len(m2_test) == 10
    # Ensure NO train-only V2X paraphrases leak into test split.
    train_v2x_set = set(V2X_CRITICAL_TRAIN) | set(V2X_MODERATE_TRAIN)
    for ex in m2_test:
        assert ex["m2_input"]["v2x_alert_text"] not in train_v2x_set
        assert len(ex["messages"]) == 3
