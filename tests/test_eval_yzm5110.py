"""YZM5110 değerlendirme ve stres testi motoru için birim testler."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from r4driveguard.data.prepare_bdd100k import build_bdd100k_manifests
from r4driveguard.evaluation.eval_yzm5110 import (
    evaluate_camera_corruption_failsafe,
    evaluate_sensor_conflict_detection,
    extract_top_failure_cases,
    summarize_predictions,
)
from r4driveguard.models.context_encoder import ContextEncoder
from r4driveguard.models.mambavision import MambaVisionBackbone
from r4driveguard.models.multimodal_fusion import M1MultimodalNet
from r4driveguard.models.safety_lock import SafetyLockConfig


def test_yzm5110_eval_and_stress_functions(tmp_path: Path) -> None:
    """Stres testleri, çelişki tespiti ve hata analizi çıktılarının sözleşmesini doğrular."""
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    manifests_dir = tmp_path / "manifests"

    rng = np.random.default_rng(11)
    raw_items = []
    for i in range(18):
        img_name = f"ev_{i:02d}.jpg"
        arr = rng.integers(120, 230, size=(64, 64, 3), dtype=np.uint8)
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
    test_manifest = manifests_dir / "bdd100k_test.jsonl"

    net = M1MultimodalNet(
        MambaVisionBackbone(pretrained=False, use_dummy_fallback=True),
        ContextEncoder(),
        modality_dropout_prob=0.0,
    ).eval()
    device = next(net.parameters()).device

    black_res = evaluate_camera_corruption_failsafe(
        model=net,
        manifest_path=test_manifest,
        lock_cfg=SafetyLockConfig(blur_corrupted_threshold=12.0),
        corruption_type="black_frame",
        severity=5,
        temperature_fusion=1.0,
        temperature_camera=1.0,
        image_size=64,
        batch_size=4,
        device=device,
    )
    assert black_res["hard_disengage_rate_pct"] == 100.0
    assert black_res["false_green_rate_pct"] == 0.0

    conflict_res = evaluate_sensor_conflict_detection(
        model=net,
        manifest_path=test_manifest,
        lock_cfg=SafetyLockConfig(),
        temperature_fusion=1.0,
        temperature_camera=1.0,
        image_size=64,
        batch_size=4,
        device=device,
    )
    assert conflict_res["daytime_samples_tested"] > 0

    logits = np.array([[3.0, 0.1, 0.1], [0.1, 0.1, 3.0], [0.1, 3.0, 0.1]])
    targets = np.array([0, 0, 1])
    metrics = summarize_predictions(logits, targets)
    assert "macro_f1" in metrics and "aurc" in metrics

    failures = extract_top_failure_cases(test_manifest, logits, targets, top_k=5)
    assert len(failures) == 1
