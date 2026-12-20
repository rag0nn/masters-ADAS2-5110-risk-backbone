"""Unit tests for BDD100K manifest builder and PyTorch DrivingMultimodalDataset."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from r4driveguard.data.dataset import DrivingMultimodalDataset
from r4driveguard.data.prepare_bdd100k import build_bdd100k_manifests


def test_bdd100k_manifest_builder_and_pytorch_dataset(tmp_path: Path) -> None:
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    manifests_dir = tmp_path / "manifests"

    raw_items = []
    # Create 30 tiny synthetic images covering LOW, MEDIUM, and HIGH risk.
    for i in range(30):
        img_name = f"frame_{i:03d}.jpg"
        arr = np.full((64, 64, 3), 120 + (i % 40), dtype=np.uint8)
        Image.fromarray(arr).save(images_dir / img_name)

        if i < 10:
            labels = []  # LOW
            weather, tod = "clear", "daytime"
        elif i < 20:
            labels = [
                {"category": "person", "box2d": {"x1": 100, "y1": 100, "x2": 260, "y2": 360}},
                {"category": "car", "box2d": {"x1": 300, "y1": 200, "x2": 500, "y2": 400}},
            ]  # MEDIUM
            weather, tod = "overcast", "daytime"
        else:
            labels = [
                {"category": "person", "box2d": {"x1": 50, "y1": 50, "x2": 450, "y2": 650}},
                {"category": "person", "box2d": {"x1": 500, "y1": 50, "x2": 800, "y2": 600}},
                {"category": "car", "box2d": {"x1": 100, "y1": 100, "x2": 900, "y2": 650}},
            ]  # HIGH
            weather, tod = "rainy", "night"

        raw_items.append(
            {
                "name": img_name,
                "attributes": {"weather": weather, "timeofday": tod, "scene": "city street"},
                "labels": labels,
            }
        )

    labels_path = tmp_path / "bdd100k_labels.json"
    labels_path.write_text(json.dumps(raw_items), encoding="utf-8")

    stats = build_bdd100k_manifests(
        labels_path=labels_path,
        images_dir=images_dir,
        output_dir=manifests_dir,
        subset_size=30,
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
        seed=42,
    )
    assert stats["subset_size"] == 30
    assert (manifests_dir / "bdd100k_train.jsonl").exists()
    assert (manifests_dir / "bdd100k_val.jsonl").exists()
    assert (manifests_dir / "bdd100k_test.jsonl").exists()

    ds = DrivingMultimodalDataset(
        manifests_dir / "bdd100k_train.jsonl",
        image_size=224,
        is_train=True,
        camera_corruption="fog",
        corruption_severity=2,
        sensor_corruption="all_missing",
    )
    sample = ds[0]
    assert sample["image"].shape == (3, 224, 224)
    assert int(sample["weather_idx"]) == 0  # MISSING due to all_missing corruption
    assert int(sample["timeofday_idx"]) == 0
    assert int(sample["scene_idx"]) == 0
    assert int(sample["target"]) in {0, 1, 2}
