"""Fast 1-epoch sanity test for M1 training engine (aux_only on synthetic manifest)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from r4driveguard.data.prepare_bdd100k import build_bdd100k_manifests
from r4driveguard.training.train_m1 import train_m1


def test_train_m1_aux_only_one_epoch_sanity(tmp_path: Path) -> None:
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    manifests_dir = tmp_path / "manifests"

    raw_items = []
    for i in range(18):
        img_name = f"s_{i:02d}.jpg"
        Image.fromarray(np.full((32, 32, 3), 100, dtype=np.uint8)).save(images_dir / img_name)
        if i < 6:
            labels, weather, tod = [], "clear", "daytime"
        elif i < 12:
            labels = [{"category": "person", "box2d": {"x1": 100, "y1": 100, "x2": 300, "y2": 400}}]
            weather, tod = "overcast", "daytime"
        else:
            labels = [
                {"category": "person", "box2d": {"x1": 50, "y1": 50, "x2": 500, "y2": 650}},
                {"category": "car", "box2d": {"x1": 100, "y1": 100, "x2": 900, "y2": 650}},
            ]
            weather, tod = "rainy", "night"
        raw_items.append(
            {
                "name": img_name,
                "attributes": {"weather": weather, "timeofday": tod, "scene": "city street"},
                "labels": labels,
            }
        )

    labels_path = tmp_path / "labels.json"
    labels_path.write_text(json.dumps(raw_items), encoding="utf-8")
    build_bdd100k_manifests(
        labels_path=labels_path,
        images_dir=images_dir,
        output_dir=manifests_dir,
        subset_size=18,
    )

    cfg = {
        "experiment": {"name": "sanity", "output_dir": str(tmp_path / "out")},
        "data": {"manifest_dir": str(manifests_dir), "image_size": 64, "num_workers": 0},
        "model": {"aux_encoder": {"embed_dim": 8, "hidden_dim": 16, "out_dim": 16, "dropout": 0.0}},
        "training": {
            "epochs": 1,
            "batch_size": 4,
            "lr": 1e-3,
            "weight_decay": 1e-2,
            "use_class_weights": True,
        },
    }
    summary = train_m1(
        cfg=cfg,
        mode="aux_only",
        seed=42,
        output_dir=tmp_path / "out",
        allow_local_debug=True,
    )
    assert len(summary["history"]) == 1
    assert (tmp_path / "out" / "aux_only_mambavision_t_seed42" / "best.pt").exists()
    assert (tmp_path / "out" / "aux_only_mambavision_t_seed42" / "train_history.json").exists()
