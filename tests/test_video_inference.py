"""Video akışı M1 -> M2 çıkarımı, gerçek 3-kare anti-flicker ve HUD kaydı birim testleri."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np

from r4driveguard.constants import CONFIGS_DIR
from r4driveguard.inference.pipeline import DriveGuardPipeline
from r4driveguard.inference.video_runner import (
    VideoInferenceConfig,
    VideoTemporalTracker,
    run_video_to_disk,
)
from r4driveguard.tools.vi.video_overlay import VideoOverlayWriter, render_adas_hud


def test_video_temporal_tracker_detects_real_flicker_vs_gradual_rise() -> None:
    """Gerçek video karelerinde tek-kare sıçraması ile kademeli artışın ayrıştığını doğrular."""
    tracker = VideoTemporalTracker(flicker_delta_threshold=0.35)

    w1, d1, f1 = tracker.update("LOW", 0.12)
    assert len(w1) == 1 and d1 == 0.0 and f1 is False

    w2, d2, f2 = tracker.update("LOW", 0.15)
    assert len(w2) == 2 and abs(d2 - 0.03) < 1e-6 and f2 is False

    # İki sakin kareden sonra ani sıçrama -> flicker_flag = True
    w3, d3, f3 = tracker.update("HIGH", 0.62)
    assert [x.step for x in w3] == ["t-2", "t-1", "t"]
    assert abs(d3 - 0.47) < 1e-6
    assert f3 is True

    # Kademeli yükselişte |s_{t-1} - s_{t-2}| >= 0.10 olduğu için flicker değildir
    tracker_grad = VideoTemporalTracker(flicker_delta_threshold=0.35)
    tracker_grad.update("LOW", 0.15)
    tracker_grad.update("MEDIUM", 0.35)
    _, _, f_grad = tracker_grad.update("HIGH", 0.75)
    assert f_grad is False


def test_video_runner_stride_overlay_and_disk_exports(tmp_path: Path) -> None:
    """10 karelik örnek videoda stride=3 ile MP4, JSONL, CSV ve JPG kayıtlarını doğrular."""
    vid_path = tmp_path / "sample_dashcam.mp4"
    width, height, total_frames = 640, 360, 10
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(str(vid_path), fourcc, 30.0, (width, height))
    rng = np.random.default_rng(42)
    for i in range(total_frames):
        frame_bgr = rng.integers(90, 220, size=(height, width, 3), dtype=np.uint8)
        cv2.putText(
            frame_bgr, f"F{i}", (40, 180), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2
        )
        vw.write(frame_bgr)
    vw.release()

    pipe = DriveGuardPipeline(
        m1_config_path=CONFIGS_DIR / "m1_base.yaml",
        m1_checkpoint_path=None,
        load_llm=False,
    )
    cfg = VideoInferenceConfig(
        frame_stride=3,
        m2_mode="policy_only",
        use_llm=False,
        save_frames_jpg=True,
        v2x_alert_text="300m ileride yol çalışması ve şerit daralması bildirildi.",
    )

    out_dir = tmp_path / "out_run"
    summary = run_video_to_disk(
        pipeline=pipe,
        video_path=vid_path,
        run_dir=out_dir,
        config=cfg,
        overlay_fn=render_adas_hud,
        writer_factory=VideoOverlayWriter,
    )

    # 10 karede stride=3 -> kare 0, 3, 6, 9 (toplam 4 kare)
    assert summary["evaluated_frames"] == 4
    assert (out_dir / "annotated.mp4").exists()
    assert (out_dir / "annotated.mp4").stat().st_size > 0
    assert (out_dir / "summary.json").exists()

    jsonl_lines = (out_dir / "frames.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(jsonl_lines) == 4
    first_rec = json.loads(jsonl_lines[0])
    assert first_rec["frame_idx"] == 0
    assert first_rec["m2_output"]["steering_state"] == "CAUTION_HANDS_ON"

    with (out_dir / "frames.csv").open("r", encoding="utf-8") as cf:
        rows = list(csv.DictReader(cf))
    assert len(rows) == 4
    assert [int(r["frame_idx"]) for r in rows] == [0, 3, 6, 9]

    saved_jpgs = sorted((out_dir / "frames").glob("*.jpg"))
    assert len(saved_jpgs) == 4
