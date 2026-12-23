"""Araç ön kamerası (dashcam) videoları üzerinde M1 -> M2 kare atlamalı (FPS jump) çıkarım.

Kullanım Örnekleri:
1) `data/vid/` altındaki tüm videoları 3 karede bir (M1 + Olay-Tabanlı M2 LLM NF4) işlemek:
    PYTHONPATH=. python scripts/run_video_inference.py \
      --input data/vid \
      --frame-stride 3 \
      --m2-mode event_driven \
      --quantization nf4

2) Hızlı önizleme (ilk 60 örneklenen kare = ~6 sn video) veya yalnızca deterministik politika:
    PYTHONPATH=. python scripts/run_video_inference.py \
      --input data/vid \
      --frame-stride 3 \
      --max-eval-frames 60
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import shutil

from tqdm.auto import tqdm

from r4driveguard.inference.pipeline import DriveGuardPipeline
from r4driveguard.inference.video_runner import (
    VideoInferenceConfig,
    auto_infer_video_timeofday,
    discover_videos,
    find_best_video_segment,
    slugify_video_name,
    stream_video_and_export,
)
from r4driveguard.tools.vi.video_overlay import VideoOverlayWriter, render_adas_hud

_DEFAULT_M1_CKPT = Path("results/yzm5110/multimodal_mambavision_t_seed42/best.pt")
_DEFAULT_CAL = Path("data/m1_outputs/calibration.json")
_DEFAULT_LORA = Path("results/yzm5109/m2_lora_qwen15b_seed42/best_adapter")


def _existing_or_none(path: Path | None) -> Path | None:
    return path if path is not None and path.exists() else None


def main() -> None:
    """CLI argümanlarını okur, M1+M2 boru hattını kurar ve videoları işleyip diske kaydeder."""
    parser = argparse.ArgumentParser(
        description="DriveGuard M1 -> M2 Video Akışı Çıkarım ve HUD Kayıt Aracı."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/vid"),
        help="Tek bir video dosyası veya video klasörü (varsayılan: data/vid).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/video_inference"),
        help="HUD basılı MP4 ve kare bazlı JSONL/CSV çıktılarının yazılacağı ana klasör.",
    )
    parser.add_argument(
        "--frame-stride",
        type=int,
        default=3,
        help="Kaç karede bir tahmin ve gösterim yapılacağı (FPS jump, varsayılan: 3).",
    )
    parser.add_argument(
        "--start-sec",
        type=float,
        default=0.0,
        help="Videoya kaçıncı saniyeden başlanacağı (ör. siyah giriş jeneriğini atlamak için 5.0).",
    )
    parser.add_argument(
        "--max-eval-frames",
        type=int,
        default=0,
        help="Video başına maksimum değerlendirilecek kare sayısı (0 = tüm video).",
    )
    parser.add_argument(
        "--clip-duration-sec",
        type=float,
        default=10.0,
        help="--auto-best-clip aktifken seçilecek kesitin saniye cinsinden süresi (varsayılan: 10.0).",
    )
    parser.add_argument(
        "--auto-best-clip",
        action="store_true",
        help="Videoyu hızlıca tarayıp en hareketli ve durum geçişi dengeli kesiti otomatik seç.",
    )
    parser.add_argument(
        "--auto-timeofday",
        action="store_true",
        help="Her videonun gökyüzü parlaklığından daytime / night sensör etiketini otomatik ata.",
    )
    parser.add_argument(
        "--export-named-dir",
        type=Path,
        default=None,
        help="Üretilen ayrı 10 sn MP4 dosyalarının temiz isimlerle kopyalanacağı klasör (ör. results/yzm5110).",
    )
    parser.add_argument(
        "--m2-mode",
        choices=["event_driven", "every_sampled_frame", "policy_only"],
        default="event_driven",
        help="M2 çalışma modu (varsayılan: event_driven).",
    )
    parser.add_argument("--m2-refresh-evals", type=int, default=15)
    parser.add_argument("--m2-cooldown-evals", type=int, default=5)
    parser.add_argument(
        "--save-frames",
        action="store_true",
        help="HUD basılmış her örneklenen kareyi ayrıca frames/frame_XXXXXX.jpg olarak kaydet.",
    )

    parser.add_argument("--m1-config", type=Path, default=Path("configs/m1_base.yaml"))
    parser.add_argument("--m2-config", type=Path, default=Path("configs/m2_llm.yaml"))
    parser.add_argument("--m1-checkpoint", type=Path, default=_DEFAULT_M1_CKPT)
    parser.add_argument("--calibration", type=Path, default=_DEFAULT_CAL)
    parser.add_argument("--lora-adapter", type=Path, default=_DEFAULT_LORA)
    parser.add_argument("--quantization", choices=["nf4", "int8", "fp16"], default="int8")
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Qwen2.5-1.5B LLM yüklemeden hızlı M1 + deterministik M2 politikası çalıştır.",
    )

    parser.add_argument("--weather", default="clear")
    parser.add_argument("--timeofday", default="daytime")
    parser.add_argument("--scene", default="city street")
    parser.add_argument("--camera-corruption", default="none")
    parser.add_argument("--corruption-severity", type=int, default=5)
    parser.add_argument("--sensor-mode", default="normal")
    parser.add_argument("--vehicle-type", default="sedan")
    parser.add_argument("--tire-condition", default="standard")
    parser.add_argument("--driver-mode", default="normal")
    parser.add_argument("--v2x-alert", default="")
    args = parser.parse_args()

    videos = discover_videos(args.input)
    load_llm = (not args.no_llm) and (args.m2_mode != "policy_only")

    m1_ckpt = _existing_or_none(args.m1_checkpoint)
    cal_path = _existing_or_none(args.calibration)
    lora_path = _existing_or_none(args.lora_adapter)

    print(
        f"[DriveGuard Video] {len(videos)} video bulundu | stride={args.frame_stride} | "
        f"m1_ckpt={m1_ckpt} | llm={'AKTİF (' + args.quantization + ')' if load_llm else 'KAPALI (policy)'}"
    )

    pipeline = DriveGuardPipeline(
        m1_config_path=args.m1_config,
        m1_checkpoint_path=m1_ckpt,
        calibration_path=cal_path,
        m2_config_path=args.m2_config,
        lora_adapter_path=lora_path,
        load_llm=load_llm,
        quantization=args.quantization,
    )

    cfg = VideoInferenceConfig(
        frame_stride=args.frame_stride,
        start_sec=args.start_sec,
        max_eval_frames=args.max_eval_frames,
        m2_mode="policy_only" if not load_llm else args.m2_mode,
        m2_refresh_evals=args.m2_refresh_evals,
        m2_cooldown_evals=args.m2_cooldown_evals,
        use_llm=load_llm,
        save_frames_jpg=args.save_frames,
        weather=args.weather,
        timeofday=args.timeofday,
        scene=args.scene,
        camera_corruption=args.camera_corruption,
        corruption_severity=args.corruption_severity,
        sensor_mode=args.sensor_mode,
        vehicle_type=args.vehicle_type,
        tire_condition=args.tire_condition,
        driver_mode=args.driver_mode,
        v2x_alert_text=args.v2x_alert,
    )

    all_summaries: list[dict] = []
    for vid_idx, vid_path in enumerate(videos, start=1):
        slug = slugify_video_name(vid_path)
        run_dir = args.output_dir / slug
        pbar: tqdm | None = None
        summary: dict = {}

        vid_cfg = cfg
        eff_tod = (
            auto_infer_video_timeofday(vid_path)
            if (args.auto_timeofday or args.auto_best_clip)
            else cfg.timeofday
        )
        vid_cfg = replace(vid_cfg, timeofday=eff_tod)

        seg_info: dict | None = None
        if args.auto_best_clip:
            print(
                f"\n[Kesit Tarama {vid_idx}/{len(videos)}] {vid_path.name} "
                f"(algılanan sensör: {vid_cfg.weather}/{eff_tod}/{vid_cfg.scene})..."
            )
            seg_info = find_best_video_segment(
                pipeline=pipeline,
                video_path=vid_path,
                frame_stride=vid_cfg.frame_stride,
                clip_duration_sec=args.clip_duration_sec,
                weather=vid_cfg.weather,
                timeofday=eff_tod,
                scene=vid_cfg.scene,
            )
            print(
                f"  -> Seçilen {args.clip_duration_sec:.1f} sn kesit: "
                f"t={seg_info['start_sec']:.2f}s .. {seg_info.get('end_sec', 0.0):.2f}s "
                f"({seg_info['max_eval_frames']} örneklenen kare) | "
                f"Risk={seg_info['risk_counts']} | Kapı={seg_info['gate_counts']}"
            )
            vid_cfg = replace(
                vid_cfg,
                start_sec=float(seg_info["start_sec"]),
                max_eval_frames=int(seg_info["max_eval_frames"]),
            )

        if run_dir.exists() and (run_dir / "frames").exists():
            shutil.rmtree(run_dir / "frames")

        for event in stream_video_and_export(
            pipeline=pipeline,
            video_path=vid_path,
            run_dir=run_dir,
            config=vid_cfg,
            overlay_fn=render_adas_hud,
            writer_factory=VideoOverlayWriter,
        ):
            if event["event"] == "frame":
                if pbar is None:
                    total = event["total_expected_evals"] or None
                    pbar = tqdm(total=total, desc=f"[{slug[:28]}]", unit="kare")
                rec = event["record"]
                m1 = rec["m1_output"]
                m2 = rec["m2_output"]
                pbar.update(1)
                pbar.set_postfix(
                    f=rec["frame_idx"],
                    risk=m1["risk_class"],
                    gate=m1["m1_gate_status"],
                    state=m2["steering_state"][:9],
                )
            elif event["event"] == "done":
                summary = event["summary"]

        if pbar is not None:
            pbar.close()

        if seg_info is not None:
            summary["selected_segment"] = seg_info
        summary["sensor_context"] = {
            "weather": vid_cfg.weather,
            "timeofday": vid_cfg.timeofday,
            "scene": vid_cfg.scene,
        }

        if args.export_named_dir is not None and (run_dir / "annotated.mp4").exists():
            args.export_named_dir.mkdir(parents=True, exist_ok=True)
            short_tag = "nyc_daytime_10s" if "nyc" in slug else (
                "sf_night_10s" if "francisco" in vid_path.name.lower() or "oliv" in slug else f"{slug[:24]}_10s"
            )
            named_mp4 = args.export_named_dir / f"demo_{short_tag}.mp4"
            shutil.copy2(run_dir / "annotated.mp4", named_mp4)
            summary["artifacts"]["named_video"] = str(named_mp4)

        (run_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        all_summaries.append(summary)
        print(f"\n[TAMAMLANDI] {vid_path.name}")
        print(json.dumps(summary, indent=2, ensure_ascii=False))

    batch_summary_path = args.output_dir / "batch_summary.json"
    batch_summary_path.parent.mkdir(parents=True, exist_ok=True)
    batch_summary_path.write_text(
        json.dumps({"videos": all_summaries}, indent=2, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
