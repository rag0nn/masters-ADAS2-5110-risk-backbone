"""Lokal RTX 3050 Seviye-2 Otonom Direksiyon ADAS canlı Gradio demosu (Tek Kare + Video Akışı).

Kullanım:
    PYTHONPATH=. python scripts/demo_gradio.py \
      --m1-checkpoint results/yzm5110/multimodal_mambavision_t_seed42/best.pt \
      --calibration data/m1_outputs/calibration.json \
      --lora-adapter results/yzm5109/m2_lora_qwen15b_seed42/best_adapter \
      --quantization nf4
"""

from __future__ import annotations

import argparse
from pathlib import Path

import gradio as gr
import numpy as np

from r4driveguard.inference.pipeline import DriveGuardPipeline
from r4driveguard.inference.video_runner import (
    VIDEO_EXTENSIONS,
    VideoInferenceConfig,
    slugify_video_name,
    stream_video_and_export,
)
from r4driveguard.tools.vi.video_overlay import VideoOverlayWriter, render_adas_hud

_DEFAULT_M1_CKPT = Path("results/yzm5110/multimodal_mambavision_t_seed42/best.pt")
_DEFAULT_CAL = Path("data/m1_outputs/calibration.json")
_DEFAULT_LORA = Path("results/yzm5109/m2_lora_qwen15b_seed42/best_adapter")

_STATE_BANNERS: dict[str, tuple[str, str]] = {
    "KEEP_ACTIVE": ("#15803d", "🟢 YEŞİL — KEEP_ACTIVE (Otonom Direksiyon Aktif)"),
    "CAUTION_HANDS_ON": ("#ca8a04", "🟡 SARI — CAUTION_HANDS_ON (Elleri Direksiyona Al)"),
    "DISENGAGE_TAKEOVER": ("#b91c1c", "🔴 KIRMIZI — DISENGAGE_TAKEOVER (Kontrolü Derhal Devral!)"),
}

_V2X_PRESETS: list[str] = [
    "",
    "300m ileride yol çalışması ve şerit daralması bildirildi.",
    "200m ileride zincirleme trafik kazası ve yol kapalı bildirildi.",
    "Önünüzdeki virajda gizli buzlanma ve kaygan zemin uyarısı var.",
    "İleride okul bölgesi başlıyor, hız sınırına dikkat ediniz.",
]


def _existing_or_none(path: Path | None) -> Path | None:
    return path if path is not None and path.exists() else None


def _list_preset_videos(vid_dir: Path = Path("data/vid")) -> list[str]:
    if not vid_dir.exists():
        return []
    return [
        str(p)
        for p in sorted(vid_dir.iterdir())
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    ]


def _render_status_html(
    m2_out: dict,
    m1_out: dict,
    telemetry: dict,
    progress_label: str = "",
) -> str:
    """Seviye-2 direksiyon kararını renkli HTML durum kartına dönüştürür."""
    state = m2_out["steering_state"]
    color, title = _STATE_BANNERS.get(state, ("#374151", state))
    gate = m1_out["m1_gate_status"]
    reasons = ", ".join(m1_out["m1_gate_reasons"]) or "Yok"
    prog_html = (
        f"<p style='font-size:13px;margin:0 0 6px 0;opacity:0.9;'><b>{progress_label}</b></p>"
        if progress_label
        else ""
    )
    return (
        f"<div style='padding:16px;border-radius:12px;background:{color};color:white;'>"
        f"{prog_html}"
        f"<h2 style='margin:0 0 8px 0;'>{title}</h2>"
        f"<p style='font-size:16px;margin:4px 0;'><b>Sürücü Uyarısı:</b> {m2_out['driver_alert']}</p>"
        f"<p style='font-size:14px;margin:4px 0;opacity:0.95;'><b>Gerekçe:</b> {m2_out['reason']}</p>"
        f"<hr style='border-color:rgba(255,255,255,0.3);margin:10px 0;'/>"
        f"<p style='font-size:13px;margin:0;'>"
        f"M1 Kilit: <b>{gate}</b> ({reasons}) | "
        f"M1: <b>{telemetry['m1_latency_ms']} ms</b> | "
        f"M2: <b>{telemetry['m2_latency_sec']} sn</b> ({telemetry['m2_tokens_per_sec']} tok/s) | "
        f"Peak VRAM: <b>{telemetry['peak_vram_mb']} MB</b></p></div>"
    )


def build_demo_app(
    pipeline: DriveGuardPipeline,
    video_output_root: Path = Path("results/video_inference"),
) -> gr.Blocks:
    """Tek Kare ve Canlı Video Akışı sekmeli Seviye-2 ADAS Gradio arayüzünü oluşturur."""

    def _infer_single(
        image: np.ndarray | None,
        weather: str,
        timeofday: str,
        scene: str,
        cam_corr: str,
        severity: int,
        sensor_mode: str,
        temporal_mode: str,
        vehicle_type: str,
        tire_cond: str,
        driver_mode: str,
        v2x_text: str,
        use_llm: bool,
    ):
        if image is None:
            raise gr.Error("Lütfen bir ön kamera sürüş görüntüsü yükleyin.")
        res = pipeline.run_frame(
            image_rgb=image,
            weather=weather,
            timeofday=timeofday,
            scene=scene,
            camera_corruption=cam_corr,
            corruption_severity=int(severity),
            sensor_mode=sensor_mode,
            temporal_mode=temporal_mode,
            vehicle_type=vehicle_type,
            tire_condition=tire_cond,
            driver_mode=driver_mode,
            v2x_alert_text=v2x_text,
            use_llm=use_llm,
        )
        banner = _render_status_html(res["m2_output"], res["m1_output"], res["telemetry"])
        return banner, res["processed_image"], res["m1_output"], res["m2_output"], res["telemetry"]

    def _infer_video_stream(
        preset_video: str | None,
        uploaded_video: str | None,
        frame_stride: int,
        start_sec: float,
        max_eval_frames: int,
        m2_mode: str,
        save_jpgs: bool,
        weather: str,
        timeofday: str,
        scene: str,
        cam_corr: str,
        severity: int,
        sensor_mode: str,
        vehicle_type: str,
        tire_cond: str,
        driver_mode: str,
        v2x_text: str,
        use_llm: bool,
    ):
        chosen_str = uploaded_video or preset_video
        if not chosen_str:
            raise gr.Error("Lütfen data/vid listesinden bir video seçin veya yeni bir MP4 yükleyin.")
        vid_path = Path(chosen_str)
        if not vid_path.exists():
            raise gr.Error(f"Video dosyası bulunamadı: {vid_path}")

        effective_llm = bool(use_llm and pipeline.m2_advisor is not None and m2_mode != "policy_only")
        cfg = VideoInferenceConfig(
            frame_stride=int(frame_stride),
            start_sec=float(start_sec),
            max_eval_frames=int(max_eval_frames),
            m2_mode="policy_only" if not effective_llm else m2_mode,  # type: ignore[arg-type]
            use_llm=effective_llm,
            save_frames_jpg=bool(save_jpgs),
            weather=weather,
            timeofday=timeofday,
            scene=scene,
            camera_corruption=cam_corr,
            corruption_severity=int(severity),
            sensor_mode=sensor_mode,
            vehicle_type=vehicle_type,
            tire_condition=tire_cond,
            driver_mode=driver_mode,
            v2x_alert_text=v2x_text,
        )

        run_dir = video_output_root / slugify_video_name(vid_path)
        last_banner = ""
        last_hud: np.ndarray | None = None
        last_rec: dict = {}

        for event in stream_video_and_export(
            pipeline=pipeline,
            video_path=vid_path,
            run_dir=run_dir,
            config=cfg,
            overlay_fn=render_adas_hud,
            writer_factory=VideoOverlayWriter,
        ):
            if event["event"] == "frame":
                rec = event["record"]
                hud_rgb = event["annotated_frame_rgb"]
                done_n = event["evaluated_count"]
                tot_n = event["total_expected_evals"]
                prog = (
                    f"🎬 Canlı Akış: Örneklenen Kare {done_n}/{tot_n or '?'} | "
                    f"Video Karesi #{rec['frame_idx']} (t={rec['timestamp_sec']:.2f}s) | "
                    f"M2 Kaynak: {rec['m2_source']}"
                )
                banner = _render_status_html(
                    rec["m2_output"], rec["m1_output"], rec["telemetry"], progress_label=prog
                )
                last_banner = banner
                last_hud = hud_rgb
                last_rec = rec
                yield (
                    banner,
                    hud_rgb,
                    gr.skip(),
                    gr.skip(),
                    rec,
                    gr.skip(),
                )
            elif event["event"] == "done":
                summary = event["summary"]
                art = summary["artifacts"]
                files_out = [
                    p
                    for p in (art.get("annotated_video"), art.get("frames_jsonl"), art.get("frames_csv"), art.get("summary_json"))
                    if p and Path(p).exists()
                ]
                done_banner = last_banner.replace("🎬 Canlı Akış:", "✅ Video Tamamlandı:")
                yield (
                    done_banner,
                    last_hud,
                    art.get("annotated_video"),
                    files_out,
                    last_rec,
                    summary,
                )

    preset_videos = _list_preset_videos()

    with gr.Blocks(title="DriveGuard — Seviye-2 Otonom Direksiyon ADAS") as demo:
        gr.Markdown(
            "# DriveGuard (`r4driveguard`) — Seviye-2 Otonom Direksiyon ADAS Demosu\n"
            "**M1 (`MambaVision-T + Aux MLP` + Sert Emniyet Kilidi)** $\\rightarrow$ "
            "**M2 (`Qwen2.5-1.5B` Türkçe 4-bit NF4 + LoRA + Post-LLM Safety Clamp)**"
        )

        with gr.Tabs():
            with gr.Tab("🎬 Video Akışı Analizi (data/vid & FPS Jump)"):
                with gr.Row():
                    with gr.Column(scale=1):
                        v_preset = gr.Dropdown(
                            choices=preset_videos,
                            value=preset_videos[0] if preset_videos else None,
                            label="Hazır Araç Kamerası Videoları (data/vid/)",
                        )
                        v_upload = gr.Video(
                            label="Veya Yeni Araç Kamerası Videosu Yükle (.mp4 — Seçilirse önceliklidir)",
                            sources=["upload"],
                        )
                        with gr.Row():
                            v_stride = gr.Slider(
                                1,
                                30,
                                value=3,
                                step=1,
                                label="Kare Atlama / FPS Jump (3 = 3 karede 1 gösterim)",
                            )
                            v_start_sec = gr.Number(
                                value=0.0,
                                minimum=0.0,
                                label="Başlangıç Saniyesi (sn)",
                            )
                            v_max_frames = gr.Number(
                                value=60,
                                precision=0,
                                minimum=0,
                                label="Maks. Örnek Kare (0 = Tümü)",
                            )
                        with gr.Row():
                            v_m2_mode = gr.Dropdown(
                                choices=["event_driven", "every_sampled_frame", "policy_only"],
                                value="event_driven" if pipeline.m2_advisor is not None else "policy_only",
                                label="M2 Çalışma Modu",
                            )
                            v_save_jpg = gr.Checkbox(
                                value=False,
                                label="Kareleri Ayrı JPG Olarak da Kaydet (frames/)",
                            )
                        with gr.Row():
                            v_weather = gr.Dropdown(
                                ["clear", "overcast", "rainy", "snowy", "foggy", "MISSING"],
                                value="clear",
                                label="Hava Sensörü",
                            )
                            v_time = gr.Dropdown(
                                ["daytime", "dawn/dusk", "night", "MISSING"],
                                value="daytime",
                                label="Saat Sensörü",
                            )
                            v_scene = gr.Dropdown(
                                ["city street", "highway", "residential", "tunnel", "MISSING"],
                                value="city street",
                                label="Yol / Sahne",
                            )
                        with gr.Row():
                            v_cam_corr = gr.Dropdown(
                                ["none", "black_frame", "fog", "motion_blur", "low_light", "occlusion"],
                                value="none",
                                label="Canlı Kamera Bozulma Enjeksiyonu",
                            )
                            v_sev = gr.Slider(1, 5, value=5, step=1, label="Bozulma Şiddeti")
                            v_sens_mode = gr.Dropdown(
                                ["normal", "all_missing", "partial_missing", "conflict_day_to_night_fog"],
                                value="normal",
                                label="Sensör Stres Testi",
                            )
                        with gr.Row():
                            v_veh = gr.Dropdown(["sedan", "suv", "heavy_truck"], value="sedan", label="Araç")
                            v_tire = gr.Dropdown(["standard", "winter", "worn_summer"], value="standard", label="Lastik")
                            v_drv = gr.Dropdown(["normal", "novice", "fatigued"], value="normal", label="Sürücü")
                        v_v2x = gr.Dropdown(
                            choices=_V2X_PRESETS,
                            value="",
                            allow_custom_value=True,
                            label="Canlı Türkçe V2X / Navigasyon Uyarısı",
                        )
                        v_use_llm = gr.Checkbox(
                            value=pipeline.m2_advisor is not None,
                            label="M2 LLM (Qwen2.5-1.5B) Kullan",
                        )
                        v_run_btn = gr.Button(
                            "🎬 Videoyu Başlat (Canlı HUD Akışı + MP4/JSONL/CSV Kaydet)",
                            variant="primary",
                        )

                    with gr.Column(scale=1):
                        v_status_html = gr.HTML(label="Canlı Direksiyon Kararı")
                        v_live_img = gr.Image(
                            label="Canlı İşlenen Kare (ADAS HUD Katmanlı — 3 Karede Bir Güncellenir)",
                            type="numpy",
                        )
                        v_out_video = gr.Video(label="Tamamlanan HUD'lu Çıktı Videosu (annotated.mp4)")
                        v_out_files = gr.Files(
                            label="Kaydedilen Çıktı Dosyaları (annotated.mp4, frames.jsonl, frames.csv, summary.json)"
                        )
                        with gr.Accordion("Son İşlenen Kare Tam JSON Kaydı (M1 + M2)", open=False):
                            v_frame_json = gr.JSON(label="Son Kare Kaydı")
                        with gr.Accordion("Video Genel Özet İstatistikleri (summary.json)", open=True):
                            v_summary_json = gr.JSON(label="Video Özeti")

                v_run_btn.click(
                    fn=_infer_video_stream,
                    inputs=[
                        v_preset, v_upload, v_stride, v_start_sec, v_max_frames, v_m2_mode, v_save_jpg,
                        v_weather, v_time, v_scene, v_cam_corr, v_sev, v_sens_mode,
                        v_veh, v_tire, v_drv, v_v2x, v_use_llm,
                    ],
                    outputs=[
                        v_status_html, v_live_img, v_out_video, v_out_files, v_frame_json, v_summary_json
                    ],
                )

            with gr.Tab("🖼️ Tek Kare Analizi"):
                with gr.Row():
                    with gr.Column(scale=1):
                        img_in = gr.Image(label="Ön Kamera Görüntüsü (RGB)", type="numpy")
                        with gr.Row():
                            weather = gr.Dropdown(
                                ["clear", "overcast", "rainy", "snowy", "foggy", "MISSING"],
                                value="clear",
                                label="Hava Sensörü",
                            )
                            timeofday = gr.Dropdown(
                                ["daytime", "dawn/dusk", "night", "MISSING"],
                                value="daytime",
                                label="Saat Sensörü",
                            )
                            scene = gr.Dropdown(
                                ["highway", "city street", "residential", "tunnel", "MISSING"],
                                value="highway",
                                label="Yol / Sahne",
                            )
                        with gr.Row():
                            cam_corr = gr.Dropdown(
                                ["none", "black_frame", "fog", "motion_blur", "low_light", "occlusion"],
                                value="none",
                                label="Kamera Bozulma Testi",
                            )
                            severity = gr.Slider(1, 5, value=5, step=1, label="Bozulma Şiddeti")
                        with gr.Row():
                            sensor_mode = gr.Dropdown(
                                ["normal", "all_missing", "partial_missing", "conflict_day_to_night_fog"],
                                value="normal",
                                label="Yardımcı Sensör Stres Testi",
                            )
                            temporal_mode = gr.Dropdown(
                                ["stable", "gradual_rise", "single_frame_flicker"],
                                value="stable",
                                label="3-Kare Geçmiş Simülasyonu",
                            )
                        with gr.Row():
                            vehicle_type = gr.Dropdown(
                                ["sedan", "suv", "heavy_truck"], value="sedan", label="Araç"
                            )
                            tire_cond = gr.Dropdown(
                                ["standard", "winter", "worn_summer"], value="standard", label="Lastik"
                            )
                            driver_mode = gr.Dropdown(
                                ["normal", "novice", "fatigued"], value="normal", label="Sürücü"
                            )
                        v2x_text = gr.Dropdown(
                            choices=_V2X_PRESETS,
                            value="",
                            allow_custom_value=True,
                            label="Canlı Türkçe V2X / Navigasyon Uyarısı",
                        )
                        use_llm = gr.Checkbox(
                            value=pipeline.m2_advisor is not None, label="M2 LLM (Qwen2.5-1.5B) Kullan"
                        )
                        run_btn = gr.Button("Analiz Et (M1 -> M2)", variant="primary")

                    with gr.Column(scale=1):
                        status_html = gr.HTML(label="Direksiyon Kararı")
                        proc_img = gr.Image(label="M1'e Giren İşlenmiş Kare", type="numpy")
                        with gr.Accordion("M1 Algı & Sert Emniyet Kilidi JSON", open=False):
                            m1_json = gr.JSON(label="M1Output")
                        with gr.Accordion("M2 Yapılandırılmış Karar JSON & Donanım", open=True):
                            m2_json = gr.JSON(label="M2Output")
                            tel_json = gr.JSON(label="Peak VRAM & Gecikme")

                run_btn.click(
                    fn=_infer_single,
                    inputs=[
                        img_in, weather, timeofday, scene, cam_corr, severity,
                        sensor_mode, temporal_mode, vehicle_type, tire_cond, driver_mode,
                        v2x_text, use_llm,
                    ],
                    outputs=[status_html, proc_img, m1_json, m2_json, tel_json],
                )

                sample_dir = Path("sample_data")
                sample_imgs = (
                    sorted(
                        [p for p in sample_dir.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
                    )
                    if sample_dir.exists()
                    else []
                )
                if sample_imgs:
                    gr.Examples(
                        label="Hazır Örnek Sürüş Kareleri (sample_data/)",
                        examples=[[str(p)] for p in sample_imgs[:10]],
                        inputs=[img_in],
                    )
    return demo


def main() -> None:
    """Gradio demosunu yapılandırma ve eğitilmiş ağırlıklarla başlatır."""
    parser = argparse.ArgumentParser(description="DriveGuard Seviye-2 ADAS Canlı Gradio Demosu.")
    parser.add_argument("--m1-config", type=Path, default=Path("configs/m1_base.yaml"))
    parser.add_argument("--m2-config", type=Path, default=Path("configs/m2_llm.yaml"))
    parser.add_argument("--m1-checkpoint", type=Path, default=_DEFAULT_M1_CKPT)
    parser.add_argument("--calibration", type=Path, default=_DEFAULT_CAL)
    parser.add_argument("--lora-adapter", type=Path, default=_DEFAULT_LORA)
    parser.add_argument("--quantization", choices=["nf4", "int8", "fp16"], default="int8")
    parser.add_argument("--no-llm", action="store_true", help="LLM yüklemeden hızlı M1+politika testi.")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    pipeline = DriveGuardPipeline(
        m1_config_path=args.m1_config,
        m1_checkpoint_path=_existing_or_none(args.m1_checkpoint),
        calibration_path=_existing_or_none(args.calibration),
        m2_config_path=args.m2_config,
        lora_adapter_path=_existing_or_none(args.lora_adapter),
        load_llm=not args.no_llm,
        quantization=args.quantization,
    )
    demo = build_demo_app(pipeline)
    demo.launch(server_name="0.0.0.0", server_port=args.port)


if __name__ == "__main__":
    main()
