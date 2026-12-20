"""Gerçek sürüş videoları üzerinde kare atlamalı (FPS jump) M1 -> M2 çıkarım motoru.

Özellikler:
- `frame_stride` (varsayılan `3`): Her N karede bir M1 + M2 değerlendirmesi yapar.
- Gerçek 3-kare zamansal izleyici (`VideoTemporalTracker`): Tekil kare simülasyonu yerine
  videonun gerçek ardışık `(t-2, t-1, t)` risk geçmişinden `risk_delta` ve `flicker_flag` üretir.
- 3 farklı M2 çalışma modu:
  * `event_driven` (önerilen): Durum değişimlerinde ve periyodik yenilemelerde gerçek M2 LLM
    (`Qwen2.5-1.5B`) çalıştırır; ara karelerde durum-tutarlı LLM önbelleği + anlık
    `apply_post_llm_safety_clamp` refleks kilidi uygular.
  * `every_sampled_frame`: Örneklenen her karede M2 LLM çağırır.
  * `policy_only`: M2 deterministik güvenlik politikası ile yüksek hızlı çalışır.
- Kare bazlı tüm çıktıları `frames.jsonl`, `frames.csv` ve `summary.json` olarak kaydeder.
"""

from __future__ import annotations

import csv
import json
import re
import time
from collections import Counter, deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from PIL import Image

from r4driveguard.constants import IDX_TO_RISK_CLASS
from r4driveguard.data.corruptions import apply_camera_corruption, corrupt_sensor_context
from r4driveguard.data.m2_dataset import derive_deterministic_m2_target
from r4driveguard.inference.pipeline import DriveGuardPipeline
from r4driveguard.models.llm_advisor import apply_post_llm_safety_clamp
from r4driveguard.schemas import (
    M1Output,
    M2Input,
    M2Output,
    RiskClass,
    SensorContext,
    TemporalFrame,
    VehicleDriverProfile,
)
from r4driveguard.tools.profiling import get_peak_vram_mb, reset_peak_vram

M2VideoMode = Literal["event_driven", "every_sampled_frame", "policy_only"]
VIDEO_EXTENSIONS: frozenset[str] = frozenset({".mp4", ".avi", ".mov", ".mkv", ".webm"})


def slugify_video_name(video_path: Path, max_len: int = 56) -> str:
    """Video dosya adını güvenli ve okunabilir bir çıktı klasör adına dönüştürür."""
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", video_path.stem.lower()).strip("_")
    return (cleaned[:max_len].rstrip("_")) or "video"


def discover_videos(input_path: Path) -> list[Path]:
    """Tek bir video dosyasını veya klasör altındaki tüm video dosyalarını bulur."""
    if not input_path.exists():
        raise FileNotFoundError(f"Video girdi yolu bulunamadı: {input_path}")
    if input_path.is_file():
        return [input_path]
    videos = sorted(
        p for p in input_path.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    )
    if not videos:
        raise FileNotFoundError(f"Klasörde desteklenen video bulunamadı: {input_path}")
    return videos


class VideoTemporalTracker:
    """Gerçek video akışında son 3 değerlendirilen karenin (t-2, t-1, t) risk geçmişini izler."""

    def __init__(self, flicker_delta_threshold: float = 0.35) -> None:
        self.flicker_delta_threshold = float(flicker_delta_threshold)
        self._history: deque[tuple[RiskClass, float]] = deque(maxlen=3)

    def update(self, risk_class: RiskClass, risk_score: float) -> tuple[list[TemporalFrame], float, bool]:
        """Yeni kare skorunu pencereye ekler; `(temporal_window, risk_delta, flicker_flag)` döndürür."""
        score_clamped = float(np.clip(risk_score, 0.0, 1.0))
        self._history.append((risk_class, score_clamped))
        items = list(self._history)

        if len(items) == 1:
            frames = [
                TemporalFrame(step="t", risk_class=items[0][0], risk_score=round(items[0][1], 3))
            ]
            return frames, 0.0, False

        if len(items) == 2:
            frames = [
                TemporalFrame(step="t-1", risk_class=items[0][0], risk_score=round(items[0][1], 3)),
                TemporalFrame(step="t", risk_class=items[1][0], risk_score=round(items[1][1], 3)),
            ]
            delta = float(round(items[1][1] - items[0][1], 3))
            return frames, delta, False

        (c_t2, s_t2), (c_t1, s_t1), (c_t, s_t) = items
        frames = [
            TemporalFrame(step="t-2", risk_class=c_t2, risk_score=round(s_t2, 3)),
            TemporalFrame(step="t-1", risk_class=c_t1, risk_score=round(s_t1, 3)),
            TemporalFrame(step="t", risk_class=c_t, risk_score=round(s_t, 3)),
        ]
        risk_delta = float(round(s_t - s_t1, 3))
        flicker_flag = bool(
            (s_t - s_t1) >= self.flicker_delta_threshold and abs(s_t1 - s_t2) < 0.10
        )
        return frames, risk_delta, flicker_flag


@dataclass
class VideoInferenceConfig:
    """Video akışı M1 -> M2 çıkarım ve kayıt parametreleri."""

    frame_stride: int = 3
    start_sec: float = 0.0
    max_eval_frames: int = 0
    m2_mode: M2VideoMode = "event_driven"
    m2_refresh_evals: int = 15
    m2_cooldown_evals: int = 5
    use_llm: bool = True
    save_frames_jpg: bool = False
    weather: str = "clear"
    timeofday: str = "daytime"
    scene: str = "city street"
    camera_corruption: str = "none"
    corruption_severity: int = 5
    sensor_mode: str = "normal"
    vehicle_type: str = "sedan"
    tire_condition: str = "standard"
    driver_mode: str = "normal"
    v2x_alert_text: str = ""


def read_video_metadata(video_path: Path) -> dict[str, Any]:
    """OpenCV ile video çözünürlük, FPS ve toplam kare bilgisini okur."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Video dosyası açılamadı: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if fps <= 0.0 or np.isnan(fps):
        fps = 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap.release()
    return {
        "video_path": str(video_path),
        "fps": round(fps, 3),
        "total_frames": total_frames,
        "width": width,
        "height": height,
        "duration_sec": round(total_frames / max(fps, 1e-6), 2),
    }


def _m1_state_key(m1_out: M1Output) -> tuple[Any, ...]:
    """Olay-tabanlı M2 LLM önbelleklemesi için ayrık M1 durum imzasını üretir."""
    return (
        m1_out.risk_class,
        m1_out.m1_gate_status,
        tuple(m1_out.m1_gate_reasons),
        m1_out.flicker_flag,
        m1_out.modality_conflict_flag,
        m1_out.aux_status,
    )


def iter_video_predictions(
    pipeline: DriveGuardPipeline,
    video_path: Path,
    config: VideoInferenceConfig,
) -> Iterator[dict[str, Any]]:
    """Videoyu `frame_stride` adımlarla tarayarak her örneklenen kare için M1+M2 sonucu üretir."""
    stride = max(1, int(config.frame_stride))
    flicker_thr = float(
        pipeline.m1_cfg.get("safety_lock", {}).get("flicker_delta_threshold", 0.35)
    )
    tracker = VideoTemporalTracker(flicker_delta_threshold=flicker_thr)

    base_ctx = SensorContext(
        weather=config.weather,
        timeofday=config.timeofday,
        scene=config.scene,
    )
    ctx = (
        corrupt_sensor_context(base_ctx, mode=config.sensor_mode)
        if config.sensor_mode != "normal"
        else base_ctx
    )
    profile = VehicleDriverProfile(
        vehicle_type=config.vehicle_type,  # type: ignore[arg-type]
        tire_condition=config.tire_condition,  # type: ignore[arg-type]
        driver_mode=config.driver_mode,  # type: ignore[arg-type]
    )

    llm_available = bool(config.use_llm and pipeline.m2_advisor is not None)
    effective_m2_mode: M2VideoMode = (
        "policy_only" if not llm_available else config.m2_mode
    )

    llm_state_cache: dict[tuple[Any, ...], M2Output] = {}
    prev_state_key: tuple[Any, ...] | None = None
    last_llm_step = -10**6

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Video açılamadı: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if fps <= 0.0 or np.isnan(fps):
        fps = 30.0

    reset_peak_vram()
    start_frame = max(0, int(round(max(0.0, float(config.start_sec)) * fps)))
    if start_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    frame_idx = start_frame
    eval_step = 0

    try:
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break

            if (frame_idx - start_frame) % stride != 0:
                frame_idx += 1
                continue

            raw_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            proc_rgb = raw_rgb.copy()
            if config.camera_corruption != "none":
                proc_rgb = apply_camera_corruption(
                    proc_rgb,
                    corruption_type=config.camera_corruption,
                    severity=int(config.corruption_severity),
                    rng=np.random.default_rng(42 + frame_idx),
                )

            f_probs, c_probs, a_probs, m1_ms = pipeline._run_m1_forward(proc_rgb, ctx)
            pred_cls: RiskClass = IDX_TO_RISK_CLASS[int(np.argmax(f_probs))]  # type: ignore[assignment]
            expected_risk = float(0.5 * f_probs[1] + 1.0 * f_probs[2])
            frames_win, risk_delta, flicker_flag = tracker.update(pred_cls, expected_risk)

            sample_id = f"{video_path.stem}_f{frame_idx:06d}"
            m1_out = pipeline.safety_lock.build_m1_output(
                sample_id=sample_id,
                image_rgb=proc_rgb,
                fusion_probs=f_probs,
                camera_only_probs=c_probs,
                aux_only_probs=a_probs,
                sensor_context=ctx,
                temporal_window=frames_win,
                risk_delta=risk_delta,
                flicker_flag=flicker_flag,
            )

            m2_in = M2Input(
                m1_output=m1_out,
                sensor_context=ctx,
                vehicle_profile=profile,
                v2x_alert_text=config.v2x_alert_text,
            )

            state_key = _m1_state_key(m1_out)
            if effective_m2_mode == "every_sampled_frame":
                assert pipeline.m2_advisor is not None
                llm_res = pipeline.m2_advisor.predict(m2_in)
                final_m2 = llm_res["final_output"]
                m2_latency_s = float(llm_res["latency_sec"])
                m2_tps = float(llm_res["tokens_per_sec"])
                json_valid = bool(llm_res["json_valid"])
                m2_source = "llm_fresh"
                llm_state_cache[state_key] = final_m2
                last_llm_step = eval_step
            elif effective_m2_mode == "event_driven":
                assert pipeline.m2_advisor is not None
                unseen_state = state_key not in llm_state_cache
                transition_ready = (
                    state_key != prev_state_key
                    and (eval_step - last_llm_step) >= max(1, config.m2_cooldown_evals)
                )
                refresh_due = (eval_step - last_llm_step) >= max(1, config.m2_refresh_evals)
                if unseen_state or transition_ready or refresh_due:
                    llm_res = pipeline.m2_advisor.predict(m2_in)
                    final_m2 = llm_res["final_output"]
                    m2_latency_s = float(llm_res["latency_sec"])
                    m2_tps = float(llm_res["tokens_per_sec"])
                    json_valid = bool(llm_res["json_valid"])
                    m2_source = "llm_fresh"
                    llm_state_cache[state_key] = final_m2
                    last_llm_step = eval_step
                else:
                    cached = llm_state_cache[state_key]
                    final_m2 = apply_post_llm_safety_clamp(m2_in, cached)
                    m2_latency_s = 0.0
                    m2_tps = 0.0
                    json_valid = True
                    m2_source = "llm_cached"
            else:
                t0 = time.perf_counter()
                policy_out = derive_deterministic_m2_target(m2_in)
                final_m2 = apply_post_llm_safety_clamp(m2_in, policy_out)
                m2_latency_s = round(time.perf_counter() - t0, 4)
                m2_tps = 0.0
                json_valid = True
                m2_source = "policy"

            prev_state_key = state_key
            timestamp_sec = round(frame_idx / max(fps, 1e-6), 3)

            yield {
                "frame_idx": frame_idx,
                "eval_step": eval_step,
                "timestamp_sec": timestamp_sec,
                "frame_stride": stride,
                "processed_frame_rgb": proc_rgb,
                "m1_output": m1_out.model_dump(),
                "m2_output": final_m2.model_dump(),
                "m2_source": m2_source,
                "sensor_context": ctx.model_dump(),
                "vehicle_profile": profile.model_dump(),
                "v2x_alert_text": config.v2x_alert_text,
                "telemetry": {
                    "m1_latency_ms": m1_ms,
                    "m2_latency_sec": m2_latency_s,
                    "m2_tokens_per_sec": m2_tps,
                    "m2_json_valid": json_valid,
                    "peak_vram_mb": get_peak_vram_mb(),
                },
            }

            eval_step += 1
            frame_idx += 1
            if config.max_eval_frames > 0 and eval_step >= config.max_eval_frames:
                break
    finally:
        cap.release()


_CSV_COLUMNS: tuple[str, ...] = (
    "frame_idx",
    "eval_step",
    "timestamp_sec",
    "m1_risk_class",
    "m1_risk_score",
    "p_low",
    "p_medium",
    "p_high",
    "visual_entropy",
    "quality_flag",
    "blur_score",
    "mean_brightness",
    "aux_status",
    "modality_conflict_score",
    "modality_conflict_flag",
    "risk_delta",
    "flicker_flag",
    "m1_gate_status",
    "m1_gate_reasons",
    "m2_steering_state",
    "m2_source",
    "escalated_by_context",
    "driver_alert",
    "m1_latency_ms",
    "m2_latency_sec",
    "peak_vram_mb",
)


def _flatten_record_for_csv(rec: dict[str, Any]) -> dict[str, Any]:
    """Kare kaydını tablo/Excel analizi için düz CSV satırına dönüştürür."""
    m1 = rec["m1_output"]
    m2 = rec["m2_output"]
    tel = rec["telemetry"]
    iq = m1["image_quality"]
    probs = m1["risk_probs"]
    return {
        "frame_idx": rec["frame_idx"],
        "eval_step": rec["eval_step"],
        "timestamp_sec": rec["timestamp_sec"],
        "m1_risk_class": m1["risk_class"],
        "m1_risk_score": m1["risk_score"],
        "p_low": probs["LOW"],
        "p_medium": probs["MEDIUM"],
        "p_high": probs["HIGH"],
        "visual_entropy": m1["visual_entropy"],
        "quality_flag": iq["quality_flag"],
        "blur_score": iq["blur_score"],
        "mean_brightness": iq["mean_brightness"],
        "aux_status": m1["aux_status"],
        "modality_conflict_score": m1["modality_conflict_score"],
        "modality_conflict_flag": m1["modality_conflict_flag"],
        "risk_delta": m1["risk_delta"],
        "flicker_flag": m1["flicker_flag"],
        "m1_gate_status": m1["m1_gate_status"],
        "m1_gate_reasons": "|".join(m1["m1_gate_reasons"]),
        "m2_steering_state": m2["steering_state"],
        "m2_source": rec["m2_source"],
        "escalated_by_context": m2["escalated_by_context"],
        "driver_alert": m2["driver_alert"],
        "m1_latency_ms": tel["m1_latency_ms"],
        "m2_latency_sec": tel["m2_latency_sec"],
        "peak_vram_mb": tel["peak_vram_mb"],
    }


def stream_video_and_export(
    pipeline: DriveGuardPipeline,
    video_path: Path,
    run_dir: Path,
    config: VideoInferenceConfig,
    overlay_fn: Callable[[np.ndarray, dict[str, Any]], np.ndarray] | None = None,
    writer_factory: Callable[[Path, float, int, int], Any] | None = None,
) -> Iterator[dict[str, Any]]:
    """Videoyu adım adım işler, anlık kare/HUD çıktısını `yield` eder ve diske kaydeder.

    Kaydedilen dosyalar (`run_dir/`):
    - `annotated.mp4` (`writer_factory` verilmişse)
    - `frames.jsonl` (kare bazlı tam M1+M2 JSON kayıtları)
    - `frames.csv` (kare bazlı düz tablo)
    - `summary.json` (video genel istatistikleri ve donanım özeti)
    - `frames/frame_XXXXXX.jpg` (`config.save_frames_jpg=True` ise)
    """
    meta = read_video_metadata(video_path)
    run_dir.mkdir(parents=True, exist_ok=True)
    frames_img_dir = run_dir / "frames"
    if config.save_frames_jpg:
        frames_img_dir.mkdir(parents=True, exist_ok=True)

    stride = max(1, int(config.frame_stride))
    out_fps = max(1.0, float(meta["fps"]) / stride)
    video_out_path = run_dir / "annotated.mp4"
    jsonl_path = run_dir / "frames.jsonl"
    csv_path = run_dir / "frames.csv"
    summary_path = run_dir / "summary.json"

    writer = (
        writer_factory(video_out_path, out_fps, int(meta["width"]), int(meta["height"]))
        if writer_factory is not None
        else None
    )

    risk_counter: Counter[str] = Counter()
    gate_counter: Counter[str] = Counter()
    state_counter: Counter[str] = Counter()
    source_counter: Counter[str] = Counter()
    flicker_count = 0
    conflict_count = 0
    m1_latencies: list[float] = []
    m2_fresh_latencies: list[float] = []
    max_vram = 0.0
    evaluated_count = 0

    start_frame = max(0, int(round(max(0.0, float(config.start_sec)) * float(meta["fps"]))))
    remaining_frames = max(0, int(meta["total_frames"]) - start_frame)
    total_expected_evals = (
        (remaining_frames + stride - 1) // stride if remaining_frames > 0 else 0
    )
    if config.max_eval_frames > 0 and total_expected_evals > 0:
        total_expected_evals = min(total_expected_evals, config.max_eval_frames)

    try:
        with (
            jsonl_path.open("w", encoding="utf-8") as jf,
            csv_path.open("w", encoding="utf-8", newline="") as cf,
        ):
            csv_writer = csv.DictWriter(cf, fieldnames=list(_CSV_COLUMNS))
            csv_writer.writeheader()

            for rec in iter_video_predictions(pipeline, video_path, config):
                proc_rgb = rec.pop("processed_frame_rgb")
                hud_rgb = overlay_fn(proc_rgb, rec) if overlay_fn is not None else proc_rgb

                if writer is not None:
                    writer.write_rgb(hud_rgb)
                if config.save_frames_jpg:
                    jpg_path = frames_img_dir / f"frame_{rec['frame_idx']:06d}.jpg"
                    Image.fromarray(hud_rgb).save(jpg_path, quality=92)

                jf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                jf.flush()
                csv_writer.writerow(_flatten_record_for_csv(rec))
                cf.flush()

                m1 = rec["m1_output"]
                m2 = rec["m2_output"]
                tel = rec["telemetry"]

                risk_counter[m1["risk_class"]] += 1
                gate_counter[m1["m1_gate_status"]] += 1
                state_counter[m2["steering_state"]] += 1
                source_counter[rec["m2_source"]] += 1
                flicker_count += int(bool(m1["flicker_flag"]))
                conflict_count += int(bool(m1["modality_conflict_flag"]))
                m1_latencies.append(float(tel["m1_latency_ms"]))
                if rec["m2_source"] == "llm_fresh":
                    m2_fresh_latencies.append(float(tel["m2_latency_sec"]))
                max_vram = max(max_vram, float(tel["peak_vram_mb"]))
                evaluated_count += 1

                yield {
                    "event": "frame",
                    "record": rec,
                    "annotated_frame_rgb": hud_rgb,
                    "evaluated_count": evaluated_count,
                    "total_expected_evals": total_expected_evals,
                }
    finally:
        if writer is not None:
            writer.close()

    n = max(1, evaluated_count)
    summary = {
        "video_name": video_path.name,
        "video_metadata": meta,
        "frame_stride": stride,
        "output_video_fps": round(out_fps, 3),
        "evaluated_frames": evaluated_count,
        "m1_risk_distribution": dict(risk_counter),
        "m1_gate_distribution": dict(gate_counter),
        "hard_disengage_rate_pct": round(100.0 * gate_counter["HARD_DISENGAGE"] / n, 2),
        "m2_steering_distribution": dict(state_counter),
        "m2_source_distribution": dict(source_counter),
        "flicker_frames": flicker_count,
        "conflict_frames": conflict_count,
        "mean_m1_latency_ms": round(float(np.mean(m1_latencies)) if m1_latencies else 0.0, 2),
        "mean_m2_fresh_latency_sec": round(
            float(np.mean(m2_fresh_latencies)) if m2_fresh_latencies else 0.0, 3
        ),
        "peak_vram_mb": round(max_vram, 2),
        "artifacts": {
            "annotated_video": str(video_out_path) if writer is not None else None,
            "frames_jsonl": str(jsonl_path),
            "frames_csv": str(csv_path),
            "summary_json": str(summary_path),
            "frames_jpg_dir": str(frames_img_dir) if config.save_frames_jpg else None,
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    yield {"event": "done", "summary": summary}


def run_video_to_disk(
    pipeline: DriveGuardPipeline,
    video_path: Path,
    run_dir: Path,
    config: VideoInferenceConfig,
    overlay_fn: Callable[[np.ndarray, dict[str, Any]], np.ndarray] | None = None,
    writer_factory: Callable[[Path, float, int, int], Any] | None = None,
) -> dict[str, Any]:
    """`stream_video_and_export` akışını sonuna kadar çalıştırıp özet sözlüğü döndürür."""
    summary: dict[str, Any] = {}
    for item in stream_video_and_export(
        pipeline=pipeline,
        video_path=video_path,
        run_dir=run_dir,
        config=config,
        overlay_fn=overlay_fn,
        writer_factory=writer_factory,
    ):
        if item["event"] == "done":
            summary = item["summary"]
    return summary
