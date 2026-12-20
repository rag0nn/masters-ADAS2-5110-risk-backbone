"""Seviye-2 ADAS video HUD (Heads-Up Display) çizimi ve H.264 MP4 dışa aktarım araçları.

Hesaplama ile görselleştirme ayrımı kuralı (`GEMINI.md`) gereği bu modül hiçbir model
çıkarımı yapmaz; yalnızca `video_runner.py` tarafından üretilen yapılandırılmış kare
kayıtlarını (`dict`) RGB karelerin üzerine Türkçe karakter destekli olarak basar.
"""

from __future__ import annotations

import shutil
import subprocess
from functools import lru_cache
from pathlib import Path
import re
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Direksiyon durumuna göre RGBA tema renkleri
_STATE_COLORS: dict[str, tuple[int, int, int]] = {
    "KEEP_ACTIVE": (21, 128, 61),         # Zümrüt yeşili
    "CAUTION_HANDS_ON": (202, 138, 4),    # Kehribar sarısı
    "DISENGAGE_TAKEOVER": (185, 28, 28),  # Koyu kırmızı
}

_STATE_TITLES_TR: dict[str, str] = {
    "KEEP_ACTIVE": "KEEP_ACTIVE — OTONOM DİREKSİYON AKTİF",
    "CAUTION_HANDS_ON": "CAUTION_HANDS_ON — ELLER DİREKSİYONDA HAZIR OL",
    "DISENGAGE_TAKEOVER": "DISENGAGE_TAKEOVER — KONTROLÜ DERHAL DEVRAL!",
}

_RISK_COLORS: dict[str, tuple[int, int, int]] = {
    "LOW": (34, 197, 94),
    "MEDIUM": (234, 179, 8),
    "HIGH": (239, 68, 68),
}

_CANDIDATE_FONTS_BOLD: tuple[str, ...] = (
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/ubuntu/Ubuntu-B.ttf",
)

_CANDIDATE_FONTS_REGULAR: tuple[str, ...] = (
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/ubuntu/Ubuntu-R.ttf",
)


@lru_cache(maxsize=32)
def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Türkçe UTF-8 destekli sistem TrueType fontunu yükler; bulunamazsa varsayılana düşer."""
    candidates = _CANDIDATE_FONTS_BOLD if bold else _CANDIDATE_FONTS_REGULAR
    for font_path in candidates:
        if Path(font_path).exists():
            return ImageFont.truetype(font_path, size=max(10, size))
    return ImageFont.load_default()


_HUD_SAFE_CHARS_RE = re.compile(r"[^\x20-\x7E\u00A0-\u024F—–…•]")


def _clean_hud_text(text: str) -> str:
    """Fontta kutucuk (tofu) üretebilecek Latin/Türkçe dışı bozuk token karakterlerini temizler."""
    cleaned = _HUD_SAFE_CHARS_RE.sub("", text)
    return re.sub(r"\s+", " ", cleaned).strip()


def _wrap_text(text: str, max_chars: int, max_lines: int = 2) -> list[str]:
    """Uzun Türkçe açıklama metnini kelime sınırlarından satırlara böler."""
    words = _clean_hud_text(text).split()
    if not words:
        return [""]
    lines: list[str] = []
    current = words[0]
    for word in words[1:]:
        if len(current) + 1 + len(word) <= max_chars:
            current = f"{current} {word}"
        else:
            lines.append(current)
            current = word
            if len(lines) >= max_lines - 1:
                break
    used_words = sum(len(line.split()) for line in lines) + len(current.split())
    if used_words < len(words):
        remaining = " ".join(words[used_words:])
        combined = f"{current} {remaining}"
        if len(combined) > max_chars:
            current = combined[: max(1, max_chars - 1)].rstrip() + "…"
        else:
            current = combined
    lines.append(current)
    return lines[:max_lines]


def render_adas_hud(frame_rgb: np.ndarray, record: dict[str, Any]) -> np.ndarray:
    """Tek bir RGB video karesinin üzerine M1 + M2 Seviye-2 ADAS HUD katmanını çizer.

    Parametreler:
        frame_rgb: `(H, W, 3)` boyutlu `uint8` RGB görüntü dizisi.
        record: `video_runner` tarafından üretilen kare tahmin sözlüğü.

    Döndürür:
        Üzerine yarı-saydam ADAS bilgi panelleri basılmış `(H, W, 3)` `uint8` RGB görüntü.
    """
    h, w = frame_rgb.shape[:2]
    scale = max(0.55, min(1.35, w / 1280.0))

    base_img = Image.fromarray(frame_rgb).convert("RGBA")
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    f_title = _load_font(int(20 * scale), bold=True)
    f_alert = _load_font(int(17 * scale), bold=True)
    f_body = _load_font(int(14 * scale), bold=False)
    f_small_b = _load_font(int(13 * scale), bold=True)
    f_small = _load_font(int(13 * scale), bold=False)

    m1 = record["m1_output"]
    m2 = record["m2_output"]
    tel = record["telemetry"]
    ctx = record.get("sensor_context", {})

    state = str(m2["steering_state"])
    accent_rgb = _STATE_COLORS.get(state, (55, 65, 81))
    state_title = _STATE_TITLES_TR.get(state, state)

    pad = int(14 * scale)
    top_h = int(116 * scale)

    # 1. Üst Durum Bandı (M2 Direksiyon Kararı + Türkçe Sürücü Uyarısı)
    draw.rounded_rectangle(
        [(pad, pad), (w - pad, pad + top_h)],
        radius=int(10 * scale),
        fill=(15, 23, 42, 212),
        outline=(*accent_rgb, 240),
        width=max(2, int(2 * scale)),
    )
    # Sol durum renk şeridi
    draw.rounded_rectangle(
        [(pad, pad), (pad + int(12 * scale), pad + top_h)],
        radius=int(6 * scale),
        fill=(*accent_rgb, 255),
    )

    x_text = pad + int(24 * scale)
    y_cur = pad + int(10 * scale)

    # Durum rozeti
    draw.text((x_text, y_cur), state_title, font=f_title, fill=(255, 255, 255, 255))

    # Sağ üst kare / zaman / kaynak etiketi
    frame_idx = int(record.get("frame_idx", 0))
    ts_sec = float(record.get("timestamp_sec", 0.0))
    stride = int(record.get("frame_stride", 1))
    m2_src = str(record.get("m2_source", "policy"))
    clamp_tag = " | CLAMP:HARD_LOCK" if m1["m1_gate_status"] == "HARD_DISENGAGE" else ""
    meta_str = f"Kare #{frame_idx:04d} | t={ts_sec:05.2f}s | Adım:{stride}x | M2:{m2_src}{clamp_tag}"
    meta_bbox = draw.textbbox((0, 0), meta_str, font=f_small_b)
    meta_w = meta_bbox[2] - meta_bbox[0]
    draw.text(
        (max(x_text, w - pad - meta_w - int(14 * scale)), y_cur + int(3 * scale)),
        meta_str,
        font=f_small_b,
        fill=(203, 213, 225, 255),
    )

    y_cur += int(30 * scale)
    alert_text = _clean_hud_text(f"Uyarı: {m2['driver_alert']}")
    draw.text((x_text, y_cur), alert_text, font=f_alert, fill=(254, 240, 138, 255))

    y_cur += int(24 * scale)
    max_chars = max(48, int((w - 2 * pad - 40 * scale) / max(7.2 * scale, 4.0)))
    for line in _wrap_text(f"Gerekçe: {m2['reason']}", max_chars=max_chars, max_lines=2):
        draw.text((x_text, y_cur), line, font=f_body, fill=(226, 232, 240, 245))
        y_cur += int(18 * scale)

    # 2. Sol Alt Panel: M1 Algı Olasılık Çubukları & Emniyet Kilidi
    card_h = int(172 * scale)
    left_w = int(520 * scale)
    y_bot0 = h - pad - card_h
    draw.rounded_rectangle(
        [(pad, y_bot0), (pad + left_w, h - pad)],
        radius=int(10 * scale),
        fill=(15, 23, 42, 208),
        outline=(100, 116, 139, 190),
        width=1,
    )

    lx = pad + int(14 * scale)
    ly = y_bot0 + int(10 * scale)
    risk_cls = str(m1["risk_class"])
    risk_col = _RISK_COLORS.get(risk_cls, (255, 255, 255))
    gate_status = str(m1["m1_gate_status"])
    gate_col = (239, 68, 68, 255) if gate_status == "HARD_DISENGAGE" else (34, 197, 94, 255)

    draw.text(
        (lx, ly),
        f"M1 Algı Riski: {risk_cls} (skor={m1['risk_score']:.2f})",
        font=f_small_b,
        fill=(*risk_col, 255),
    )
    draw.text(
        (lx + int(225 * scale), ly),
        f"Kilit: {gate_status}",
        font=f_small_b,
        fill=gate_col,
    )
    ly += int(22 * scale)

    # Olasılık çubukları (LOW, MEDIUM, HIGH)
    probs = m1["risk_probs"]
    bar_x0 = lx + int(64 * scale)
    bar_max_w = int(265 * scale)
    bar_h = max(8, int(11 * scale))
    for cls_key, label_short in (("LOW", "LOW"), ("MEDIUM", "MED"), ("HIGH", "HIGH")):
        p_val = float(probs[cls_key])
        c_rgb = _RISK_COLORS[cls_key]
        draw.text((lx, ly - int(1 * scale)), f"{label_short}:", font=f_small, fill=(203, 213, 225, 255))
        draw.rounded_rectangle(
            [(bar_x0, ly), (bar_x0 + bar_max_w, ly + bar_h)],
            radius=int(4 * scale),
            fill=(51, 65, 85, 220),
        )
        fill_w = max(2, int(bar_max_w * min(1.0, max(0.0, p_val))))
        draw.rounded_rectangle(
            [(bar_x0, ly), (bar_x0 + fill_w, ly + bar_h)],
            radius=int(4 * scale),
            fill=(*c_rgb, 240),
        )
        if cls_key == "HIGH":
            # P(HIGH) = 0.70 refleks kilit eşik çizgisi
            thr_x = bar_x0 + int(bar_max_w * 0.70)
            draw.line(
                [(thr_x, ly - 2), (thr_x, ly + bar_h + 2)],
                fill=(255, 255, 255, 240),
                width=max(1, int(2 * scale)),
            )
        draw.text(
            (bar_x0 + bar_max_w + int(8 * scale), ly - int(2 * scale)),
            f"{p_val:.2f}",
            font=f_small_b,
            fill=(241, 245, 249, 255),
        )
        ly += int(18 * scale)

    ly += int(4 * scale)
    iq = m1["image_quality"]
    qual_line = (
        f"Entropi: {m1['visual_entropy']:.3f}/0.972 | "
        f"Kamera: {iq['quality_flag']} (blur={iq['blur_score']:.0f}, parl={iq['mean_brightness']:.0f})"
    )
    draw.text((lx, ly), qual_line, font=f_small, fill=(203, 213, 225, 255))

    ly += int(18 * scale)
    reasons_str = ",".join(m1["m1_gate_reasons"]) if m1["m1_gate_reasons"] else "yok"
    sens_line = (
        f"Sensör: {ctx.get('weather', '?')}/{ctx.get('timeofday', '?')}/{ctx.get('scene', '?')} | "
        f"Çelişki: {m1['modality_conflict_score']:.2f} | Sebep: {reasons_str}"
    )
    draw.text((lx, ly), sens_line[:82], font=f_small, fill=(148, 163, 184, 255))

    # 3. Sağ Alt Panel: Gerçek 3-Kare Zamansal Anti-Flicker & Donanım Telemetrisi
    right_w = int(410 * scale)
    rx0 = w - pad - right_w
    if rx0 > pad + left_w + int(10 * scale):
        draw.rounded_rectangle(
            [(rx0, y_bot0), (w - pad, h - pad)],
            radius=int(10 * scale),
            fill=(15, 23, 42, 208),
            outline=(100, 116, 139, 190),
            width=1,
        )
        rx = rx0 + int(14 * scale)
        ry = y_bot0 + int(10 * scale)

        flicker_on = bool(m1.get("flicker_flag", False))
        flk_col = (250, 204, 21, 255) if flicker_on else (148, 163, 184, 255)
        flk_txt = "EVET (Sönümlendi)" if flicker_on else "Hayır (Stabil)"
        draw.text(
            (rx, ry),
            f"3-Kare Zamansal Geçmiş | Flicker: {flk_txt}",
            font=f_small_b,
            fill=flk_col,
        )
        ry += int(24 * scale)

        tw = m1.get("temporal_window", [])
        win_str = " -> ".join(
            f"{item['step']}:{item['risk_class']}({item['risk_score']:.2f})" for item in tw
        ) or "Geçmiş toplanıyor..."
        draw.text((rx, ry), win_str, font=f_small, fill=(226, 232, 240, 255))
        ry += int(20 * scale)

        draw.text(
            (rx, ry),
            f"Risk Değişimi (ΔRisk): {m1.get('risk_delta', 0.0):+.3f} (eşik: +0.350)",
            font=f_small,
            fill=(203, 213, 225, 255),
        )
        ry += int(22 * scale)

        draw.line(
            [(rx, ry), (w - pad - int(14 * scale), ry)],
            fill=(71, 85, 105, 180),
            width=1,
        )
        ry += int(10 * scale)

        draw.text(
            (rx, ry),
            f"M1 Gecikme: {tel['m1_latency_ms']:.1f} ms | M2 Gecikme: {tel['m2_latency_sec']:.2f} sn",
            font=f_small_b,
            fill=(125, 211, 252, 255),
        )
        ry += int(18 * scale)
        draw.text(
            (rx, ry),
            f"M2 Hız: {tel['m2_tokens_per_sec']:.1f} tok/s | Peak VRAM: {tel['peak_vram_mb']:.1f} MB",
            font=f_small,
            fill=(186, 230, 253, 255),
        )

    composited = Image.alpha_composite(base_img, overlay).convert("RGB")
    return np.asarray(composited, dtype=np.uint8)


class VideoOverlayWriter:
    """HUD basılmış RGB kareleri MP4 dosyasına yazar ve varsa ffmpeg ile H.264'e dönüştürür."""

    def __init__(self, output_path: Path, fps: float, width: int, height: int) -> None:
        self.output_path = output_path
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.fps = max(1.0, float(fps))
        self.width = int(width)
        self.height = int(height)
        self._raw_path = self.output_path.with_name(f".raw_{self.output_path.stem}.mp4")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self._writer = cv2.VideoWriter(
            str(self._raw_path), fourcc, self.fps, (self.width, self.height)
        )
        if not self._writer.isOpened():
            raise RuntimeError(f"VideoWriter açılamadı: {self._raw_path}")

    def write_rgb(self, frame_rgb: np.ndarray) -> None:
        """`(H, W, 3)` RGB kareyi BGR'a çevirip video akışına ekler."""
        if frame_rgb.shape[1] != self.width or frame_rgb.shape[0] != self.height:
            frame_rgb = cv2.resize(frame_rgb, (self.width, self.height))
        bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
        self._writer.write(bgr)

    def close(self) -> Path:
        """Yazıcıyı kapatır ve tarayıcı/Gradio uyumluluğu için H.264 (`yuv420p`) dönüşümü dener."""
        self._writer.release()
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin and self._raw_path.exists():
            cmd = [
                ffmpeg_bin,
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(self._raw_path),
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "22",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(self.output_path),
            ]
            proc = subprocess.run(cmd, check=False, capture_output=True)
            if proc.returncode == 0 and self.output_path.exists():
                self._raw_path.unlink(missing_ok=True)
                return self.output_path
        if self._raw_path.exists():
            self._raw_path.replace(self.output_path)
        return self.output_path

    def __enter__(self) -> VideoOverlayWriter:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
