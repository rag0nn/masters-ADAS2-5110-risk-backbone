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

# Obsidian koyu tema zemin/kenarlık renkleri ve sıkı 3-renk (Yeşil / Sarı / Kırmızı) sinyal paleti
_OBSIDIAN_PANEL_BG: tuple[int, int, int, int] = (30, 30, 30, 226)     # #1e1e1e
_OBSIDIAN_CHIP_BG: tuple[int, int, int, int] = (43, 45, 49, 242)      # #2b2d31
_OBSIDIAN_BORDER: tuple[int, int, int, int] = (156, 163, 175, 195)    # #9ca3af
_TEXT_WHITE: tuple[int, int, int, int] = (255, 255, 255, 255)
_TEXT_MUTED: tuple[int, int, int, int] = (161, 161, 170, 255)         # #a1a1aa

_SIG_GREEN: tuple[int, int, int] = (34, 197, 94)    # #22c55e (LOW / PASS / KEEP_ACTIVE / OK)
_SIG_YELLOW: tuple[int, int, int] = (234, 179, 8)   # #eab308 (MEDIUM / CAUTION_HANDS_ON / UYARI)
_SIG_RED: tuple[int, int, int] = (220, 38, 38)      # #dc2626 (HIGH / HARD_DISENGAGE / BOZUK)

_STATE_COLORS: dict[str, tuple[int, int, int]] = {
    "KEEP_ACTIVE": _SIG_GREEN,
    "CAUTION_HANDS_ON": _SIG_YELLOW,
    "DISENGAGE_TAKEOVER": _SIG_RED,
}

_RISK_COLORS: dict[str, tuple[int, int, int]] = {
    "LOW": _SIG_GREEN,
    "MEDIUM": _SIG_YELLOW,
    "HIGH": _SIG_RED,
}

_GATE_REASON_SHORT_TR: dict[str, str] = {
    "camera_corrupted": "KAMERA BOZUK",
    "high_visual_entropy": "YÜKSEK BELİRSİZLİK",
    "high_risk_prob_exceeded": "YÜKSEK RİSK",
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


def _draw_signal_pill(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    h: int,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    sig_rgb: tuple[int, int, int] | None = None,
    show_dot: bool = True,
    scale: float = 1.0,
) -> int:
    """Obsidian koyu gri zeminde, renkli LED noktalı ve kenarlıklı sinyal rozeti çizer; genişliğini döndürür."""
    pad_x = max(6, int(9 * scale))
    dot_r = max(3, int(4 * scale))
    dot_space = (dot_r * 2 + max(4, int(6 * scale))) if (show_dot and sig_rgb is not None) else 0

    tb = draw.textbbox((0, 0), text, font=font)
    tw = tb[2] - tb[0]
    th = tb[3] - tb[1]
    pill_w = pad_x * 2 + dot_space + tw

    border_rgba = (*sig_rgb, 235) if sig_rgb is not None else _OBSIDIAN_BORDER
    draw.rounded_rectangle(
        [(x, y), (x + pill_w, y + h)],
        radius=max(4, int(6 * scale)),
        fill=_OBSIDIAN_CHIP_BG,
        outline=border_rgba,
        width=max(1, int(1.5 * scale)),
    )

    cur_x = x + pad_x
    if show_dot and sig_rgb is not None:
        cy = y + h // 2
        draw.ellipse(
            [(cur_x, cy - dot_r), (cur_x + 2 * dot_r, cy + dot_r)],
            fill=(*sig_rgb, 255),
        )
        cur_x += dot_space

    ty = y + (h - th) // 2 - tb[1]
    draw.text((cur_x, ty), text, font=font, fill=_TEXT_WHITE)
    return pill_w


def render_adas_hud(frame_rgb: np.ndarray, record: dict[str, Any]) -> np.ndarray:
    """Tek bir RGB video karesi üzerine Obsidian koyu tema 3-renk Seviye-2 ADAS sinyal panellerini çizer.

    Parametreler:
        frame_rgb: `(H, W, 3)` boyutlu `uint8` RGB görüntü dizisi.
        record: `video_runner` tarafından üretilen kare tahmin sözlüğü.

    Döndürür:
        Üzerine kompakt ADAS sinyal panelleri basılmış `(H, W, 3)` `uint8` RGB görüntü.
    """
    h, w = frame_rgb.shape[:2]
    scale = max(0.50, min(1.35, w / 1280.0))

    base_img = Image.fromarray(frame_rgb).convert("RGBA")
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    f_band = _load_font(int(13 * scale), bold=True)
    f_card_hdr = _load_font(int(12 * scale), bold=True)
    f_small_b = _load_font(int(12 * scale), bold=True)
    f_small = _load_font(int(11.5 * scale), bold=False)
    f_tiny_b = _load_font(int(11 * scale), bold=True)

    m1 = record["m1_output"]
    m2 = record["m2_output"]
    tel = record["telemetry"]
    ctx = record.get("sensor_context", {})

    risk_cls = str(m1["risk_class"])
    risk_rgb = _RISK_COLORS.get(risk_cls, _SIG_YELLOW)
    gate_status = str(m1["m1_gate_status"])
    gate_rgb = _SIG_RED if gate_status == "HARD_DISENGAGE" else _SIG_GREEN
    state = str(m2["steering_state"])
    state_rgb = _STATE_COLORS.get(state, _SIG_YELLOW)

    pad = max(8, int(14 * scale))

    # =========================================================================
    # 1. Üst Kompakt Sinyal Bandı (Tek Satır: Refleks Kapısı · Risk · Durum)
    # =========================================================================
    top_h = max(26, int(46 * scale))
    draw.rounded_rectangle(
        [(pad, pad), (w - pad, pad + top_h)],
        radius=max(6, int(10 * scale)),
        fill=_OBSIDIAN_PANEL_BG,
        outline=(*state_rgb, 235),
        width=max(2, int(2 * scale)),
    )

    pill_h = max(18, int(28 * scale))
    pill_y = pad + (top_h - pill_h) // 2
    px = pad + max(8, int(12 * scale))
    gap = max(5, int(8 * scale))

    px += _draw_signal_pill(
        draw, px, pill_y, pill_h, f"REFLEKS: {gate_status}", f_band, sig_rgb=gate_rgb, scale=scale
    ) + gap
    px += _draw_signal_pill(
        draw, px, pill_y, pill_h, f"RİSK: {risk_cls}", f_band, sig_rgb=risk_rgb, scale=scale
    ) + gap
    px += _draw_signal_pill(
        draw, px, pill_y, pill_h, f"DURUM: {state}", f_band, sig_rgb=state_rgb, scale=scale
    ) + gap

    reasons = [
        _GATE_REASON_SHORT_TR.get(str(r), str(r).upper()) for r in m1.get("m1_gate_reasons", [])
    ]
    if reasons and gate_status == "HARD_DISENGAGE":
        _draw_signal_pill(
            draw,
            px,
            pill_y,
            pill_h,
            f"TETİK: {' + '.join(reasons[:2])}",
            f_tiny_b,
            sig_rgb=_SIG_RED,
            show_dot=False,
            scale=scale,
        )

    frame_idx = int(record.get("frame_idx", 0))
    ts_sec = float(record.get("timestamp_sec", 0.0))
    stride = int(record.get("frame_stride", 1))
    meta_str = f"Kare #{frame_idx:04d}  ·  t={ts_sec:05.1f}s  ·  Jump: {stride}x"
    mb = draw.textbbox((0, 0), meta_str, font=f_small_b)
    mw, mh = mb[2] - mb[0], mb[3] - mb[1]
    mx = max(px, w - pad - mw - max(8, int(14 * scale)))
    my = pad + (top_h - mh) // 2 - mb[1]
    draw.text((mx, my), meta_str, font=f_small_b, fill=_TEXT_MUTED)

    # =========================================================================
    # 2. Sol Alt Köşe Kartı: Olasılık Barları + Ortam Çipleri + 3 Sinyal Rozeti
    # =========================================================================
    card_h = max(84, int(152 * scale))
    left_w = max(240, int(496 * scale))
    y_bot0 = h - pad - card_h
    draw.rounded_rectangle(
        [(pad, y_bot0), (pad + left_w, h - pad)],
        radius=max(6, int(10 * scale)),
        fill=_OBSIDIAN_PANEL_BG,
        outline=_OBSIDIAN_BORDER,
        width=max(1, int(1.5 * scale)),
    )

    lx = pad + max(8, int(13 * scale))
    ly = y_bot0 + max(6, int(10 * scale))

    # Üst satır: Ortam Sensörü Çipleri + Toplam Risk Skoru
    chip_h = max(14, int(21 * scale))
    cx_cur = lx
    lbl_b = draw.textbbox((0, 0), "ORTAM:", font=f_tiny_b)
    draw.text(
        (cx_cur, ly + (chip_h - (lbl_b[3] - lbl_b[1])) // 2 - lbl_b[1]),
        "ORTAM:",
        font=f_tiny_b,
        fill=_TEXT_MUTED,
    )
    cx_cur += (lbl_b[2] - lbl_b[0]) + max(5, int(7 * scale))

    for s_key in ("weather", "timeofday", "scene"):
        val = str(ctx.get(s_key, "MISSING"))
        is_miss = val.upper() == "MISSING"
        c_sig = _SIG_YELLOW if is_miss else None
        cx_cur += _draw_signal_pill(
            draw,
            cx_cur,
            ly,
            chip_h,
            val,
            f_tiny_b,
            sig_rgb=c_sig,
            show_dot=is_miss,
            scale=scale,
        ) + max(4, int(5 * scale))

    score_str = f"Skor: {float(m1['risk_score']):.2f}"
    sb = draw.textbbox((0, 0), score_str, font=f_small_b)
    draw.text(
        (pad + left_w - (sb[2] - sb[0]) - max(8, int(13 * scale)), ly + int(2 * scale)),
        score_str,
        font=f_small_b,
        fill=_TEXT_WHITE,
    )
    ly += chip_h + max(6, int(10 * scale))

    # Orta satırlar: LOW / MED / HIGH olasılık çubukları
    probs = m1["risk_probs"]
    bar_x0 = lx + max(28, int(48 * scale))
    bar_max_w = left_w - (bar_x0 - pad) - max(36, int(58 * scale))
    bar_h = max(6, int(11 * scale))
    for cls_key, label_short in (("LOW", "LOW"), ("MEDIUM", "MED"), ("HIGH", "HIGH")):
        p_val = float(probs[cls_key])
        c_rgb = _RISK_COLORS[cls_key]
        draw.text((lx, ly - int(1 * scale)), label_short, font=f_tiny_b, fill=_TEXT_MUTED)
        draw.rounded_rectangle(
            [(bar_x0, ly), (bar_x0 + bar_max_w, ly + bar_h)],
            radius=max(3, int(4 * scale)),
            fill=_OBSIDIAN_CHIP_BG,
        )
        fill_w = max(3, int(bar_max_w * min(1.0, max(0.0, p_val))))
        draw.rounded_rectangle(
            [(bar_x0, ly), (bar_x0 + fill_w, ly + bar_h)],
            radius=max(3, int(4 * scale)),
            fill=(*c_rgb, 245),
        )
        if cls_key == "HIGH":
            thr_x = bar_x0 + int(bar_max_w * 0.70)
            draw.line(
                [(thr_x, ly - 2), (thr_x, ly + bar_h + 2)],
                fill=_TEXT_WHITE,
                width=max(1, int(2 * scale)),
            )
        draw.text(
            (bar_x0 + bar_max_w + max(5, int(8 * scale)), ly - int(2 * scale)),
            f"{p_val:.2f}",
            font=f_small_b,
            fill=_TEXT_WHITE,
        )
        ly += max(11, int(19 * scale))

    # Alt satır: 3 Teşhis Sinyali Rozeti (Sayısal Değerli)
    ly += max(2, int(4 * scale))
    diag_h = max(15, int(23 * scale))
    dx = lx

    iq = m1["image_quality"]
    cam_ok = str(iq.get("quality_flag", "OK")) == "OK"
    cam_col = _SIG_GREEN if cam_ok else _SIG_RED
    cam_lbl = "Kamera: OK" if cam_ok else "Kamera: BOZUK"
    dx += _draw_signal_pill(draw, dx, ly, diag_h, cam_lbl, f_tiny_b, sig_rgb=cam_col, scale=scale) + max(4, int(6 * scale))

    h_val = float(m1["visual_entropy"])
    h_col = _SIG_RED if h_val > 0.972 else (_SIG_YELLOW if h_val > 0.80 else _SIG_GREEN)
    dx += _draw_signal_pill(
        draw, dx, ly, diag_h, f"Belirsizlik H:{h_val:.2f}", f_tiny_b, sig_rgb=h_col, scale=scale
    ) + max(4, int(6 * scale))

    c_val = float(m1["modality_conflict_score"])
    c_flag = bool(m1.get("modality_conflict_flag", False))
    c_col = _SIG_YELLOW if (c_flag or c_val >= 0.45) else _SIG_GREEN
    _draw_signal_pill(
        draw, dx, ly, diag_h, f"Sensör Uyumu C:{c_val:.2f}", f_tiny_b, sig_rgb=c_col, scale=scale
    )

    # =========================================================================
    # 3. Sağ Alt Köşe Kartı: 3-Kare Renkli Sinyal Kutuları + Flicker + Donanım
    # =========================================================================
    right_w = max(210, int(412 * scale))
    rx0 = w - pad - right_w
    if rx0 > pad + left_w + max(6, int(10 * scale)):
        draw.rounded_rectangle(
            [(rx0, y_bot0), (w - pad, h - pad)],
            radius=max(6, int(10 * scale)),
            fill=_OBSIDIAN_PANEL_BG,
            outline=_OBSIDIAN_BORDER,
            width=max(1, int(1.5 * scale)),
        )
        rx = rx0 + max(8, int(13 * scale))
        ry = y_bot0 + max(6, int(10 * scale))

        # Başlık + Flicker Sinyal Rozeti
        flicker_on = bool(m1.get("flicker_flag", False))
        r_delta = float(m1.get("risk_delta", 0.0))
        flk_col = _SIG_YELLOW if flicker_on else _SIG_GREEN
        flk_txt = f"Flicker Δ:{r_delta:+.2f}" if flicker_on else f"Stabil Δ:{r_delta:+.2f}"

        draw.text((rx, ry + int(3 * scale)), "3-KARE ZAMANSAL AKIŞ", font=f_card_hdr, fill=_TEXT_MUTED)
        flk_h = max(14, int(22 * scale))
        # Sağ hizalı flicker rozeti
        tb_flk = draw.textbbox((0, 0), flk_txt, font=f_tiny_b)
        est_w = (tb_flk[2] - tb_flk[0]) + max(24, int(34 * scale))
        _draw_signal_pill(
            draw,
            w - pad - max(8, int(13 * scale)) - est_w,
            ry,
            flk_h,
            flk_txt,
            f_tiny_b,
            sig_rgb=flk_col,
            scale=scale,
        )
        ry += flk_h + max(6, int(10 * scale))

        # 3-Kare Renkli Sinyal Kutuları (t-2 -> t-1 -> t)
        tw_list = m1.get("temporal_window", [])
        step_map: dict[str, dict[str, Any]] = {str(item["step"]): item for item in tw_list}
        # Eğer yalnız 1 veya 2 kare geçmiş varsa sağdan (t'den) hizala
        box_gap = max(12, int(22 * scale))
        avail_w = right_w - 2 * max(8, int(13 * scale))
        box_w = (avail_w - 2 * box_gap) // 3
        box_h = max(32, int(58 * scale))

        for idx_s, step_name in enumerate(("t-2", "t-1", "t")):
            bx0 = rx + idx_s * (box_w + box_gap)
            item = step_map.get(step_name)
            if item is not None:
                s_cls = str(item["risk_class"])
                s_short = "MED" if s_cls == "MEDIUM" else s_cls
                s_col = _RISK_COLORS.get(s_cls, _SIG_YELLOW)
                s_score = f"{float(item['risk_score']):.2f}"
                b_outline = (*s_col, 240)
            else:
                s_short = "—"
                s_col = None
                s_score = "—"
                b_outline = _OBSIDIAN_BORDER

            draw.rounded_rectangle(
                [(bx0, ry), (bx0 + box_w, ry + box_h)],
                radius=max(5, int(8 * scale)),
                fill=_OBSIDIAN_CHIP_BG,
                outline=b_outline,
                width=max(1, int(2 * scale)),
            )

            # Üst satır: t-k ve LED nokta + sınıf
            top_lbl = f"{step_name} · {s_short}"
            tl_b = draw.textbbox((0, 0), top_lbl, font=f_tiny_b)
            tl_w = tl_b[2] - tl_b[0]
            dot_r = max(2, int(3.5 * scale))
            tot_top_w = tl_w + (2 * dot_r + int(5 * scale) if s_col is not None else 0)
            tx_cur = bx0 + (box_w - tot_top_w) // 2
            ty_top = ry + max(4, int(8 * scale))
            if s_col is not None:
                cy_d = ty_top + (tl_b[3] - tl_b[1]) // 2
                draw.ellipse(
                    [(tx_cur, cy_d - dot_r), (tx_cur + 2 * dot_r, cy_d + dot_r)],
                    fill=(*s_col, 255),
                )
                tx_cur += 2 * dot_r + int(5 * scale)
            draw.text((tx_cur, ty_top - tl_b[1]), top_lbl, font=f_tiny_b, fill=_TEXT_MUTED)

            # Alt satır: büyük beyaz skor
            sc_b = draw.textbbox((0, 0), s_score, font=f_band)
            sc_x = bx0 + (box_w - (sc_b[2] - sc_b[0])) // 2
            sc_y = ry + box_h - (sc_b[3] - sc_b[1]) - max(5, int(9 * scale)) - sc_b[1]
            draw.text((sc_x, sc_y), s_score, font=f_band, fill=_TEXT_WHITE)

            # Kutular arası beyaz ok (->)
            if idx_s < 2:
                arr_b = draw.textbbox((0, 0), "→", font=f_band)
                ax_pos = bx0 + box_w + (box_gap - (arr_b[2] - arr_b[0])) // 2
                ay_pos = ry + (box_h - (arr_b[3] - arr_b[1])) // 2 - arr_b[1]
                draw.text((ax_pos, ay_pos), "→", font=f_band, fill=_TEXT_WHITE)

        ry += box_h + max(6, int(10 * scale))
        draw.line(
            [(rx, ry), (w - pad - max(8, int(13 * scale)), ry)],
            fill=(82, 82, 91, 200),
            width=1,
        )
        ry += max(4, int(8 * scale))

        hw_str = f"Gecikme: {float(tel['m1_latency_ms']):.1f} ms/kare   ·   Peak VRAM: {float(tel['peak_vram_mb']):.1f} MB"
        draw.text((rx, ry), hw_str, font=f_small, fill=_TEXT_WHITE)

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
