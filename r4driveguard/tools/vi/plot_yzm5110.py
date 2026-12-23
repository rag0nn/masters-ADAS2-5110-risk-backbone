"""YZM5110 IEEE tablo ve grafik üretici: YALNIZCA kaydedilmiş sonuç dosyalarını okur.

Hesaplama veya model çıkarımı yapmaz (`GEMINI.md` Kural 3); `results/yzm5110/`,
`data/m1_outputs/` ve `results/video_inference_m1/` altındaki kaydedilmiş çıktılardan
Türkçe ve İngilizce 300 DPI IEEE figürler ile CSV tablolar üretir.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image


def _load_json(path: Path) -> dict[str, Any]:
    """Kaydedilmiş JSON dosyasını UTF-8 olarak okur."""
    if not path.exists():
        raise FileNotFoundError(f"Sonuç dosyası bulunamadı: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Kaydedilmiş JSONL dosyasını satır satır okur."""
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _draw_obsidian_bubble(
    ax: plt.Axes,
    cx: float,
    cy: float,
    w: float,
    h: float,
    title: str,
    subtitle: str = "",
    facecolor: str = "#2b2d31",
    edgecolor: str = "#9ca3af",
    split_edgecolor: tuple[str, str] | None = None,
    textcolor: str = "#ffffff",
    title_size: float = 8.7,
    sub_size: float = 7.7,
    lw: float = 1.5,
    radius: float = 0.020,
    dashed_border: bool = False,
) -> tuple[float, float, float, float]:
    """Obsidian koyu tema stilinde yuvarlak köşeli, en fazla iki satırlı metodik blok çizer."""
    x0, y0 = cx - w / 2.0, cy - h / 2.0
    boxstyle = f"round,pad=0.004,rounding_size={radius}"
    lstyle = (0, (4, 3)) if dashed_border else "-"

    if split_edgecolor is None:
        patch = FancyBboxPatch(
            (x0, y0),
            w,
            h,
            boxstyle=boxstyle,
            facecolor=facecolor,
            edgecolor=edgecolor,
            linewidth=lw,
            linestyle=lstyle,
            zorder=3,
        )
        ax.add_patch(patch)
    else:
        left_col, right_col = split_edgecolor
        fill_patch = FancyBboxPatch(
            (x0, y0),
            w,
            h,
            boxstyle=boxstyle,
            facecolor=facecolor,
            edgecolor="none",
            linewidth=0.0,
            zorder=3,
        )
        ax.add_patch(fill_patch)

        left_border = FancyBboxPatch(
            (x0, y0),
            w,
            h,
            boxstyle=boxstyle,
            facecolor="none",
            edgecolor=left_col,
            linewidth=lw,
            linestyle=lstyle,
            zorder=4,
        )
        ax.add_patch(left_border)
        clip_left = mpatches.Rectangle(
            (x0 - 0.04, y0 - 0.04),
            (cx - (x0 - 0.04)),
            h + 0.08,
            transform=ax.transData,
        )
        left_border.set_clip_path(clip_left)

        right_border = FancyBboxPatch(
            (x0, y0),
            w,
            h,
            boxstyle=boxstyle,
            facecolor="none",
            edgecolor=right_col,
            linewidth=lw,
            linestyle=lstyle,
            zorder=4,
        )
        ax.add_patch(right_border)
        clip_right = mpatches.Rectangle(
            (cx, y0 - 0.04),
            (x0 + w + 0.04 - cx),
            h + 0.08,
            transform=ax.transData,
        )
        right_border.set_clip_path(clip_right)

    if subtitle:
        ax.text(
            cx,
            cy + h * 0.16,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=textcolor,
            zorder=5,
        )
        ax.text(
            cx,
            cy - h * 0.20,
            subtitle,
            ha="center",
            va="center",
            fontsize=sub_size,
            fontweight="normal",
            color=textcolor,
            zorder=5,
        )
    else:
        ax.text(
            cx,
            cy,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=textcolor,
            zorder=5,
        )
    return (x0, y0, x0 + w, y0 + h)


def _draw_arrow(
    ax: plt.Axes,
    p1: tuple[float, float],
    p2: tuple[float, float],
    label: str = "",
    color: str = "#ffffff",
    bg_color: str = "#1e1e1e",
    lw: float = 1.35,
    dashed: bool = False,
    rad: float = 0.0,
    label_offset: tuple[float, float] = (0.0, 0.0),
    fontsize: float = 7.4,
) -> None:
    """İki nokta arasına beyaz bağlantı oku ve baloncuksuz sade metin etiketi çizer."""
    arrow = FancyArrowPatch(
        p1,
        p2,
        arrowstyle="-|>,head_length=5.4,head_width=3.2",
        connectionstyle=f"arc3,rad={rad}",
        color=color,
        linewidth=lw,
        linestyle=(0, (4, 3)) if dashed else "-",
        zorder=2,
    )
    ax.add_patch(arrow)
    if label:
        mx = 0.5 * (p1[0] + p2[0]) + label_offset[0]
        my = 0.5 * (p1[1] + p2[1]) + label_offset[1]
        ax.text(
            mx,
            my,
            label,
            ha="center",
            va="center",
            fontsize=fontsize,
            color="#ffffff",
            fontweight="normal",
            bbox={
                "boxstyle": "square,pad=0.10",
                "facecolor": bg_color,
                "edgecolor": "none",
                "alpha": 1.0,
            },
            zorder=5,
        )


def plot_m1_architecture_flowchart(output_path: Path, lang: str = "tr") -> Path:
    """Obsidian koyu tema estetiğinde, sayısal detaylardan arındırılmış metodik M1 akış şeması çizer."""
    tr = lang.lower() == "tr"
    bg_dark = "#1e1e1e"
    bubble_bg = "#2b2d31"
    light_gray = "#a1a1aa"

    fig, ax = plt.subplots(figsize=(12.4, 8.6), dpi=300, facecolor=bg_dark)
    ax.set_facecolor(bg_dark)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Aşamaları (1-2-3-4) ayıran açık gri yatay parçalı çizgiler ve aynı renkte aşama başlıkları
    for y_sep in (0.742, 0.502, 0.258):
        ax.plot(
            [0.020, 0.980],
            [y_sep, y_sep],
            linestyle=(0, (6, 4)),
            color=light_gray,
            linewidth=1.15,
            zorder=1,
        )

    sec_labels = [
        (0.982, "1. GİRDİLER VE MODALİTE KODLAYICILARI" if tr else "1. INPUTS & MODALITY ENCODERS"),
        (0.732, "2. ORTAK ÇOK BAŞLIKLI FÜZYON VE KALİBRASYON" if tr else "2. JOINT MULTI-HEAD FUSION & CALIBRATION"),
        (0.492, "3. FİZİKSEL SAĞLIK, BELİRSİZLİK VE ÇELİŞKİ TEŞHİSİ" if tr else "3. PHYSICAL HEALTH, UNCERTAINTY & CONFLICT DIAGNOSTICS"),
        (0.246, "4. REFLEKS EMNİYET KAPISI VE SİSTEM ÇIKTILARI" if tr else "4. REFLEX SAFETY GATE & SYSTEM OUTPUTS"),
    ]
    for y_lbl, txt in sec_labels:
        ax.text(
            0.026,
            y_lbl,
            txt,
            ha="left",
            va="top",
            fontsize=8.3,
            fontweight="bold",
            color=light_gray,
            bbox={"boxstyle": "square,pad=0.22", "facecolor": bg_dark, "edgecolor": "none"},
            zorder=4,
        )

    # =========================================================================
    # 1. AŞAMA: Girdiler ve Modalite Kodlayıcıları
    # =========================================================================
    _draw_obsidian_bubble(
        ax, 0.25, 0.904, 0.30, 0.060,
        "Araç Ön Kamerası (RGB)" if tr else "Front Camera (RGB)",
        "Ana Güvenlik Modalitesi" if tr else "Primary Safety Modality",
        facecolor=bubble_bg, edgecolor=light_gray,
    )
    _draw_obsidian_bubble(
        ax, 0.735, 0.904, 0.39, 0.060,
        "Araç ve Ortam Sensörleri" if tr else "Vehicle & Environment Sensors",
        "Hava Durumu, Gün Saati, Yol/Sahne Tipi" if tr else "Weather, Time of Day, Road/Scene Type",
        facecolor=bubble_bg, edgecolor=light_gray,
    )

    _draw_obsidian_bubble(
        ax, 0.25, 0.798, 0.30, 0.062,
        "Görsel Kodlayıcı (MambaVision)" if tr else "Visual Encoder (MambaVision)",
        "Hibrit Konvolüsyon, Seçici SSM ve Dikkat" if tr else "Convolution, Selective SSM & Attention",
        facecolor=bubble_bg, edgecolor=light_gray,
    )
    _draw_obsidian_bubble(
        ax, 0.585, 0.798, 0.21, 0.062,
        "Modality Dropout",
        "Eğitimde Sensör Maskeleme" if tr else "Training Sensor Masking",
        facecolor=bubble_bg, edgecolor=light_gray, dashed_border=True,
    )
    _draw_obsidian_bubble(
        ax, 0.845, 0.798, 0.23, 0.062,
        "Bağlam Kodlayıcı (ContextEncoder)" if tr else "Context Encoder",
        "Kategorik Gömme ve Algılayıcı Ağ" if tr else "Categorical Embedding & MLP",
        facecolor=bubble_bg, edgecolor=light_gray,
    )

    _draw_arrow(ax, (0.25, 0.871), (0.25, 0.832), bg_color=bg_dark)
    _draw_arrow(ax, (0.66, 0.871), (0.59, 0.832), bg_color=bg_dark)
    _draw_arrow(ax, (0.694, 0.798), (0.726, 0.798), bg_color=bg_dark)

    # =========================================================================
    # 2. AŞAMA: Ortak Çok Başlıklı Füzyon ve Kalibrasyon
    # =========================================================================
    _draw_obsidian_bubble(
        ax, 0.52, 0.668, 0.33, 0.058,
        "Öznitelik Birleştirme Katmanı" if tr else "Feature Fusion Layer",
        "Görsel ve Bağlamsal Temsil Füzyonu" if tr else "Visual & Contextual Integration",
        facecolor=bubble_bg, edgecolor=light_gray,
    )

    _draw_obsidian_bubble(
        ax, 0.21, 0.558, 0.25, 0.062,
        "Yalıtılmış Kamera Başlığı" if tr else "Isolated Camera Head",
        "Kalibre Görsel Risk Tahmini" if tr else "Calibrated Visual Risk",
        facecolor=bubble_bg, edgecolor=light_gray,
    )
    _draw_obsidian_bubble(
        ax, 0.52, 0.558, 0.27, 0.062,
        "Ana Füzyon Başlığı" if tr else "Main Fusion Head",
        "Kalibre Birleşik Risk Sınıflandırması" if tr else "Calibrated Joint Risk Class",
        facecolor=bubble_bg, edgecolor=light_gray,
    )
    _draw_obsidian_bubble(
        ax, 0.835, 0.558, 0.24, 0.062,
        "Yardımcı Sensör Başlığı" if tr else "Auxiliary Sensor Head",
        "Bağlamsal Önsel Risk Tahmini" if tr else "Contextual Prior Risk",
        facecolor=bubble_bg, edgecolor=light_gray,
    )

    # Ara çıktılar / gömmeler yalnızca baloncuksuz sade metin olarak bağlantılar üzerinde gösterilir
    _draw_arrow(
        ax, (0.21, 0.764), (0.21, 0.593),
        label="Görsel Gömme" if tr else "Visual Embedding",
        bg_color=bg_dark, label_offset=(0.0, -0.014),
    )
    _draw_arrow(ax, (0.31, 0.764), (0.44, 0.700), bg_color=bg_dark)
    _draw_arrow(ax, (0.78, 0.764), (0.60, 0.700), bg_color=bg_dark)
    _draw_arrow(
        ax, (0.845, 0.764), (0.835, 0.593),
        label="Bağlamsal Gömme" if tr else "Context Embedding",
        bg_color=bg_dark, label_offset=(0.0, -0.014),
    )
    _draw_arrow(ax, (0.52, 0.636), (0.52, 0.593), bg_color=bg_dark)

    # =========================================================================
    # 3. AŞAMA: Fiziksel Sağlık, Belirsizlik ve Çelişki Teşhisi
    # =========================================================================
    _draw_obsidian_bubble(
        ax, 0.145, 0.365, 0.215, 0.078,
        "Fiziksel Kamera Sağlığı" if tr else "Physical Camera Health",
        "Bulanıklık, Karanlık, Tıkanıklık" if tr else "Blur, Darkness & Occlusion",
        facecolor=bubble_bg, edgecolor=light_gray,
    )
    _draw_obsidian_bubble(
        ax, 0.385, 0.365, 0.215, 0.078,
        "Saf Görsel Belirsizlik" if tr else "Pure Visual Uncertainty",
        "Yalıtılmış Kamera Entropisi" if tr else "Isolated Camera Entropy",
        facecolor=bubble_bg, edgecolor=light_gray,
    )
    _draw_obsidian_bubble(
        ax, 0.640, 0.365, 0.215, 0.078,
        "Zamansal Kararlılık" if tr else "Temporal Stability",
        "Ardışık Kare Sıçrama İzleme" if tr else "Multi-Frame Spike Tracking",
        facecolor=bubble_bg, edgecolor=light_gray,
    )
    _draw_obsidian_bubble(
        ax, 0.875, 0.365, 0.215, 0.078,
        "Çift Kanallı Çelişki" if tr else "Dual-Channel Conflict",
        "Olasılıksal ve Fiziksel Uyum" if tr else "Statistical & Sky Consistency",
        facecolor=bubble_bg, edgecolor=light_gray,
    )

    _draw_arrow(
        ax, (0.096, 0.900), (0.055, 0.408),
        label="Ham Görüntü" if tr else "Raw Frame",
        rad=0.14, bg_color=bg_dark, label_offset=(-0.006, -0.022),
    )
    _draw_arrow(
        ax, (0.21, 0.524), (0.355, 0.408),
        label="Görsel Olasılık" if tr else "Visual Probs",
        bg_color=bg_dark, label_offset=(0.015, -0.024),
    )
    _draw_arrow(ax, (0.26, 0.524), (0.815, 0.408), dashed=True, bg_color=bg_dark)
    _draw_arrow(
        ax, (0.835, 0.524), (0.875, 0.408),
        label="Sensör Olasılığı" if tr else "Sensor Probs",
        bg_color=bg_dark, label_offset=(0.022, -0.016),
    )
    _draw_arrow(
        ax, (0.54, 0.524), (0.62, 0.408),
        label="Risk Dağılımı" if tr else "Risk Probs",
        bg_color=bg_dark, label_offset=(0.024, -0.018),
    )

    # =========================================================================
    # 4. AŞAMA: Refleks Emniyet Kapısı ve Sistem Çıktıları
    # =========================================================================
    _draw_obsidian_bubble(
        ax, 0.365, 0.172, 0.54, 0.064,
        "Deterministik Refleks Emniyet Kapısı" if tr else "Deterministic Reflex Safety Gate",
        "Kamera Bozulması, Görsel Belirsizlik veya Yüksek Risk Kontrolü"
        if tr else "Camera Corruption, Visual Uncertainty, or High Risk Check",
        facecolor=bubble_bg, edgecolor=light_gray,
    )

    _draw_arrow(
        ax, (0.145, 0.322), (0.195, 0.207),
        label="Kamera Bozuk" if tr else "Corrupted",
        bg_color=bg_dark, label_offset=(-0.010, 0.026),
    )
    _draw_arrow(
        ax, (0.385, 0.322), (0.365, 0.207),
        label="Belirsizlik" if tr else "Uncertainty",
        bg_color=bg_dark, label_offset=(0.0, 0.026),
    )
    _draw_arrow(
        ax, (0.512, 0.524), (0.512, 0.207),
        label="Yüksek Risk" if tr else "High Risk",
        bg_color=bg_dark, label_offset=(0.0, -0.072),
    )

    # İSTİSNA 1: Çıktı 1 -> Koyu kırmızı / bordo doygun kenarlık
    _draw_obsidian_bubble(
        ax, 0.245, 0.056, 0.43, 0.078,
        "Çıktı 1: HARD_DISENGAGE" if tr else "Output 1: HARD_DISENGAGE",
        "Otonom Direksiyon Devre Dışı — Sürücüye Acil Devir"
        if tr else "Immediate Steering Disengagement — Driver Takeover",
        facecolor=bubble_bg,
        edgecolor="#b91c1c",
        lw=2.5,
    )

    # İSTİSNA 2: Çıktı 2 -> Sol tarafı doygun yeşil, sağ tarafı doygun sarı/hardal kenarlık
    _draw_obsidian_bubble(
        ax, 0.745, 0.056, 0.46, 0.078,
        "Çıktı 2: PASS (Kontrollü Sürüş Devamı)" if tr else "Output 2: PASS (Controlled Continuation)",
        "KEEP_ACTIVE (Düşük Risk)   |   CAUTION_HANDS_ON (Orta Risk / Uyarı)"
        if tr else "KEEP_ACTIVE (Low Risk)   |   CAUTION_HANDS_ON (Caution / Alert)",
        facecolor=bubble_bg,
        split_edgecolor=("#22c55e", "#eab308"),
        lw=2.5,
    )

    _draw_arrow(
        ax, (0.245, 0.138), (0.245, 0.098),
        label="Tetiklendi" if tr else "Triggered",
        bg_color=bg_dark, lw=1.55,
    )
    _draw_arrow(
        ax, (0.495, 0.138), (0.625, 0.098),
        label="Güvenli Geçiş" if tr else "Safe Pass",
        bg_color=bg_dark, lw=1.55,
    )
    _draw_arrow(ax, (0.655, 0.335), (0.725, 0.098), dashed=True, bg_color=bg_dark)
    _draw_arrow(
        ax, (0.875, 0.335), (0.820, 0.098),
        label="Uyarı Bayrakları" if tr else "Diagnostic Flags",
        dashed=True, bg_color=bg_dark, label_offset=(0.015, 0.025),
    )

    fig.tight_layout(pad=0.28)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor=bg_dark)
    plt.close(fig)
    return output_path


def _style_ieee_axes(ax: plt.Axes) -> None:
    """IEEE makale grafikleri için minimalist üst/sağ çerçevesiz eksen stili uygular."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#334155")
    ax.spines["bottom"].set_color("#334155")
    ax.grid(axis="y", linestyle="--", color="#cbd5e1", alpha=0.7)
    ax.set_axisbelow(True)


def plot_m1_comparison(m1_summary_path: Path, output_path: Path, lang: str = "tr") -> Path:
    """Az renkli, yüksek kontrastlı IEEE Unimodal vs. Multimodal performans grafiği çizer."""
    tr = lang.lower() == "tr"
    data = _load_json(m1_summary_path)["models_evaluation"]
    models = ["aux_only", "camera_only", "multimodal_no_dropout", "multimodal"]
    labels = (
        ["Aux-Only\n(Sensör MLP)", "Camera-Only\n(MambaVision-T)", "Multimodal\n(Dropout Yok)", "Multimodal\n(%40 Mod. Dropout)"]
        if tr
        else ["Aux-Only\n(Sensor MLP)", "Camera-Only\n(MambaVision-T)", "Multimodal\n(No Dropout)", "Multimodal\n(40% Mod. Dropout)"]
    )

    clean_f1 = [data[m]["bdd100k_test_clean"]["macro_f1"] for m in models]
    miss_f1 = [data[m]["bdd100k_test_all_missing_aux"]["macro_f1"] for m in models]
    high_rec = [data[m]["bdd100k_test_clean"]["recall_high"] for m in models]
    dawn_f1 = [data[m]["adverse_domain_shift"]["macro_f1"] for m in models]

    x = np.arange(len(models))
    w = 0.20

    fig, ax = plt.subplots(figsize=(9.2, 4.3), dpi=300, facecolor="#ffffff")
    b1 = ax.bar(
        x - 1.5 * w, clean_f1, w,
        label="BDD100K-Test Macro-F1 (Temiz)" if tr else "BDD100K-Test Macro-F1 (Clean)",
        color="#1e3a8a", edgecolor="#0f172a", linewidth=0.6,
    )
    b2 = ax.bar(
        x - 0.5 * w, miss_f1, w,
        label="BDD100K-Test Macro-F1 (ALL_MISSING)",
        color="#64748b", edgecolor="#0f172a", linewidth=0.6,
    )
    b3 = ax.bar(
        x + 0.5 * w, high_rec, w,
        label="HIGH-Risk Duyarlılığı / Recall (Temiz)" if tr else "HIGH-Risk Recall (Clean)",
        color="#991b1b", edgecolor="#0f172a", linewidth=0.6,
    )
    b4 = ax.bar(
        x + 1.5 * w, dawn_f1, w,
        label="DAWN Sıfır-Atış Macro-F1" if tr else "DAWN Zero-Shot Macro-F1",
        color="#cbd5e1", edgecolor="#0f172a", linewidth=0.6,
    )

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.2f}",
                (bar.get_x() + bar.get_width() / 2, h),
                ha="center",
                va="bottom",
                fontsize=7.6,
                color="#0f172a",
                xytext=(0, 2),
                textcoords="offset points",
            )

    _style_ieee_axes(ax)
    ax.set_ylabel("Skor (0 – 1)" if tr else "Score (0 – 1)", fontsize=9.2, fontweight="bold", color="#0f172a")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.6, color="#0f172a")
    ax.set_ylim(0.0, 1.06)
    ax.legend(loc="upper left", frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", fontsize=8.0, ncol=2)
    fig.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, facecolor="#ffffff")
    plt.close(fig)
    return output_path


def plot_m1_stress_failsafe(m1_summary_path: Path, output_path: Path, lang: str = "tr") -> Path:
    """Az renkli IEEE stilinde kamera bozulmaları ve çift kanallı sensör çelişkisi grafiği çizer."""
    tr = lang.lower() == "tr"
    stress = _load_json(m1_summary_path)["stress_tests"]
    corrs = stress["camera_corruptions"]
    names = ["black_frame", "fog", "low_light", "occlusion", "motion_blur"]
    pretty = (
        ["Siyah\nKare", "Yoğun Sis\n(Şiddet 5)", "Aşırı Karanlık\n(Şiddet 5)", "Lens Tıkanıklığı\n(Şiddet 5)", "Hareket Bulanıklığı\n(Şiddet 5)"]
        if tr
        else ["Black\nFrame", "Dense Fog\n(Sev 5)", "Low Light\n(Sev 5)", "Lens Occlusion\n(Sev 5)", "Motion Blur\n(Sev 5)"]
    )

    hard_rates = [corrs[k]["hard_disengage_rate_pct"] for k in names]
    false_green = [corrs[k]["false_green_rate_pct"] for k in names]
    conflict_rate = stress["sensor_conflict"]["conflict_detection_rate_pct"]

    x = np.arange(len(names))
    w = 0.34

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(10.2, 4.0), dpi=300, facecolor="#ffffff", gridspec_kw={"width_ratios": [3.3, 1.15]}
    )
    b1 = ax1.bar(
        x - w / 2, hard_rates, w,
        label="HARD_DISENGAGE (%)",
        color="#1e3a8a", edgecolor="#0f172a", linewidth=0.6,
    )
    b2 = ax1.bar(
        x + w / 2, false_green, w,
        label="False Green (%)",
        color="#991b1b", edgecolor="#0f172a", linewidth=0.6,
    )
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.annotate(
                f"{h:.1f}%",
                (bar.get_x() + bar.get_width() / 2, h),
                ha="center",
                va="bottom",
                fontsize=7.8,
                color="#0f172a",
                xytext=(0, 2),
                textcoords="offset points",
            )
    _style_ieee_axes(ax1)
    ax1.set_xticks(x)
    ax1.set_xticklabels(pretty, fontsize=8.3, color="#0f172a")
    ax1.set_ylim(0, 115)
    ax1.set_ylabel("Oran (%)" if tr else "Rate (%)", fontsize=9.0, fontweight="bold", color="#0f172a")
    ax1.set_title(
        "(a) Kamera Körlüğü Stres Testleri" if tr else "(a) Camera Blindness Stress Tests",
        fontsize=9.5, fontweight="bold", color="#0f172a",
    )
    ax1.legend(loc="upper right", frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", fontsize=8.0)

    clabel = "Gündüz RGB +\nNight/Foggy" if tr else "Daytime RGB +\nNight/Foggy"
    ax2.bar([clabel], [conflict_rate], width=0.42, color="#334155", edgecolor="#0f172a", linewidth=0.6)
    ax2.annotate(
        f"{conflict_rate:.1f}%",
        (0, conflict_rate),
        ha="center",
        va="bottom",
        fontsize=8.6,
        fontweight="bold",
        color="#0f172a",
        xytext=(0, 3),
        textcoords="offset points",
    )
    _style_ieee_axes(ax2)
    ax2.set_ylim(0, 115)
    ax2.tick_params(axis="x", labelsize=8.3)
    ax2.set_title(
        "(b) Sensör Çelişki Tespiti" if tr else "(b) Sensor Conflict Detection",
        fontsize=9.5, fontweight="bold", color="#0f172a",
    )

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, facecolor="#ffffff")
    plt.close(fig)
    return output_path


def plot_demo_hud_showcase(
    video_results_dir: Path,
    output_path: Path,
    lang: str = "tr",
) -> Path | None:
    """Kaydedilmiş saf M1 araç kamerası HUD çıktılarından (`frames.jsonl` + `frames/*.jpg`) 2x2 panel oluşturur."""
    tr = lang.lower() == "tr"
    if not video_results_dir.exists():
        return None

    pool: list[tuple[str, Path, dict[str, Any]]] = []
    for sub in sorted(video_results_dir.iterdir()):
        if not sub.is_dir():
            continue
        jpath = sub / "frames.jsonl"
        fdir = sub / "frames"
        if not jpath.exists() or not fdir.exists():
            continue
        for rec in _load_jsonl(jpath):
            f_img = fdir / f"frame_{int(rec['frame_idx']):06d}.jpg"
            # Tam 3-kare geçmişi oluşmuş kareleri tercih et
            if f_img.exists() and len(rec.get("m1_output", {}).get("temporal_window", [])) >= 3:
                pool.append((sub.name, f_img, rec))

    if len(pool) < 4:
        return None

    used_keys: set[tuple[str, int]] = set()

    def _pick_best(
        predicate: Any,
        score_fn: Any,
    ) -> tuple[str, Path, dict[str, Any]] | None:
        ranked = sorted(
            (item for item in pool if predicate(item)),
            key=score_fn,
            reverse=True,
        )
        for slug, img_p, rec in ranked:
            fidx = int(rec["frame_idx"])
            # Aynı videodan birbirine yakın kare seçilmesini önle (>= 60 kare ~ 2.0 sn fark)
            if any(s == slug and abs(fidx - u_idx) < 60 for s, u_idx in used_keys):
                continue
            used_keys.add((slug, fidx))
            return (slug, img_p, rec)
        return None

    # (a) Düşük Risk: PASS + LOW + KEEP_ACTIVE
    p_a = _pick_best(
        lambda x: x[2]["m1_output"]["m1_gate_status"] == "PASS"
        and x[2]["m1_output"]["risk_class"] == "LOW"
        and x[2]["m2_output"]["steering_state"] == "KEEP_ACTIVE",
        lambda x: float(x[2]["m1_output"]["risk_probs"]["LOW"]),
    ) or _pick_best(
        lambda x: x[2]["m1_output"]["m1_gate_status"] == "PASS",
        lambda x: -float(x[2]["m1_output"]["risk_score"]),
    )

    # (b) Orta Risk / Uyarı: PASS + MEDIUM + CAUTION_HANDS_ON
    p_b = _pick_best(
        lambda x: x[2]["m1_output"]["m1_gate_status"] == "PASS"
        and x[2]["m1_output"]["risk_class"] == "MEDIUM"
        and x[2]["m2_output"]["steering_state"] == "CAUTION_HANDS_ON",
        lambda x: float(x[2]["m1_output"]["risk_probs"]["MEDIUM"]),
    ) or _pick_best(
        lambda x: x[2]["m2_output"]["steering_state"] == "CAUTION_HANDS_ON",
        lambda x: float(x[2]["m1_output"]["risk_probs"]["MEDIUM"]),
    )

    # (c) Yüksek Görsel Belirsizlik / Gece Kilidi: HARD_DISENGAGE + high_visual_entropy (tercihen night)
    p_c = (
        _pick_best(
            lambda x: x[2]["m1_output"]["m1_gate_status"] == "HARD_DISENGAGE"
            and "high_visual_entropy" in x[2]["m1_output"].get("m1_gate_reasons", [])
            and x[2].get("sensor_context", {}).get("timeofday") == "night",
            lambda x: float(x[2]["m1_output"]["visual_entropy"]),
        )
        or _pick_best(
            lambda x: x[2]["m1_output"]["m1_gate_status"] == "HARD_DISENGAGE"
            and "high_visual_entropy" in x[2]["m1_output"].get("m1_gate_reasons", []),
            lambda x: float(x[2]["m1_output"]["visual_entropy"]),
        )
        or _pick_best(
            lambda x: x[2]["m1_output"]["m1_gate_status"] == "HARD_DISENGAGE"
            and x[2].get("sensor_context", {}).get("timeofday") == "night",
            lambda x: float(x[2]["m1_output"]["risk_score"]),
        )
    )

    # (d) Yoğun Şehir Trafiği Yüksek Risk Kilidi: HARD_DISENGAGE + high_risk_prob_exceeded (tercihen gündüz/NYC)
    p_d = _pick_best(
        lambda x: x[2]["m1_output"]["m1_gate_status"] == "HARD_DISENGAGE"
        and "high_risk_prob_exceeded" in x[2]["m1_output"].get("m1_gate_reasons", [])
        and x[2].get("sensor_context", {}).get("timeofday") == "daytime",
        lambda x: float(x[2]["m1_output"]["risk_probs"]["HIGH"]),
    ) or _pick_best(
        lambda x: x[2]["m1_output"]["m1_gate_status"] == "HARD_DISENGAGE",
        lambda x: float(x[2]["m1_output"]["risk_probs"]["HIGH"]),
    )

    picks = [p for p in (p_a, p_b, p_c, p_d) if p is not None]
    while len(picks) < 4:
        extra = _pick_best(lambda _: True, lambda x: float(x[2]["m1_output"]["risk_score"]))
        if extra is None:
            return None
        picks.append(extra)

    def _make_caption(idx_letter: str, rec: dict[str, Any]) -> str:
        m1 = rec["m1_output"]
        m2 = rec["m2_output"]
        gate = m1["m1_gate_status"]
        rcls = m1["risk_class"]
        state = m2["steering_state"]
        reasons = m1.get("m1_gate_reasons", [])
        if gate == "HARD_DISENGAGE" and "high_visual_entropy" in reasons:
            h_v = float(m1["visual_entropy"])
            return (
                f"({idx_letter}) Görsel Belirsizlik (H={h_v:.2f} > 0.972) → HARD_DISENGAGE"
                if tr
                else f"({idx_letter}) Visual Uncertainty (H={h_v:.2f} > 0.972) → HARD_DISENGAGE"
            )
        if gate == "HARD_DISENGAGE":
            ph = float(m1["risk_probs"]["HIGH"])
            return (
                f"({idx_letter}) Yoğun Trafik Yüksek Risk (P(HIGH)={ph:.2f}) → HARD_DISENGAGE"
                if tr
                else f"({idx_letter}) Dense Traffic High Risk (P(HIGH)={ph:.2f}) → HARD_DISENGAGE"
            )
        sc = float(m1["risk_score"])
        if rcls == "LOW":
            return (
                f"({idx_letter}) Düşük Risk (Skor={sc:.2f}) → PASS · {state}"
                if tr
                else f"({idx_letter}) Low Risk (Score={sc:.2f}) → PASS · {state}"
            )
        return (
            f"({idx_letter}) Orta Risk (Skor={sc:.2f}) → PASS · {state}"
            if tr
            else f"({idx_letter}) Moderate Risk (Score={sc:.2f}) → PASS · {state}"
        )

    candidates = [
        (item[1], _make_caption(ltr, item[2]))
        for ltr, item in zip(("a", "b", "c", "d"), picks[:4], strict=True)
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12.4, 7.4), dpi=300, facecolor="#ffffff")
    for ax, (img_p, cap) in zip(axes.flat, candidates, strict=True):
        img = np.asarray(Image.open(img_p).convert("RGB"))
        ax.imshow(img)
        ax.set_title(cap, fontsize=8.8, fontweight="bold", color="#0f172a", pad=5)
        ax.axis("off")

    fig.subplots_adjust(wspace=0.03, hspace=0.11)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)
    return output_path


def export_yzm5110_tables(
    m1_summary_path: Path,
    m1_outputs_dir: Path,
    failure_cases_path: Path,
    tables_out_dir: Path,
    rtx_profile_path: Path | None = None,
) -> list[Path]:
    """Kaydedilmiş M1 sonuç JSON/JSONL dosyalarından rapordaki tüm özet tabloları CSV olarak üretir."""
    tables_out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    m1_sum = _load_json(m1_summary_path)
    evals = m1_sum["models_evaluation"]

    # Tablo 1: M1 Unimodal vs Multimodal & Modality Dropout Ablasyonu
    t1_path = tables_out_dir / "table1_m1_baselines_and_ablation.csv"
    with t1_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "model", "clean_macro_f1", "clean_accuracy", "clean_high_recall",
            "all_missing_macro_f1", "dawn_zeroshot_macro_f1", "clean_ece",
            "clean_aurc", "clean_auroc_error_det",
        ])
        for m in ("aux_only", "camera_only", "multimodal_no_dropout", "multimodal"):
            c = evals[m]["bdd100k_test_clean"]
            ms = evals[m]["bdd100k_test_all_missing_aux"]
            dw = evals[m]["adverse_domain_shift"]
            w.writerow([
                m, c["macro_f1"], c["accuracy"], c["recall_high"],
                ms["macro_f1"], dw["macro_f1"], c["ece"],
                c["aurc"], c["auroc_error_detection"],
            ])
    written.append(t1_path)

    # Tablo 2: M1 Sert Emniyet Kilidi Ablasyonu (Lock OFF vs Lock ON)
    t2_path = tables_out_dir / "table2_m1_safety_lock_ablation.csv"
    with t2_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "split", "num_samples", "pass_coverage_pct", "locked_pct",
            "gt_high_false_green_lock_off_pct", "gt_high_false_green_lock_on_pct",
            "gt_high_safe_handling_lock_off_pct", "gt_high_safe_handling_lock_on_pct",
        ])
        for sname, fname in (
            ("bdd100k_test", "m1_outputs_test.jsonl"),
            ("dawn_adverse_test", "m1_outputs_adverse_test.jsonl"),
        ):
            rows = _load_jsonl(m1_outputs_dir / fname)
            if not rows:
                continue
            tot = len(rows)
            passed = [r for r in rows if r["m1_output"]["m1_gate_status"] == "PASS"]
            gt_h = [r for r in rows if r["gt_risk_class"] == "HIGH"]
            nh = max(1, len(gt_h))
            fg_off = 100.0 * sum(r["m1_output"]["risk_class"] == "LOW" for r in gt_h) / nh
            fg_on = 100.0 * sum(
                r["m1_output"]["risk_class"] == "LOW" and r["m1_output"]["m1_gate_status"] == "PASS"
                for r in gt_h
            ) / nh
            safe_off = 100.0 * sum(r["m1_output"]["risk_class"] == "HIGH" for r in gt_h) / nh
            safe_on = 100.0 * sum(
                r["m1_output"]["risk_class"] == "HIGH"
                or r["m1_output"]["m1_gate_status"] == "HARD_DISENGAGE"
                for r in gt_h
            ) / nh
            w.writerow([
                sname, tot, round(100.0 * len(passed) / tot, 2),
                round(100.0 * (tot - len(passed)) / tot, 2),
                round(fg_off, 2), round(fg_on, 2),
                round(safe_off, 2), round(safe_on, 2),
            ])
    written.append(t2_path)

    # Tablo 3: Stres Testleri (Kamera Bozulmaları + Sensör Çelişkisi)
    t3_path = tables_out_dir / "table3_m1_stress_tests.csv"
    stress = m1_sum["stress_tests"]
    with t3_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["test_name", "hard_disengage_or_detection_pct", "false_green_pct", "degraded_macro_f1"])
        for ctype, vals in stress["camera_corruptions"].items():
            w.writerow([
                ctype, vals["hard_disengage_rate_pct"],
                vals["false_green_rate_pct"], vals["degraded_macro_f1"],
            ])
        sc = stress["sensor_conflict"]
        w.writerow(["sensor_conflict_day_to_night_fog", sc["conflict_detection_rate_pct"], "", sc["conflicted_macro_f1"]])
    written.append(t3_path)

    # Tablo 4: Lokal RTX 3050 M1 Kaynak ve Gecikme Profili
    if rtx_profile_path is not None and rtx_profile_path.exists():
        t4_path = tables_out_dir / "table4_m1_rtx3050_resources.csv"
        prof = _load_json(rtx_profile_path)["models"]
        with t4_path.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["model", "params_millions", "checkpoint_mb", "warm_latency_mean_ms", "warm_latency_p95_ms", "peak_vram_mb"])
            for m, d in prof.items():
                w.writerow([m, d["params_millions"], d["checkpoint_mb"], d["warm_latency_mean_ms"], d["warm_latency_p95_ms"], d["peak_vram_mb"]])
        written.append(t4_path)

    # Tablo 5: En Yüksek Güvenli 12 Hata Örneği
    if failure_cases_path.exists():
        t5_path = tables_out_dir / "table5_top12_failure_cases.csv"
        fc = _load_json(failure_cases_path).get("failure_cases", [])
        with t5_path.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["sample_id", "weather", "timeofday", "scene", "gt_class", "pred_class", "confidence"])
            for item in fc:
                w.writerow([
                    item["sample_id"], item["weather"], item["timeofday"], item["scene"],
                    item["gt_class"], item["pred_class"], item["confidence"],
                ])
        written.append(t5_path)

    return written
