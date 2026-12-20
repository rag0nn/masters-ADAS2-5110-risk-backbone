"""YZM5110 tablo ve grafik üretici: YALNIZCA kaydedilmiş sonuç dosyalarını okur.

Hesaplama veya model çıkarımı yapmaz (`GEMINI.md` Kural 3); `results/yzm5110/`,
`results/yzm5109/`, `data/m1_outputs/` ve `results/video_inference/` altındaki
kaydedilmiş çıktılardan Türkçe ve İngilizce 300 DPI figürler ile CSV/MD tablolar üretir.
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


def _draw_box(
    ax: plt.Axes,
    cx: float,
    cy: float,
    w: float,
    h: float,
    text: str,
    facecolor: str = "#f8fafc",
    edgecolor: str = "#334155",
    textcolor: str = "#0f172a",
    fontsize: float = 8.2,
    bold: bool = False,
    lw: float = 1.4,
    radius: float = 0.014,
) -> tuple[float, float, float, float]:
    """Merkezi `(cx, cy)` olan yuvarlatılmış kutu ve ortalanmış metin çizer."""
    x0, y0 = cx - w / 2.0, cy - h / 2.0
    patch = FancyBboxPatch(
        (x0, y0),
        w,
        h,
        boxstyle=f"round,pad=0.006,rounding_size={radius}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        zorder=3,
    )
    ax.add_patch(patch)
    ax.text(
        cx,
        cy,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight="bold" if bold else "normal",
        color=textcolor,
        linespacing=1.22,
        zorder=4,
    )
    return (x0, y0, x0 + w, y0 + h)


def _draw_arrow(
    ax: plt.Axes,
    p1: tuple[float, float],
    p2: tuple[float, float],
    label: str = "",
    color: str = "#475569",
    lw: float = 1.35,
    dashed: bool = False,
    rad: float = 0.0,
    label_offset: tuple[float, float] = (0.0, 0.0),
    fontsize: float = 7.2,
) -> None:
    """İki nokta arasına ok ve isteğe bağlı kenar etiketi çizer."""
    arrow = FancyArrowPatch(
        p1,
        p2,
        arrowstyle="-|>,head_length=5.5,head_width=3.4",
        connectionstyle=f"arc3,rad={rad}",
        color=color,
        linewidth=lw,
        linestyle="--" if dashed else "-",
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
            color=color,
            fontweight="bold",
            bbox={
                "boxstyle": "round,pad=0.18",
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.88,
            },
            zorder=5,
        )


def plot_m1_architecture_flowchart(output_path: Path, lang: str = "tr") -> Path:
    """`notes.md` içindeki uçtan uca M1 3-Başlıklı Füzyon ve Sert Emniyet Kilidi şemasını 300 DPI çizer."""
    tr = lang.lower() == "tr"
    fig, ax = plt.subplots(figsize=(13.5, 11.2), dpi=300)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    title = (
        "DriveGuard Uçtan Uca M1 Algı, 3-Başlıklı Füzyon ve 6-Adımlı Sert Emniyet Kilidi Akışı"
        if tr
        else "DriveGuard End-to-End M1 Perception, 3-Head Fusion, and 6-Step Hard Safety Lock Flow"
    )
    ax.text(0.50, 0.982, title, ha="center", va="top", fontsize=12.5, fontweight="bold", color="#0f172a")

    # Arka plan katman şeritleri
    bands = [
        (0.752, 0.960, "#eff6ff", "1. Girdi & Kodlayıcılar" if tr else "1. Inputs & Modality Encoders"),
        (0.556, 0.742, "#f5f3ff", "2. 3-Başlıklı Füzyon & Kalibrasyon (Adım 1)" if tr else "2. Joint 3-Head Fusion & Calibration (Step 1)"),
        (0.294, 0.546, "#fffbeb", "3. Emniyet Teşhisleri & Yan Bayraklar (Adım 2–5)" if tr else "3. Safety Diagnostics & Side Flags (Steps 2–5)"),
        (0.012, 0.284, "#fef2f2", "4. Sert Emniyet Kilidi (Adım 6) & M2 Kaskadı" if tr else "4. Hard Safety Lock (Step 6) & M2 Cascade"),
    ]
    for y0, y1, bg, btitle in bands:
        rect = FancyBboxPatch(
            (0.015, y0),
            0.97,
            y1 - y0,
            boxstyle="round,pad=0.004,rounding_size=0.012",
            facecolor=bg,
            edgecolor="#cbd5e1",
            linewidth=0.9,
            zorder=0,
        )
        ax.add_patch(rect)
        ax.text(0.026, y1 - 0.008, btitle, ha="left", va="top", fontsize=8.3, fontweight="bold", color="#475569", zorder=1)

    # Satır 1: Girdiler
    _draw_box(
        ax, 0.25, 0.892, 0.28, 0.052,
        "Ön Kamera (RGB 224×224)\nAna Modalite" if tr else "Front Camera (RGB 224×224)\nPrimary Modality",
        facecolor="#dbeafe", edgecolor="#1d4ed8", bold=True, fontsize=8.5,
    )
    _draw_box(
        ax, 0.75, 0.892, 0.34, 0.052,
        "Yardımcı Sensörler: weather / timeofday / scene\n(İndeks 0 = MISSING)" if tr else "Auxiliary Sensors: weather / timeofday / scene\n(Index 0 = MISSING)",
        facecolor="#e0f2fe", edgecolor="#0369a1", bold=True, fontsize=8.3,
    )

    # Satır 2: Dropout & Kodlayıcılar
    _draw_box(
        ax, 0.25, 0.796, 0.29, 0.058,
        "Görsel Kodlayıcı: MambaVision-T (~31M)\n(Hibrit CNN + Seçici SSM + Self-Attention)" if tr else "Visual Encoder: MambaVision-T (~31M)\n(Hybrid CNN + Selective SSM + Self-Attention)",
        facecolor="#ffffff", edgecolor="#1e40af", bold=True, fontsize=8.1,
    )
    _draw_box(
        ax, 0.61, 0.796, 0.21, 0.058,
        "%40 Modality Dropout\n(Sadece Eğitimde:\n%20 Tam + %20 Kısmi)" if tr else "40% Modality Dropout\n(Training Only:\n20% Full + 20% Partial)",
        facecolor="#fef3c7", edgecolor="#d97706", fontsize=7.6, bold=True,
    )
    _draw_box(
        ax, 0.86, 0.796, 0.21, 0.058,
        "ContextEncoder (~0.1M)\n(3×Emb(16) + 2-Katman MLP)" if tr else "ContextEncoder (~0.1M)\n(3×Emb(16) + 2-Layer MLP)",
        facecolor="#ffffff", edgecolor="#0369a1", bold=True, fontsize=7.8,
    )

    _draw_arrow(ax, (0.25, 0.866), (0.25, 0.825), color="#1d4ed8")
    _draw_arrow(ax, (0.68, 0.866), (0.61, 0.825), color="#d97706")
    _draw_arrow(ax, (0.715, 0.796), (0.755, 0.796), color="#0369a1")

    # Satır 3: Concat + 3 Logit Başlığı
    _draw_box(
        ax, 0.52, 0.706, 0.27, 0.048,
        "Concat([v_img, v_aux]) ∈ R^704 → Fusion MLP (704→256→3)" if tr else "Concat([v_img, v_aux]) ∈ R^704 → Fusion MLP (704→256→3)",
        facecolor="#ede9fe", edgecolor="#6d28d9", bold=True, fontsize=7.7,
    )
    _draw_box(
        ax, 0.22, 0.640, 0.24, 0.046,
        "camera_only_logits ∈ R^3\n{LOW, MEDIUM, HIGH}",
        facecolor="#ffffff", edgecolor="#4338ca", bold=True, fontsize=7.8,
    )
    _draw_box(
        ax, 0.52, 0.635, 0.24, 0.046,
        "fusion_logits ∈ R^3 (Ana Başlık)\n{LOW, MEDIUM, HIGH}" if tr else "fusion_logits ∈ R^3 (Main Head)\n{LOW, MEDIUM, HIGH}",
        facecolor="#ddd6fe", edgecolor="#5b21b6", bold=True, fontsize=7.8,
    )
    _draw_box(
        ax, 0.83, 0.640, 0.23, 0.046,
        "aux_only_logits ∈ R^3\n{LOW, MEDIUM, HIGH}",
        facecolor="#ffffff", edgecolor="#0284c7", bold=True, fontsize=7.8,
    )

    _draw_arrow(ax, (0.22, 0.769), (0.22, 0.663), label="v_img (R^640)", color="#1e40af", fontsize=7.0)
    _draw_arrow(ax, (0.31, 0.769), (0.45, 0.730), label="v_img (R^640)", color="#6d28d9", fontsize=6.9, label_offset=(-0.01, 0.008))
    _draw_arrow(ax, (0.79, 0.769), (0.60, 0.730), label="v_aux (R^64)", color="#6d28d9", fontsize=6.9, label_offset=(0.01, 0.008))
    _draw_arrow(ax, (0.86, 0.769), (0.84, 0.663), label="v_aux (R^64)", color="#0284c7", fontsize=7.0)
    _draw_arrow(ax, (0.52, 0.682), (0.52, 0.658), color="#5b21b6")

    # Satır 4: Adım 1 - Temperature Scaling
    _draw_box(
        ax, 0.22, 0.580, 0.25, 0.036,
        "Adım 1: Temp. Scaling (T=3.2151) → c_probs" if tr else "Step 1: Temp. Scaling (T=3.2151) → c_probs",
        facecolor="#eef2ff", edgecolor="#4338ca", fontsize=7.5, bold=True,
    )
    _draw_box(
        ax, 0.52, 0.580, 0.25, 0.036,
        "Adım 1: Temp. Scaling (T=2.8361) → f_probs" if tr else "Step 1: Temp. Scaling (T=2.8361) → f_probs",
        facecolor="#f3e8ff", edgecolor="#6d28d9", fontsize=7.5, bold=True,
    )
    _draw_box(
        ax, 0.83, 0.580, 0.23, 0.036,
        "Adım 1: Softmax (T=1.0) → a_probs" if tr else "Step 1: Softmax (T=1.0) → a_probs",
        facecolor="#e0f2fe", edgecolor="#0284c7", fontsize=7.5, bold=True,
    )
    _draw_arrow(ax, (0.22, 0.617), (0.22, 0.598), color="#4338ca")
    _draw_arrow(ax, (0.52, 0.612), (0.52, 0.598), color="#6d28d9")
    _draw_arrow(ax, (0.83, 0.617), (0.83, 0.598), color="#0284c7")

    # Satır 5: Adım 2-5 Teşhis Kutuları
    _draw_box(
        ax, 0.14, 0.455, 0.22, 0.095,
        "Adım 3: OpenCV Fiziksel Kalite\n• Laplacian blur < 12.0\n• Karanlık/Parlama > 0.85\n• Parlaklık < 25 | Merkez Tıkanık\n→ quality_flag (OK/DEG/CORRUPTED)"
        if tr
        else "Step 3: OpenCV Physical Health\n• Laplacian blur < 12.0\n• Dark / Overexposed > 0.85\n• Brightness < 25 | Center Occluded\n→ quality_flag (OK/DEG/CORRUPTED)",
        facecolor="#fff7ed", edgecolor="#c2410c", fontsize=7.1, bold=False,
    )
    _draw_box(
        ax, 0.38, 0.455, 0.21, 0.082,
        "Adım 2: Saf Görsel Belirsizlik\nShannon Entropisi H(c_probs)\n(Sensör sızıntısından yalıtılmış)\n→ visual_entropy"
        if tr
        else "Step 2: Pure Visual Uncertainty\nShannon Entropy H(c_probs)\n(Isolated from sensor leakage)\n→ visual_entropy",
        facecolor="#fefce8", edgecolor="#b45309", fontsize=7.2,
    )
    _draw_box(
        ax, 0.62, 0.455, 0.22, 0.082,
        "Adım 5: Risk Özeti & Anti-Flicker\n• risk_class = argmax(f_probs)\n• risk_score = 0.5·MED + 1.0·HIGH\n• 3-Kare (t-2,t-1,t) → flicker_flag"
        if tr
        else "Step 5: Risk Summary & Anti-Flicker\n• risk_class = argmax(f_probs)\n• risk_score = 0.5·MED + 1.0·HIGH\n• 3-Frame (t-2,t-1,t) → flicker_flag",
        facecolor="#f0fdf4", edgecolor="#15803d", fontsize=7.2,
    )
    _draw_box(
        ax, 0.86, 0.455, 0.22, 0.095,
        "Adım 4: Çift Kanallı Çelişki\n• Kanal A: JS-Div(c_probs, a_probs)\n• Kanal B: Gökyüzü parlaklık/kontrast\nconflict_score ≥ 0.45\n→ modality_conflict_flag"
        if tr
        else "Step 4: Dual-Channel Conflict\n• Ch A: JS-Div(c_probs, a_probs)\n• Ch B: Upper-sky bright./contrast\nconflict_score ≥ 0.45\n→ modality_conflict_flag",
        facecolor="#fff1f2", edgecolor="#be123c", fontsize=7.1,
    )

    # RGB'den doğrudan OpenCV ve Çelişki'ye kenar bağlantısı
    _draw_arrow(ax, (0.10, 0.902), (0.06, 0.503), label="Ham RGB" if tr else "Raw RGB", color="#c2410c", rad=0.14, fontsize=6.9, label_offset=(-0.015, 0.0))
    _draw_arrow(ax, (0.22, 0.562), (0.35, 0.496), color="#b45309")
    _draw_arrow(ax, (0.26, 0.562), (0.80, 0.503), color="#be123c", dashed=True)
    _draw_arrow(ax, (0.83, 0.562), (0.86, 0.503), color="#be123c")
    _draw_arrow(ax, (0.52, 0.562), (0.60, 0.496), color="#15803d")

    # Yan bayrak özet kutusu (M1Output telemetrisi)
    _draw_box(
        ax, 0.75, 0.328, 0.42, 0.048,
        "M1Output Telemetri Paketi: risk_class, risk_score, aux_status, modality_conflict_flag, flicker_flag"
        if tr
        else "M1Output Telemetry Bundle: risk_class, risk_score, aux_status, modality_conflict_flag, flicker_flag",
        facecolor="#f8fafc", edgecolor="#475569", fontsize=7.3, bold=True,
    )
    _draw_arrow(ax, (0.62, 0.414), (0.68, 0.352), color="#15803d")
    _draw_arrow(ax, (0.86, 0.408), (0.82, 0.352), color="#be123c")

    # Satır 6: Adım 6 - M1 Sert Emniyet Kilidi (OR Kapısı)
    _draw_box(
        ax, 0.31, 0.200, 0.52, 0.066,
        "Adım 6 — M1 Sert Emniyet Kilidi (VEYA / OR Refleks Kapısı)\n"
        "(1) quality_flag == CORRUPTED   VEYA   (2) visual_entropy > 0.972   VEYA   (3) f_probs.HIGH > 0.70"
        if tr
        else "Step 6 — M1 Hard Safety Lock (Reflex OR Gate)\n"
        "(1) quality_flag == CORRUPTED   OR   (2) visual_entropy > 0.972   OR   (3) f_probs.HIGH > 0.70",
        facecolor="#fee2e2", edgecolor="#b91c1c", textcolor="#7f1d1d", bold=True, fontsize=8.0, lw=1.8,
    )

    _draw_arrow(ax, (0.14, 0.408), (0.18, 0.236), label="CORRUPTED?", color="#b91c1c", fontsize=6.9)
    _draw_arrow(ax, (0.38, 0.414), (0.31, 0.236), label="> 0.972?", color="#b91c1c", fontsize=6.9)
    _draw_arrow(ax, (0.50, 0.562), (0.45, 0.236), label="P(HIGH) > 0.70?", color="#b91c1c", fontsize=6.9, label_offset=(0.015, -0.03))

    # Satır 7: Refleks Kilit vs M2 LLM + Post-LLM Safety Clamp
    _draw_box(
        ax, 0.22, 0.068, 0.36, 0.084,
        "HARD_DISENGAGE → Anında Refleks Kilit\nKarar: DISENGAGE_TAKEOVER\n(Post-LLM Safety Clamp: M2 LLM bu kararı\nasla yumuşatamaz — %0 False Green!)"
        if tr
        else "HARD_DISENGAGE → Instant Reflex Lock\nAction: DISENGAGE_TAKEOVER\n(Post-LLM Safety Clamp: M2 LLM can NEVER\nsoften this decision — 0% False Green!)",
        facecolor="#dc2626", edgecolor="#7f1d1d", textcolor="#ffffff", bold=True, fontsize=7.9, lw=1.8,
    )
    _draw_box(
        ax, 0.72, 0.068, 0.48, 0.084,
        "M2: Qwen2.5-1.5B-Instruct (Türkçe LoRA, r=16) + Post-LLM Clamp\n"
        "Girdi: M1Output + Araç/Lastik/Sürücü Profili + Canlı Türkçe V2X Metni\n"
        "Çıktı JSON: KEEP_ACTIVE | CAUTION_HANDS_ON | DISENGAGE_TAKEOVER"
        if tr
        else "M2: Qwen2.5-1.5B-Instruct (Turkish LoRA, r=16) + Post-LLM Clamp\n"
        "Input: M1Output + Vehicle/Tire/Driver Profile + Live Turkish V2X Alert\n"
        "Output JSON: KEEP_ACTIVE | CAUTION_HANDS_ON | DISENGAGE_TAKEOVER",
        facecolor="#ecfdf5", edgecolor="#047857", textcolor="#064e3b", bold=True, fontsize=7.8, lw=1.6,
    )

    _draw_arrow(
        ax, (0.24, 0.165), (0.22, 0.112),
        label="EVET (HARD_DISENGAGE)" if tr else "YES (HARD_DISENGAGE)",
        color="#b91c1c", lw=1.8, fontsize=7.3,
    )
    _draw_arrow(
        ax, (0.45, 0.165), (0.62, 0.112),
        label="HAYIR (PASS)" if tr else "NO (PASS)",
        color="#047857", lw=1.7, fontsize=7.3,
    )
    _draw_arrow(
        ax, (0.75, 0.304), (0.75, 0.112),
        label="M1Output Paketi" if tr else "M1Output Bundle",
        color="#475569", dashed=True, fontsize=7.0,
    )

    fig.tight_layout(pad=0.3)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_m1_comparison(m1_summary_path: Path, output_path: Path, lang: str = "tr") -> Path:
    """Unimodal vs. Multimodal (Temiz, ALL_MISSING, DAWN ve HIGH Recall) karşılaştırma grafiği çizer."""
    tr = lang.lower() == "tr"
    data = _load_json(m1_summary_path)["models_evaluation"]
    models = ["aux_only", "camera_only", "multimodal_no_dropout", "multimodal"]
    labels = (
        ["Aux-Only\n(MLP)", "Camera-Only\n(MambaVision-T)", "Multimodal\n(Dropout Yok)", "Multimodal\n(%40 Mod. Dropout)"]
        if tr
        else ["Aux-Only\n(MLP)", "Camera-Only\n(MambaVision-T)", "Multimodal\n(No Dropout)", "Multimodal\n(40% Mod. Dropout)"]
    )

    clean_f1 = [data[m]["bdd100k_test_clean"]["macro_f1"] for m in models]
    miss_f1 = [data[m]["bdd100k_test_all_missing_aux"]["macro_f1"] for m in models]
    high_rec = [data[m]["bdd100k_test_clean"]["recall_high"] for m in models]
    dawn_f1 = [data[m]["adverse_domain_shift"]["macro_f1"] for m in models]

    x = np.arange(len(models))
    w = 0.20

    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=300)
    b1 = ax.bar(
        x - 1.5 * w, clean_f1, w,
        label="BDD100K-Test Macro-F1 (Temiz)" if tr else "BDD100K-Test Macro-F1 (Clean)",
        color="#2563eb",
    )
    b2 = ax.bar(
        x - 0.5 * w, miss_f1, w,
        label="BDD100K-Test Macro-F1 (ALL_MISSING)",
        color="#0ea5e9",
    )
    b3 = ax.bar(
        x + 0.5 * w, high_rec, w,
        label="HIGH-Risk Recall (Temiz)" if tr else "HIGH-Risk Recall (Clean)",
        color="#dc2626",
    )
    b4 = ax.bar(
        x + 1.5 * w, dawn_f1, w,
        label="DAWN Sıfır-Atış Macro-F1" if tr else "DAWN Zero-Shot Macro-F1",
        color="#f59e0b",
    )

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.2f}",
                (bar.get_x() + bar.get_width() / 2, h),
                ha="center",
                va="bottom",
                fontsize=8,
                xytext=(0, 2),
                textcoords="offset points",
            )

    ax.set_ylabel("Skor (0 – 1)" if tr else "Score (0 – 1)")
    ax.set_title(
        "M1 Algı Karşılaştırması: Unimodal vs. Multimodal (BDD100K-Test & DAWN, seed=42)"
        if tr
        else "M1 Perception Comparison: Unimodal vs. Multimodal (BDD100K-Test & DAWN, seed=42)"
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.0, 1.05)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper left", frameon=True, fontsize=8.5)
    fig.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    return output_path


def plot_m1_stress_failsafe(m1_summary_path: Path, output_path: Path, lang: str = "tr") -> Path:
    """Kamera bozulmalarında HARD_DISENGAGE vs. False Green oranlarını ve sensör çelişkisini çizer."""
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
    w = 0.35

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11, 4.6), dpi=300, gridspec_kw={"width_ratios": [3.2, 1.2]}
    )
    b1 = ax1.bar(x - w / 2, hard_rates, w, label="HARD_DISENGAGE (%)", color="#16a34a")
    b2 = ax1.bar(x + w / 2, false_green, w, label="False Green (%)", color="#dc2626")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.annotate(
                f"{h:.1f}%",
                (bar.get_x() + bar.get_width() / 2, h),
                ha="center",
                va="bottom",
                fontsize=8,
                xytext=(0, 2),
                textcoords="offset points",
            )
    ax1.set_xticks(x)
    ax1.set_xticklabels(pretty)
    ax1.set_ylim(0, 115)
    ax1.set_ylabel("Oran (%)" if tr else "Rate (%)")
    ax1.set_title(
        "M1 Sert Emniyet Kilidi: Kamera Bozulma Stres Testi"
        if tr
        else "M1 Hard Safety Lock: Camera Corruption Stress Test"
    )
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend(loc="upper right", fontsize=8.5)

    clabel = "Gündüz +\nNight/Foggy" if tr else "Daytime +\nNight/Foggy"
    ax2.bar([clabel], [conflict_rate], width=0.45, color="#ea580c")
    ax2.annotate(
        f"{conflict_rate:.1f}%",
        (0, conflict_rate),
        ha="center",
        va="bottom",
        fontsize=9,
        xytext=(0, 3),
        textcoords="offset points",
    )
    ax2.set_ylim(0, 115)
    ax2.set_title("Çift Kanallı\nSensör Çelişkisi" if tr else "Dual-Channel\nSensor Conflict")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    return output_path


def plot_m2_llm_ablation(yzm5109_dir: Path, output_path: Path, lang: str = "tr") -> Path:
    """M2 Qwen2.5-1.5B (Zero-Shot, Rubrik ve LoRA FP16/INT8/NF4) performans ve VRAM grafiği çizer."""
    tr = lang.lower() == "tr"
    specs = [
        ("E1_zero_shot_fp16_summary.json", "E1\nZero-Shot\n(FP16)"),
        ("E2_rubric_fp16_summary.json", "E2\nRubrik\n(FP16)" if tr else "E2\nRubric\n(FP16)"),
        ("E3_lora_fp16_s42_summary.json", "E3\nLoRA\n(FP16)"),
        ("E4_lora_int8_s42_summary.json", "E4\nLoRA\n(INT8)"),
        ("E5_lora_nf4_s42_summary.json", "E5\nLoRA\n(NF4 4-bit)"),
    ]
    labels, f1s, escs, flicks, vrams = [], [], [], [], []
    for fname, lbl in specs:
        p = yzm5109_dir / fname
        if not p.exists():
            continue
        d = _load_json(p)["splits"]["bdd100k_test"]
        labels.append(lbl)
        f1s.append(d["macro_f1"] * 100.0)
        escs.append(d["contextual_escalation_acc_pct"])
        flicks.append(d["anti_flicker_acc_pct"])
        vrams.append(d["peak_vram_mb"])

    x = np.arange(len(labels))
    w = 0.25

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.0, 4.8), dpi=300, gridspec_kw={"width_ratios": [2.7, 1.4]}
    )
    b1 = ax1.bar(x - w, f1s, w, label="Macro-F1 (%)", color="#2563eb")
    b2 = ax1.bar(
        x, escs, w,
        label="Bağlamsal Yükseltme (%)" if tr else "Contextual Escalation (%)",
        color="#7c3aed",
    )
    b3 = ax1.bar(x + w, flicks, w, label="Anti-Flicker (%)", color="#059669")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.annotate(
                f"{h:.1f}",
                (bar.get_x() + bar.get_width() / 2, h),
                ha="center",
                va="bottom",
                fontsize=7.3,
                xytext=(0, 2),
                textcoords="offset points",
            )
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0, 115)
    ax1.set_ylabel("Başarı (%)" if tr else "Score (%)")
    ax1.set_title(
        "M2 Qwen2.5-1.5B (Türkçe): Zero-Shot / Rubrik vs. LoRA & Kuantizasyon"
        if tr
        else "M2 Qwen2.5-1.5B (Turkish): Zero-Shot / Rubric vs. LoRA & Quantization"
    )
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend(loc="upper left", fontsize=8.3)

    colors = ["#64748b", "#94a3b8", "#2563eb", "#0891b2", "#16a34a"][: len(x)]
    bars_v = ax2.bar(x, vrams, width=0.52, color=colors)
    ax2.axhline(
        3072,
        color="#dc2626",
        linestyle="--",
        linewidth=1.2,
        label="RTX 3050 Hedefi (3 GB)" if tr else "RTX 3050 Budget (3 GB)",
    )
    for bar in bars_v:
        h = bar.get_height()
        ax2.annotate(
            f"{h:.0f}",
            (bar.get_x() + bar.get_width() / 2, h),
            ha="center",
            va="bottom",
            fontsize=7.8,
            xytext=(0, 2),
            textcoords="offset points",
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.0)
    ax2.set_ylim(0, 4400)
    ax2.set_ylabel("Colab Peak VRAM (MB)")
    ax2.set_title("Tepe Bellek (Peak VRAM)" if tr else "Peak Memory (VRAM)")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.legend(loc="upper right", fontsize=7.8)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    return output_path


def plot_demo_hud_showcase(
    video_results_dir: Path,
    output_path: Path,
    lang: str = "tr",
) -> Path | None:
    """Kaydedilmiş gerçek araç kamerası HUD karelerinden 2x2 gösterim paneli oluşturur."""
    tr = lang.lower() == "tr"
    sf_frames = video_results_dir / "dashcam_moments_leading_up_to_the_fatal_shooting_of_oliv" / "frames"
    nyc_frames = video_results_dir / "dashcam_nyc_front_camera_video_manhattan_new_york" / "frames"

    candidates = [
        (
            sf_frames / "frame_000210.jpg",
            "(a) Normal Sürüş → KEEP_ACTIVE (Yeşil)" if tr else "(a) Typical Driving → KEEP_ACTIVE (Green)",
        ),
        (
            sf_frames / "frame_000216.jpg",
            "(b) Orta Risk / Uyarı → CAUTION_HANDS_ON (Sarı)" if tr else "(b) Moderate Risk / Caution → CAUTION_HANDS_ON (Amber)",
        ),
        (
            sf_frames / "frame_000234.jpg",
            "(c) Yüksek Görsel Entropi (1.087 > 0.972) → HARD_DISENGAGE" if tr else "(c) High Visual Entropy (1.087 > 0.972) → HARD_DISENGAGE",
        ),
        (
            nyc_frames / "frame_000180.jpg",
            "(d) Yoğun Şehir Trafiği P(HIGH)=0.88 > 0.70 → HARD_DISENGAGE" if tr else "(d) Dense Urban Traffic P(HIGH)=0.88 > 0.70 → HARD_DISENGAGE",
        ),
    ]
    if not all(p.exists() for p, _ in candidates):
        return None

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 7.8), dpi=300)
    for ax, (img_p, cap) in zip(axes.flat, candidates, strict=True):
        img = np.asarray(Image.open(img_p).convert("RGB"))
        ax.imshow(img)
        ax.set_title(cap, fontsize=9.2, fontweight="bold", pad=5)
        ax.axis("off")

    sup = (
        "Lokal RTX 3050 (1.97 GB VRAM) Üzerinde Gerçek Araç Kamerası Videoları (Adım=3x) Canlı M1→M2 HUD Çıktıları"
        if tr
        else "Live M1→M2 HUD Outputs on Real Dashcam Footage (Stride=3x) Running on Local RTX 3050 (1.97 GB VRAM)"
    )
    fig.suptitle(sup, fontsize=11.5, fontweight="bold", y=0.99)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path


def export_yzm5110_tables(
    m1_summary_path: Path,
    m1_outputs_dir: Path,
    yzm5109_dir: Path,
    failure_cases_path: Path,
    tables_out_dir: Path,
) -> list[Path]:
    """Kaydedilmiş sonuç JSON/JSONL dosyalarından rapordaki tüm özet tabloları CSV olarak üretir."""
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

    # Tablo 2: M1 Sert Emniyet Kilidi Ablasyonu (Lock OFF vs Lock ON — kaydedilmiş M1Output JSONL)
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

    # Tablo 4: M2 LLM Ablasyonu ve Donanım Maliyetleri
    t4_path = tables_out_dir / "table4_m2_ablation_and_resources.csv"
    with t4_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "exp_name", "quantization", "bdd100k_macro_f1", "json_valid_pct",
            "disengage_recall_pct", "false_green_on_disengage_pct",
            "contextual_escalation_pct", "anti_flicker_pct",
            "dawn_escalation_pct", "dawn_anti_flicker_pct",
            "mean_latency_sec", "tokens_per_sec", "colab_peak_vram_mb",
        ])
        for fname in (
            "E1_zero_shot_fp16_summary.json",
            "E2_rubric_fp16_summary.json",
            "E3_lora_fp16_s42_summary.json",
            "E4_lora_int8_s42_summary.json",
            "E5_lora_nf4_s42_summary.json",
        ):
            p = yzm5109_dir / fname
            if not p.exists():
                continue
            d = _load_json(p)
            b = d["splits"]["bdd100k_test"]
            a = d["splits"]["adverse_test"]
            w.writerow([
                d["exp_name"], d["quantization"], b["macro_f1"], b["json_schema_validity_pct"],
                b["disengage_recall_pct"], b["false_green_on_disengage_pct"],
                b["contextual_escalation_acc_pct"], b["anti_flicker_acc_pct"],
                a["contextual_escalation_acc_pct"], a["anti_flicker_acc_pct"],
                b["mean_latency_sec"], b["mean_tokens_per_sec"], b["peak_vram_mb"],
            ])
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
