"""Kaydedilmiş JSON/JSONL sonuçlarından tüm YZM5110 rapor tablo ve grafiklerini tek komutla üretir."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from r4driveguard.tools.vi.plot_yzm5110 import (
    export_yzm5110_tables,
    plot_demo_hud_showcase,
    plot_m1_architecture_flowchart,
    plot_m1_comparison,
    plot_m1_stress_failsafe,
    plot_m2_llm_ablation,
)


def main() -> None:
    """`results/yzm5110/` ve `results/yzm5109/` çıktılarından TR/EN 300 DPI figür ve CSV tabloları üretir."""
    parser = argparse.ArgumentParser(description="YZM5110 rapor tablo ve figürlerini üret.")
    parser.add_argument(
        "--m1-summary",
        type=Path,
        default=Path("results/yzm5110/yzm5110_m1_summary_seed42.json"),
    )
    parser.add_argument("--m1-outputs-dir", type=Path, default=Path("data/m1_outputs"))
    parser.add_argument("--m2-dir", type=Path, default=Path("results/yzm5109"))
    parser.add_argument(
        "--failure-cases",
        type=Path,
        default=Path("results/yzm5110/failure_cases_seed42.json"),
    )
    parser.add_argument("--video-results-dir", type=Path, default=Path("results/video_inference"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/yzm5110/figures"))
    parser.add_argument("--tables-dir", type=Path, default=Path("results/yzm5110/tables"))
    args = parser.parse_args()

    generated_figs: list[Path] = []
    for lang in ("tr", "en"):
        generated_figs.append(
            plot_m1_architecture_flowchart(args.out_dir / f"fig0_m1_architecture_flow_{lang}.png", lang=lang)
        )
        generated_figs.append(
            plot_m1_comparison(args.m1_summary, args.out_dir / f"fig1_m1_models_comparison_{lang}.png", lang=lang)
        )
        generated_figs.append(
            plot_m1_stress_failsafe(args.m1_summary, args.out_dir / f"fig2_m1_stress_failsafe_{lang}.png", lang=lang)
        )
        generated_figs.append(
            plot_m2_llm_ablation(args.m2_dir, args.out_dir / f"fig3_m2_llm_comparison_{lang}.png", lang=lang)
        )
        hud_fig = plot_demo_hud_showcase(
            args.video_results_dir, args.out_dir / f"fig4_demo_hud_showcase_{lang}.png", lang=lang
        )
        if hud_fig is not None:
            generated_figs.append(hud_fig)

    # Geriye dönük uyumluluk için varsayılan (TR) dosya adlarını da güncelle
    for base in (
        "fig0_m1_architecture_flow",
        "fig1_m1_models_comparison",
        "fig2_m1_stress_failsafe",
        "fig3_m2_llm_comparison",
        "fig4_demo_hud_showcase",
    ):
        src = args.out_dir / f"{base}_tr.png"
        if src.exists():
            shutil.copy2(src, args.out_dir / f"{base}.png")

    tables = export_yzm5110_tables(
        m1_summary_path=args.m1_summary,
        m1_outputs_dir=args.m1_outputs_dir,
        yzm5109_dir=args.m2_dir,
        failure_cases_path=args.failure_cases,
        tables_out_dir=args.tables_dir,
    )

    print("[OK] Üretilen 300 DPI figürler:")
    for fp in generated_figs:
        print(f"  - {fp}")
    print("[OK] Üretilen CSV tablolar:")
    for tp in tables:
        print(f"  - {tp}")


if __name__ == "__main__":
    main()
