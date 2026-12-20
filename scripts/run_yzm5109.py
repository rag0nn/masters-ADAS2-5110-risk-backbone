"""YZM5109 / YZM5110 M2 Türkçe Yapılandırılmış Çıktı LLM (E1-E5) değerlendirme CLI aracı.

Her deney için şunları ölçer ve `results/yzm5109/` altına JSON olarak yazar:
- JSON Şema Geçerliliği (%)
- 3-Sınıflı Macro-F1 ve DISENGAGE Recall (%)
- Ham Unsafe Downgrade / False Green Oranı (%) (`enforce_post_llm_clamp=False`)
- Bağlamsal Yükseltme (Contextual Escalation) ve Anti-Flicker Doğruluğu (%)
- Gerçek Donanım Ölçümleri: Peak VRAM (MB), Latency (sn/örnek) ve Tokens/sec
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from sklearn.metrics import f1_score
from tqdm.auto import tqdm

from r4driveguard.config import load_config
from r4driveguard.constants import STEERING_STATES
from r4driveguard.data.prepare_bdd100k import load_jsonl, save_jsonl
from r4driveguard.models.llm_advisor import M2LLMAdvisor
from r4driveguard.schemas import M2Input
from r4driveguard.tools.metrics import compute_m2_safety_metrics
from r4driveguard.tools.profiling import get_peak_vram_mb, reset_peak_vram


def evaluate_m2_split(
    advisor: M2LLMAdvisor,
    dataset_path: Path,
    max_samples: int | None = None,
    batch_size: int = 16,
    single_latency_samples: int = 10,
    desc: str = "M2 Değerlendirme",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Bir M2 test bölünmesinde toplu çıkarım + tekil latency ölçümü yapar."""
    rows = load_jsonl(dataset_path)
    if max_samples is not None:
        rows = rows[:max_samples]

    reset_peak_vram()
    eval_records: list[dict[str, Any]] = []
    detailed_preds: list[dict[str, Any]] = []
    single_latencies: list[float] = []
    single_tps: list[float] = []

    # Gerçek tek-örnek gecikmesini (sn/örnek ve tok/s) ilk birkaç örnekte batch=1 ile ölç.
    n_single = min(single_latency_samples, len(rows)) if batch_size > 1 else len(rows)
    for row in tqdm(rows[:n_single], desc=f"{desc} (latency b=1)", leave=False):
        m2_in = M2Input.model_validate(row["m2_input"])
        gt = row["m2_target"]
        res = advisor.predict(m2_in)
        pred_obj = res["parsed_output"]
        pred_state = pred_obj.steering_state if pred_obj is not None else None
        single_latencies.append(float(res["latency_sec"]))
        single_tps.append(float(res["tokens_per_sec"]))
        eval_records.append(
            {
                "gt_state": gt["steering_state"],
                "pred_state": pred_state,
                "json_valid": res["json_valid"],
                "gt_escalated": bool(gt["escalated_by_context"]),
                "is_flicker": bool(m2_in.m1_output.flicker_flag),
            }
        )
        detailed_preds.append(
            {
                "id": row["id"],
                "gt_state": gt["steering_state"],
                "pred_state": pred_state,
                "json_valid": res["json_valid"],
                "parse_error": res["parse_error"],
                "raw_text": res["raw_text"],
                "latency_sec": res["latency_sec"],
                "tokens_per_sec": res["tokens_per_sec"],
            }
        )

    # Kalan örnekleri toplu (batch_size) olarak 8x-10x hızlı değerlendir.
    remaining = rows[n_single:]
    for start in tqdm(range(0, len(remaining), batch_size), desc=f"{desc} (b={batch_size})", leave=False):
        chunk = remaining[start : start + batch_size]
        m2_inputs = [M2Input.model_validate(r["m2_input"]) for r in chunk]
        batch_res = advisor.predict_batch(m2_inputs)
        for row, m2_in, res in zip(chunk, m2_inputs, batch_res):
            gt = row["m2_target"]
            pred_obj = res["parsed_output"]
            pred_state = pred_obj.steering_state if pred_obj is not None else None
            eval_records.append(
                {
                    "gt_state": gt["steering_state"],
                    "pred_state": pred_state,
                    "json_valid": res["json_valid"],
                    "gt_escalated": bool(gt["escalated_by_context"]),
                    "is_flicker": bool(m2_in.m1_output.flicker_flag),
                }
            )
            detailed_preds.append(
                {
                    "id": row["id"],
                    "gt_state": gt["steering_state"],
                    "pred_state": pred_state,
                    "json_valid": res["json_valid"],
                    "parse_error": res["parse_error"],
                    "raw_text": res["raw_text"],
                    "latency_sec": res["latency_sec"],
                    "tokens_per_sec": res["tokens_per_sec"],
                }
            )

    safety_metrics = compute_m2_safety_metrics(eval_records)
    state_to_idx = {s: i for i, s in enumerate(STEERING_STATES)}
    y_true = [state_to_idx[r["gt_state"]] for r in eval_records]
    y_pred = [state_to_idx.get(r["pred_state"], -1) for r in eval_records]
    macro_f1 = float(
        f1_score(y_true, y_pred, labels=[0, 1, 2], average="macro", zero_division=0)
    )

    summary = {
        "num_samples": len(rows),
        "macro_f1": round(macro_f1, 4),
        **safety_metrics,
        "mean_latency_sec": round(sum(single_latencies) / max(len(single_latencies), 1), 4),
        "mean_tokens_per_sec": round(sum(single_tps) / max(len(single_tps), 1), 2),
        "peak_vram_mb": get_peak_vram_mb(),
    }
    return summary, detailed_preds


def main() -> None:
    """Seçilen M2 deneyini (E1-E5) test ve adverse_test üzerinde değerlendirip JSON'a yazar."""
    parser = argparse.ArgumentParser(description="YZM5109 / YZM5110 M2 LLM değerlendirme.")
    parser.add_argument("--config", type=Path, default=Path("configs/m2_llm.yaml"))
    parser.add_argument("--exp-name", required=True, help="Örn: E1_zero_shot_fp16, E3_lora_fp16, E5_lora_nf4")
    parser.add_argument("--prompt-mode", choices=["simple", "rubric"], default="rubric")
    parser.add_argument("--quantization", choices=["fp16", "int8", "nf4"], default="fp16")
    parser.add_argument("--lora-adapter", type=Path, default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_dir = args.output_dir or Path(cfg["experiment"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    # Ham LLM güvenliğini (False Green) ölçmek için değerlendirmede clamp kapalıdır.
    advisor = M2LLMAdvisor(
        model_id=str(cfg["model"]["base_model_id"]),
        quantization=args.quantization,
        prompt_mode=args.prompt_mode,
        lora_adapter_path=str(args.lora_adapter) if args.lora_adapter else None,
        enforce_post_llm_clamp=False,
        max_new_tokens=int(cfg["decoding"]["max_new_tokens"]),
    )
    advisor.load()

    results: dict[str, Any] = {
        "exp_name": args.exp_name,
        "prompt_mode": args.prompt_mode,
        "quantization": args.quantization,
        "lora_adapter": str(args.lora_adapter) if args.lora_adapter else None,
        "splits": {},
    }
    for split_key, cfg_key in (("bdd100k_test", "m2_test_path"), ("adverse_test", "m2_adverse_test_path")):
        split_path = Path(cfg["data"][cfg_key])
        if not split_path.exists():
            continue
        summary, preds = evaluate_m2_split(
            advisor,
            split_path,
            max_samples=args.max_samples,
            batch_size=args.batch_size,
            desc=f"{args.exp_name}:{split_key}",
        )
        results["splits"][split_key] = summary
        save_jsonl(preds, out_dir / f"{args.exp_name}_{split_key}_preds.jsonl")

    (out_dir / f"{args.exp_name}_summary.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
