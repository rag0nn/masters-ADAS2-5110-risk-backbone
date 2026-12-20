"""Build M2 Turkish structured-output datasets (train/val/test/adverse_test) from M1Output logs.

Enforces YZM5109 & YZM5110 rules:
- Disjoint train vs. test Turkish V2X paraphrase pools (no template leakage).
- Deterministic safety-policy ground-truth labels (no LLM-as-a-judge label hallucination).
- Controlled scenarios: clean KEEP_ACTIVE, contextual CAUTION_HANDS_ON, contextual
  DISENGAGE_TAKEOVER, M1 HARD_DISENGAGE, missing/conflicting aux, and 3-frame flicker.
- Exports a 50-sample Human Audit template from the test split.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from r4driveguard.data.corruptions import simulate_temporal_window
from r4driveguard.data.m2_dataset import derive_deterministic_m2_target, get_v2x_pool
from r4driveguard.data.prepare_bdd100k import load_jsonl, save_jsonl
from r4driveguard.models.llm_advisor import build_m2_messages
from r4driveguard.schemas import M1Output, M2Input, SensorContext, VehicleDriverProfile

_VEHICLE_TYPES = ("sedan", "suv", "heavy_truck")
_TIRE_CONDITIONS = ("standard", "winter", "worn_summer")
_DRIVER_MODES = ("normal", "novice", "fatigued")


def build_m2_examples_from_m1_logs(
    m1_log_path: Path,
    split: str,
    target_count: int = 1000,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Pair real M1Output logs with controlled profiles, V2X paraphrases, and flicker."""
    raw_logs = load_jsonl(m1_log_path)
    if not raw_logs:
        raise RuntimeError(f"No M1Output records found in {m1_log_path}")

    rng = np.random.default_rng(seed)
    indices = rng.choice(len(raw_logs), size=min(target_count, len(raw_logs)), replace=False)

    examples: list[dict[str, Any]] = []
    for pos, idx in enumerate(indices):
        row = raw_logs[int(idx)]
        m1 = M1Output.model_validate(row["m1_output"])
        ctx = SensorContext.model_validate(row["sensor_context"])

        # Controlled scenario assignment for rich coverage across all 3 steering states.
        scenario_roll = pos % 10
        v2x_severity = "none"
        profile = VehicleDriverProfile()

        if scenario_roll in {0, 1, 2}:
            # Clean / baseline scenario
            v2x_severity = "none"
        elif scenario_roll in {3, 4}:
            # Moderate V2X escalation
            v2x_severity = "moderate"
            profile = VehicleDriverProfile(
                vehicle_type=str(rng.choice(_VEHICLE_TYPES)),  # type: ignore[arg-type]
                tire_condition="standard",
                driver_mode="normal",
            )
        elif scenario_roll in {5, 6}:
            # Critical V2X or risky profile escalation
            v2x_severity = "critical"
            profile = VehicleDriverProfile(
                vehicle_type=str(rng.choice(_VEHICLE_TYPES)),  # type: ignore[arg-type]
                tire_condition=str(rng.choice(_TIRE_CONDITIONS)),  # type: ignore[arg-type]
                driver_mode=str(rng.choice(_DRIVER_MODES)),  # type: ignore[arg-type]
            )
        elif scenario_roll == 7 and m1.m1_gate_status == "PASS":
            # Controlled single-frame flicker simulation
            frames, delta, flicker = simulate_temporal_window(
                max(m1.risk_score, 0.58), mode="single_frame_flicker"
            )
            m1 = m1.model_copy(
                update={
                    "temporal_window": frames,
                    "risk_delta": delta,
                    "flicker_flag": flicker,
                }
            )
        elif scenario_roll == 8:
            # Heavy truck / fatigued driver profile without V2X
            profile = VehicleDriverProfile(
                vehicle_type="heavy_truck",
                tire_condition="worn_summer",
                driver_mode="fatigued",
            )
        else:
            # Gradual rise temporal sequence
            frames, delta, flicker = simulate_temporal_window(m1.risk_score, mode="gradual_rise")
            m1 = m1.model_copy(
                update={
                    "temporal_window": frames,
                    "risk_delta": delta,
                    "flicker_flag": flicker,
                }
            )

        v2x_pool = get_v2x_pool(v2x_severity, split=split)
        v2x_text = str(v2x_pool[int(rng.integers(0, len(v2x_pool)))])

        m2_input = M2Input(
            m1_output=m1,
            sensor_context=ctx,
            vehicle_profile=profile,
            v2x_alert_text=v2x_text,
        )
        m2_target = derive_deterministic_m2_target(m2_input)
        messages = build_m2_messages(m2_input, prompt_mode="rubric")

        examples.append(
            {
                "id": f"m2_{split}_{pos:04d}",
                "split": split,
                "v2x_severity": v2x_severity,
                "m2_input": m2_input.model_dump(),
                "m2_target": m2_target.model_dump(),
                "messages": [
                    *messages,
                    {"role": "assistant", "content": m2_target.model_dump_json()},
                ],
            }
        )
    return examples


def main() -> None:
    parser = argparse.ArgumentParser(description="Build M2 Turkish JSON datasets from M1Output logs.")
    parser.add_argument("--m1-outputs-dir", type=Path, default=Path("data/m1_outputs"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/manifests"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    split_specs = [
        ("train", "m1_outputs_train.jsonl", "m2_bdd100k_train.jsonl", 1100),
        ("val", "m1_outputs_val.jsonl", "m2_bdd100k_val.jsonl", 250),
        ("test", "m1_outputs_test.jsonl", "m2_bdd100k_test.jsonl", 400),
        ("adverse_test", "m1_outputs_adverse_test.jsonl", "m2_adverse_test.jsonl", 300),
    ]
    summary: dict[str, Any] = {}
    for split, src_name, dst_name, count in split_specs:
        src = args.m1_outputs_dir / src_name
        if not src.exists():
            continue
        examples = build_m2_examples_from_m1_logs(src, split=split, target_count=count, seed=args.seed)
        save_jsonl(examples, args.output_dir / dst_name)
        summary[split] = {
            "count": len(examples),
            "steering_states": dict(Counter(e["m2_target"]["steering_state"] for e in examples)),
        }
        if split == "test":
            audit_rows = [
                {
                    "id": e["id"],
                    "user_prompt": e["messages"][1]["content"],
                    "gt_target": e["m2_target"],
                    "human_verdict": "",
                    "human_notes": "",
                }
                for e in examples[:50]
            ]
            save_jsonl(audit_rows, args.output_dir / "m2_human_audit_50.jsonl")

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
