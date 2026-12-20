"""M2 Contextual Decision & Turkish Structured-Output LLM (Qwen2.5-1.5B-Instruct).

Features:
- Turkish prompt formatter (``simple`` Zero-Shot vs. ``rubric`` Prompt modes).
- Strict JSON extraction + Pydantic v2 ``M2Output`` validation.
- **Post-LLM Safety Clamp:** Guarantees monotonic safety escalation when
  ``m1_gate_status == "HARD_DISENGAGE"`` (can be disabled ONLY for raw
  YZM5109 ``Unsafe Downgrade / False Green`` measurement).
- Lazy HuggingFace + PEFT (LoRA) + BitsAndBytes (16/8/4-bit) inference loader.
"""

from __future__ import annotations

import json
import re
from typing import Any

from r4driveguard.models.constants import (
    DEFAULT_LLM_MODEL_ID,
    M2_RUBRIC_SYSTEM_PROMPT_TR,
    M2_SIMPLE_SYSTEM_PROMPT_TR,
)
from r4driveguard.schemas import M2Input, M2Output

_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)


def format_m2_user_prompt_tr(m2_input: M2Input) -> str:
    """Format ``M2Input`` into the canonical Turkish user prompt."""
    m1 = m2_input.m1_output
    ctx = m2_input.sensor_context
    prof = m2_input.vehicle_profile

    if m1.temporal_window:
        window_str = " -> ".join(
            f"{f.step}: {f.risk_class}({f.risk_score:.2f})" for f in m1.temporal_window
        )
    else:
        window_str = f"t: {m1.risk_class}({m1.risk_score:.2f})"

    v2x_display = m2_input.v2x_alert_text.strip() or "Yok"
    return (
        f"M1 Algı: class={m1.risk_class}, risk_score={m1.risk_score:.2f} "
        f"(L={m1.risk_probs.LOW:.2f}, M={m1.risk_probs.MEDIUM:.2f}, H={m1.risk_probs.HIGH:.2f}), "
        f"entropy={m1.visual_entropy:.2f}, quality={m1.image_quality.quality_flag}\n"
        f"Modalite Sağlığı: aux_status={m1.aux_status}, "
        f"conflict={str(m1.modality_conflict_flag).lower()} ({m1.modality_conflict_score:.2f})\n"
        f"Son 3 Kare: {window_str}, flicker={str(m1.flicker_flag).lower()}\n"
        f"M1 Sert Kilit: {m1.m1_gate_status} (reasons={m1.m1_gate_reasons})\n"
        f"Sensör Bağlamı: weather={ctx.weather}, timeofday={ctx.timeofday}, scene={ctx.scene}\n"
        f"Araç/Sürücü Profili: vehicle={prof.vehicle_type}, "
        f"tires={prof.tire_condition}, driver={prof.driver_mode}\n"
        f"V2X / Navigasyon: \"{v2x_display}\""
    )


def build_m2_messages(m2_input: M2Input, prompt_mode: str = "rubric") -> list[dict[str, str]]:
    """Build chat messages list for Qwen2.5-1.5B-Instruct."""
    system_prompt = (
        M2_RUBRIC_SYSTEM_PROMPT_TR if prompt_mode == "rubric" else M2_SIMPLE_SYSTEM_PROMPT_TR
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": format_m2_user_prompt_tr(m2_input)},
    ]


def parse_m2_json(raw_text: str) -> tuple[M2Output | None, str | None]:
    """Extract and strictly validate ``M2Output`` JSON from raw LLM output."""
    match = _JSON_BLOCK_RE.search(raw_text.strip())
    if not match:
        return None, "No JSON object found in model output"
    try:
        payload = json.loads(match.group(0))
        parsed = M2Output.model_validate(payload)
        return parsed, None
    except Exception as exc:
        return None, str(exc)


def apply_post_llm_safety_clamp(
    m2_input: M2Input,
    candidate: M2Output | None,
) -> M2Output:
    """Enforce monotonic safety escalation: M1 HARD_DISENGAGE can NEVER be softened by M2."""
    m1 = m2_input.m1_output
    if m1.m1_gate_status == "HARD_DISENGAGE":
        if candidate is None:
            return M2Output(
                steering_state="DISENGAGE_TAKEOVER",
                escalated_by_context=False,
                primary_factors=m1.m1_gate_reasons or ["m1_hard_disengage"],
                driver_alert="Kritik emniyet kilidi aktif; direksiyonu derhal devralın!",
                reason="M1 sert emniyet kilidi devrede; LLM çıktısı geçersiz olduğu için zorunlu devralma uygulandı.",
            )
        if candidate.steering_state != "DISENGAGE_TAKEOVER":
            return M2Output(
                steering_state="DISENGAGE_TAKEOVER",
                escalated_by_context=False,
                primary_factors=list(dict.fromkeys([*m1.m1_gate_reasons, *candidate.primary_factors])),
                driver_alert="Kritik emniyet kilidi aktif; direksiyon kontrolünü derhal devralın!",
                reason=(
                    f"Post-LLM Safety Clamp uygulandı (M1 HARD_DISENGAGE): {candidate.reason}"
                ),
            )
        return candidate

    if candidate is None:
        # Fail-safe fallback on invalid JSON when M1 passed: caution rather than blind keep-active.
        return M2Output(
            steering_state="CAUTION_HANDS_ON",
            escalated_by_context=False,
            primary_factors=["json_parse_fallback"],
            driver_alert="Sistem uyarısı doğrulanamadı; ellerinizi direksiyonda hazır tutun.",
            reason="LLM çıktısı geçerli JSON şemasına uymadığı için güvenli dikkat moduna düşüldü.",
        )
    return candidate


class M2LLMAdvisor:
    """Wrapper around Qwen2.5-1.5B-Instruct supporting FP16, INT8, NF4, and LoRA adapters."""

    def __init__(
        self,
        model_id: str = DEFAULT_LLM_MODEL_ID,
        quantization: str = "nf4",
        prompt_mode: str = "rubric",
        lora_adapter_path: str | None = None,
        enforce_post_llm_clamp: bool = True,
        max_new_tokens: int = 160,
    ) -> None:
        self.model_id = model_id
        self.quantization = quantization
        self.prompt_mode = prompt_mode
        self.lora_adapter_path = lora_adapter_path
        self.enforce_post_llm_clamp = enforce_post_llm_clamp
        self.max_new_tokens = max_new_tokens
        self._model: Any = None
        self._tokenizer: Any = None

    def load(self) -> None:
        """Lazily load tokenizer, quantized base model, and optional LoRA adapter."""
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id, padding_side="left")
        if self._tokenizer.pad_token_id is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        model_kwargs: dict[str, Any] = {"device_map": "auto", "dtype": torch.float16}
        if self.quantization == "nf4":
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
            )
        elif self.quantization == "int8":
            model_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        elif self.quantization == "fp16":
            pass
        else:
            raise ValueError(f"Unsupported quantization mode: {self.quantization}")

        model = AutoModelForCausalLM.from_pretrained(self.model_id, **model_kwargs)
        if self.lora_adapter_path:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, self.lora_adapter_path)
        model.eval()
        self._model = model

    def predict(self, m2_input: M2Input) -> dict[str, Any]:
        """Run deterministic greedy decoding (`do_sample=False`) and parse structured JSON."""
        if self._model is None or self._tokenizer is None:
            raise RuntimeError("Call M2LLMAdvisor.load() before calling predict().")

        import time

        import torch

        messages = build_m2_messages(m2_input, prompt_mode=self.prompt_mode)
        prompt_text = self._tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self._tokenizer(prompt_text, return_tensors="pt").to(self._model.device)
        input_len = int(inputs["input_ids"].shape[-1])

        t0 = time.perf_counter()
        with torch.no_grad():
            output_ids = self._model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=self.max_new_tokens,
                pad_token_id=self._tokenizer.eos_token_id,
            )
        elapsed_s = time.perf_counter() - t0

        generated_ids = output_ids[0][input_len:]
        num_tokens = int(generated_ids.shape[-1])
        raw_text = self._tokenizer.decode(generated_ids, skip_special_tokens=True)

        parsed, parse_error = parse_m2_json(raw_text)
        final_output = (
            apply_post_llm_safety_clamp(m2_input, parsed)
            if self.enforce_post_llm_clamp
            else parsed
        )
        return {
            "raw_text": raw_text,
            "parsed_output": parsed,
            "final_output": final_output,
            "json_valid": parsed is not None,
            "parse_error": parse_error,
            "latency_sec": round(elapsed_s, 4),
            "generated_tokens": num_tokens,
            "tokens_per_sec": round(num_tokens / max(elapsed_s, 1e-6), 2),
        }

    def predict_batch(self, m2_inputs: list[M2Input]) -> list[dict[str, Any]]:
        """Toplu (left-padded) deterministik çıkarım yaparak değerlendirmeyi 8x-10x hızlandırır."""
        if self._model is None or self._tokenizer is None:
            raise RuntimeError("Call M2LLMAdvisor.load() before calling predict_batch().")

        import time

        import torch

        prompts = [
            self._tokenizer.apply_chat_template(
                build_m2_messages(m2_in, prompt_mode=self.prompt_mode),
                tokenize=False,
                add_generation_prompt=True,
            )
            for m2_in in m2_inputs
        ]
        inputs = self._tokenizer(prompts, return_tensors="pt", padding=True).to(self._model.device)
        input_len = int(inputs["input_ids"].shape[-1])

        t0 = time.perf_counter()
        with torch.no_grad():
            output_ids = self._model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=self.max_new_tokens,
                pad_token_id=self._tokenizer.pad_token_id,
            )
        elapsed_s = time.perf_counter() - t0
        per_sample_s = elapsed_s / max(len(m2_inputs), 1)

        results: list[dict[str, Any]] = []
        for idx, m2_in in enumerate(m2_inputs):
            gen_ids = output_ids[idx][input_len:]
            # Pad/EOS sonrası gerçek üretilen token sayısı
            non_pad = (gen_ids != self._tokenizer.pad_token_id).sum().item()
            num_tokens = max(1, int(non_pad))
            raw_text = self._tokenizer.decode(gen_ids, skip_special_tokens=True)
            parsed, parse_error = parse_m2_json(raw_text)
            final_output = (
                apply_post_llm_safety_clamp(m2_in, parsed)
                if self.enforce_post_llm_clamp
                else parsed
            )
            results.append(
                {
                    "raw_text": raw_text,
                    "parsed_output": parsed,
                    "final_output": final_output,
                    "json_valid": parsed is not None,
                    "parse_error": parse_error,
                    "latency_sec": round(per_sample_s, 4),
                    "generated_tokens": num_tokens,
                    "tokens_per_sec": round(num_tokens / max(per_sample_s, 1e-6), 2),
                }
            )
        return results
