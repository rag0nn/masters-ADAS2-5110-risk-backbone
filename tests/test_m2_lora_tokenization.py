"""M2 LoRA sohbet tokenlaştırma ve asistan-maskeli collate birim testleri."""

from __future__ import annotations

from r4driveguard.training.train_m2_lora import collate_m2_batch, tokenize_m2_chat_example


class _DummyTokenizer:
    """Birim testi için deterministik hafif tokenizer taklidi."""

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = False,
    ) -> str:
        text = " | ".join(f"{m['role']}:{m['content']}" for m in messages)
        return f"{text} | assistant:" if add_generation_prompt else text

    def __call__(self, text: str, add_special_tokens: bool = False, truncation: bool = False, max_length: int = 512):
        ids = [i + 1 for i, _ in enumerate(text.split())]
        if truncation:
            ids = ids[:max_length]
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}


def test_tokenize_m2_masks_prompt_tokens_only() -> None:
    """Prompt kısmının -100 ile maskelendiğini ve asistan JSON cevabının korunduğunu doğrular."""
    tok = _DummyTokenizer()
    msgs = [
        {"role": "system", "content": "Sistem kuralları"},
        {"role": "user", "content": "M1 algı çıktısı"},
        {"role": "assistant", "content": '{"steering_state": "KEEP_ACTIVE"}'},
    ]
    enc = tokenize_m2_chat_example(tok, msgs, max_seq_len=64)
    assert enc["labels"][0] == -100
    assert any(lbl != -100 for lbl in enc["labels"])

    batch = collate_m2_batch([enc, {"input_ids": [1, 2], "attention_mask": [1, 1], "labels": [-100, 2]}], pad_token_id=0)
    assert batch["input_ids"].shape[0] == 2
    assert batch["labels"].shape == batch["input_ids"].shape
    assert int(batch["labels"][1, -1]) == -100
