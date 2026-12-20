"""M2 Türkçe Yapılandırılmış Çıktı LLM (Qwen2.5-1.5B-Instruct) LoRA eğitim motoru.

Sadece Google Colab Pro (L4/A100) üzerinde çalıştırılmak üzere tasarlanmıştır.
Yalnızca asistan (JSON çıktı) token'ları üzerinde çapraz entropi kaybı hesaplar
(prompt token'ları `-100` ile maskelenir) ve `tqdm` ile canlı eğitim ilerlemesi basar.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from r4driveguard.data.prepare_bdd100k import load_jsonl
from r4driveguard.training.train_m1 import seed_everything


def tokenize_m2_chat_example(
    tokenizer: Any,
    messages: list[dict[str, str]],
    max_seq_len: int = 512,
) -> dict[str, list[int]]:
    """Sohbet mesajlarını (system, user, assistant) asistan-maskeli token dizisine çevirir.

    Parametreler:
        tokenizer: HuggingFace chat şablonunu destekleyen tokenizer.
        messages: `[system, user, assistant]` sözlük listesi.
        max_seq_len: Maksimum dizi uzunluğu.

    Döndürür:
        `input_ids`, `attention_mask` ve prompt kısmı `-100` maskelenmiş `labels` sözlüğü.
    """
    prompt_msgs = messages[:-1]
    prompt_text = tokenizer.apply_chat_template(
        prompt_msgs, tokenize=False, add_generation_prompt=True
    )
    full_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )

    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    full_enc = tokenizer(
        full_text,
        add_special_tokens=False,
        truncation=True,
        max_length=max_seq_len,
    )
    input_ids = list(full_enc["input_ids"])
    attention_mask = list(full_enc["attention_mask"])

    prompt_len = min(len(prompt_ids), len(input_ids))
    labels = [-100] * prompt_len + input_ids[prompt_len:]
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


class M2ChatDataset(Dataset):
    """M2 JSONL kayıtlarını LoRA denetimli ince ayarı için tokenlaştıran veri kümesi."""

    def __init__(self, jsonl_path: Path, tokenizer: Any, max_seq_len: int = 768) -> None:
        self.raw_records = load_jsonl(jsonl_path)
        all_items = [
            tokenize_m2_chat_example(tokenizer, rec["messages"], max_seq_len=max_seq_len)
            for rec in self.raw_records
        ]
        # Tamamı -100 olan (kesilmiş) örnekler cross_entropy'de NaN ürettiği için elenir.
        self.items = [it for it in all_items if any(lbl != -100 for lbl in it["labels"])]
        if not self.items:
            raise RuntimeError(
                f"Hiç geçerli asistan token'ı kalmadı ({jsonl_path}); max_seq_len={max_seq_len} değerini artırın."
            )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        return self.items[idx]


def collate_m2_batch(batch: list[dict[str, list[int]]], pad_token_id: int) -> dict[str, torch.Tensor]:
    """Değişken uzunluktaki M2 örneklerini dinamik olarak sağdan doldurur (pad).

    Parametreler:
        batch: `M2ChatDataset` örnek listesi.
        pad_token_id: Tokenizer dolgu token kimliği.

    Döndürür:
        `input_ids`, `attention_mask` ve `labels` tensör sözlüğü.
    """
    max_len = max(len(x["input_ids"]) for x in batch)
    input_ids, attn_masks, labels = [], [], []
    for x in batch:
        pad_n = max_len - len(x["input_ids"])
        input_ids.append(x["input_ids"] + [pad_token_id] * pad_n)
        attn_masks.append(x["attention_mask"] + [0] * pad_n)
        labels.append(x["labels"] + [-100] * pad_n)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attn_masks, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


@torch.no_grad()
def evaluate_m2_loss(
    model: Any,
    val_loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype | None = None,
) -> float:
    """Doğrulama kümesi üzerinde ortalama asistan-JSON kaybını hesaplar."""
    model.eval()
    total_loss = 0.0
    steps = 0
    use_amp = amp_dtype is not None and device.type == "cuda"
    for batch in val_loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.amp.autocast("cuda", dtype=amp_dtype or torch.float16, enabled=use_amp):
            outputs = model(**batch)
        total_loss += float(outputs.loss.item())
        steps += 1
    return round(total_loss / max(steps, 1), 5)


def train_m2_lora(
    cfg: dict[str, Any],
    seed: int = 42,
    output_dir: Path | None = None,
    allow_local_debug: bool = False,
) -> dict[str, Any]:
    """`configs/m2_llm.yaml` ayarlarıyla Qwen2.5-1.5B-Instruct LoRA eğitimini çalıştırır.

    Parametreler:
        cfg: `configs/m2_llm.yaml` yapılandırma sözlüğü.
        seed: Tekrarlanabilirlik tohumu (`42`, `123` veya `2026`).
        output_dir: LoRA adaptörü ve eğitim geçmişi çıktı klasörü.
        allow_local_debug: `< 8 GB` GPU korumasını sadece küçük hata ayıklama için aşar.

    Döndürür:
        En iyi doğrulama kaybı ve epoch geçmişini içeren özet sözlük.
    """
    if torch.cuda.is_available() and not allow_local_debug:
        total_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if total_gb < 8.0:
            raise RuntimeError(
                f"{total_gb:.1f} GB GPU algılandı. M2 LoRA eğitimi yalnızca Google Colab Pro "
                "(L4/A100) üzerinde çalıştırılmalıdır."
            )

    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model_id = str(cfg["model"]["base_model_id"])
    lora_cfg = cfg["lora"]
    data_cfg = cfg["data"]

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    base_model = AutoModelForCausalLM.from_pretrained(model_id, dtype=amp_dtype).to(device)
    base_model.config.use_cache = False
    # T4 (15 GB) üzerinde OOM önlemek için gradient checkpointing etkinleştirilir.
    base_model.gradient_checkpointing_enable()
    base_model.enable_input_require_grads()

    peft_config = LoraConfig(
        r=int(lora_cfg["r"]),
        lora_alpha=int(lora_cfg["lora_alpha"]),
        lora_dropout=float(lora_cfg["lora_dropout"]),
        target_modules=list(lora_cfg["target_modules"]),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, peft_config)
    # FP16 üzerinde NaN taşmasını önlemek için eğitilebilir LoRA ağırlıkları FP32 tutulur.
    for param in model.parameters():
        if param.requires_grad:
            param.data = param.data.float()
    model.print_trainable_parameters()

    max_seq_len = int(lora_cfg["max_seq_len"])
    train_ds = M2ChatDataset(Path(data_cfg["m2_train_path"]), tokenizer, max_seq_len=max_seq_len)
    val_ds = M2ChatDataset(Path(data_cfg["m2_val_path"]), tokenizer, max_seq_len=max_seq_len)

    pad_id = int(tokenizer.pad_token_id)
    collate_fn = lambda b: collate_m2_batch(b, pad_token_id=pad_id)  # noqa: E731
    train_loader = DataLoader(
        train_ds, batch_size=int(lora_cfg["batch_size"]), shuffle=True, collate_fn=collate_fn
    )
    val_loader = DataLoader(
        val_ds, batch_size=int(lora_cfg["batch_size"]), shuffle=False, collate_fn=collate_fn
    )

    epochs = int(lora_cfg["epochs"])
    grad_accum = int(lora_cfg["grad_accum_steps"])
    total_opt_steps = max(1, math.ceil(len(train_loader) / grad_accum) * epochs)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(lora_cfg["lr"]),
        weight_decay=0.01,
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=max(1, total_opt_steps // 10), num_training_steps=total_opt_steps
    )
    use_grad_scaler = torch.cuda.is_available() and (not use_bf16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_grad_scaler)

    run_dir = (output_dir or Path(cfg["experiment"]["output_dir"])) / f"m2_lora_qwen15b_seed{seed}"
    adapter_dir = run_dir / "best_adapter"
    run_dir.mkdir(parents=True, exist_ok=True)

    best_val_loss = float("inf")
    history: list[dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        steps = 0

        pbar = tqdm(train_loader, desc=f"[M2-LoRA/s{seed}] Ep {epoch:02d}/{epochs:02d}", leave=False)
        for step_idx, batch in enumerate(pbar, start=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=torch.cuda.is_available()):
                outputs = model(**batch)
                loss = outputs.loss / grad_accum

            loss_val = float(outputs.loss.item())
            if not math.isfinite(loss_val):
                raise RuntimeError(f"Non-finite loss ({loss_val}) detected at epoch {epoch}, step {step_idx}.")

            scaler.scale(loss).backward()
            running_loss += loss_val
            steps += 1
            if step_idx % grad_accum == 0 or step_idx == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            pbar.set_postfix(loss=f"{running_loss / steps:.4f}")

        val_loss = evaluate_m2_loss(model, val_loader, device, amp_dtype=amp_dtype)
        train_loss = round(running_loss / max(steps, 1), 5)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})

        marker = ""
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            model.save_pretrained(adapter_dir)
            tokenizer.save_pretrained(adapter_dir)
            marker = " *best*"

        print(
            f"[M2-LoRA/seed={seed}] Epoch {epoch:02d}/{epochs:02d} | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f}{marker}",
            flush=True,
        )

    summary = {
        "model_id": model_id,
        "seed": seed,
        "best_val_loss": best_val_loss,
        "adapter_dir": str(adapter_dir),
        "history": history,
    }
    (run_dir / "train_m2_history.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary
