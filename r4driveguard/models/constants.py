"""Model-specific constants for M1 visual/multimodal backbones and M2 structured-output LLM."""

from __future__ import annotations

# Visual backbone identifiers (YZM5110 & YZM5120).
SUPPORTED_VISUAL_BACKBONES: tuple[str, ...] = (
    "mambavision_t",
    "resnet50",
    "vit_small",
)

MAMBAVISION_HF_ID: str = "nvidia/MambaVision-T-1K"
RESNET50_TIMM_NAME: str = "resnet50"
VIT_SMALL_TIMM_NAME: str = "vit_small_patch16_224"

# Default M2 Turkish Structured-Output LLM constants (YZM5110 & YZM5109).
DEFAULT_LLM_MODEL_ID: str = "Qwen/Qwen2.5-1.5B-Instruct"
SUPPORTED_QUANTIZATION_MODES: tuple[str, ...] = ("fp16", "int8", "nf4")
DEFAULT_LORA_TARGET_MODULES: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")

# Turkish system prompts for M2 (simple zero-shot vs. rubric-guided).
M2_SIMPLE_SYSTEM_PROMPT_TR: str = (
    "Sen Seviye-2 otonom direksiyon (Steering Assist) sisteminin karar ve sürücü uyarı "
    "modülüsün. Verilen sinyalleri değerlendir ve YALNIZCA geçerli JSON üret. "
    "JSON anahtarları: steering_state (KEEP_ACTIVE, CAUTION_HANDS_ON veya DISENGAGE_TAKEOVER), "
    "escalated_by_context (bool), primary_factors (liste), driver_alert (en fazla 120 karakter Türkçe), "
    "reason (Türkçe açıklama)."
)

M2_RUBRIC_SYSTEM_PROMPT_TR: str = (
    "Sen Seviye-2 otonom direksiyon (Steering Assist) sisteminin bağlamsal karar ve sürücü uyarı "
    "modülüsün.\n"
    "Verilen M1 algı sinyallerini, sensör bağlamını, araç/sürücü profilini ve V2X uyarısını "
    "değerlendirip YALNIZCA geçerli JSON üret (ekstra metin veya markdown yazma).\n"
    "Kurallar:\n"
    "- m1_gate_status == \"HARD_DISENGAGE\" ise steering_state KESİNLİKLE \"DISENGAGE_TAKEOVER\" olmalıdır.\n"
    "- M1 MEDIUM risk + kritik V2X/profil tehlikesi (gizli buzlanma, kaza, aşınmış yaz lastiği + kar/yağmur) varsa \"DISENGAGE_TAKEOVER\"a yükselt.\n"
    "- M1 MEDIUM risk, eksik/çelişkili sensör, tek-kare flicker veya orta düzey V2X/profil uyarısı varsa \"CAUTION_HANDS_ON\" üret.\n"
    "- Tüm sinyaller düşük riskli, stabil ve temizse \"KEEP_ACTIVE\" üret.\n"
    "- Yalnızca girdide bulunan gerçek faktörlere dayan; olmayan bir tehlike uydurma.\n"
    "Zorunlu JSON şeması: "
    "{\"steering_state\": \"KEEP_ACTIVE\"|\"CAUTION_HANDS_ON\"|\"DISENGAGE_TAKEOVER\", "
    "\"escalated_by_context\": true|false, \"primary_factors\": [\"...\"], "
    "\"driver_alert\": \"<=120 karakter kısa Türkçe uyarı\", \"reason\": \"kısa Türkçe gerekçe\"}."
)
