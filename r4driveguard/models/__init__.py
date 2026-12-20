"""Model architectures, M1 multimodal fusion, M1 safety lock, and M2 Turkish LLM advisor."""

from r4driveguard.models.constants import (
    DEFAULT_LLM_MODEL_ID,
    SUPPORTED_QUANTIZATION_MODES,
    SUPPORTED_VISUAL_BACKBONES,
)
from r4driveguard.models.safety_lock import M1SafetyLock, SafetyLockConfig

__all__ = [
    "DEFAULT_LLM_MODEL_ID",
    "SUPPORTED_QUANTIZATION_MODES",
    "SUPPORTED_VISUAL_BACKBONES",
    "M1SafetyLock",
    "SafetyLockConfig",
]
