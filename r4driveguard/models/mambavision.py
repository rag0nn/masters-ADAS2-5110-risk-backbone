"""MambaVision-T visual backbone wrapper (~31M params).

Loads ``nvidia/MambaVision-T-1K`` via HuggingFace ``AutoModel`` (with ``trust_remote_code=True``).
If the fused CUDA ``mamba_ssm`` extension is unavailable (e.g., local RTX 3050 inference on
Python 3.13), automatically provides an exact pure-PyTorch ``selective_scan_ref`` fallback so
the real pretrained ``MambaVision-T-1K`` weights run seamlessly without CUDA compilation.
"""

from __future__ import annotations

import importlib.util
import sys
import types
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F

from r4driveguard.models.base import VisualBackbone
from r4driveguard.models.constants import MAMBAVISION_HF_ID


def _selective_scan_ref(
    u: torch.Tensor,
    delta: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor | None = None,
    z: torch.Tensor | None = None,
    delta_bias: torch.Tensor | None = None,
    delta_softplus: bool = False,
    return_last_state: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Exact pure-PyTorch reference implementation of Mamba's selective_scan_fn."""
    dtype_in = u.dtype
    u = u.float()
    delta = delta.float()
    if delta_bias is not None:
        delta = delta + delta_bias[..., None].float()
    if delta_softplus:
        delta = F.softplus(delta)

    batch, dim, seqlen = u.shape
    dstate = A.shape[1]
    is_variable_b = B.dim() >= 3
    is_variable_c = C.dim() >= 3

    delta_a = torch.exp(torch.einsum("bdl,dn->bdln", delta, A.float()))
    if not is_variable_b:
        delta_b_u = torch.einsum("bdl,dn,bdl->bdln", delta, B.float(), u)
    else:
        if B.dim() == 3:
            delta_b_u = torch.einsum("bdl,bnl,bdl->bdln", delta, B.float(), u)
        else:
            b_exp = B.float().repeat_interleave(dim // B.shape[1], dim=1)
            delta_b_u = torch.einsum("bdl,bdnl,bdl->bdln", delta, b_exp, u)

    if is_variable_c and C.dim() == 4:
        C_f = C.float().repeat_interleave(dim // C.shape[1], dim=1)
    else:
        C_f = C.float()

    # Hillis-Steele paralel önek taraması (O(log2 L) adım — L=196 için 196 yerine sadece 8 GPU adımı)
    # NOT: Tek blok yapısı sayısal kararlılık ve otomatik türev grafı bütünlüğü için zorunludur.
    a = delta_a
    h = delta_b_u
    offset = 1
    while offset < seqlen:
        a_cur = a[:, :, offset:]
        h_next = a_cur * h[:, :, :-offset] + h[:, :, offset:]
        a_next = a_cur * a[:, :, :-offset]
        h = torch.cat([h[:, :, :offset], h_next], dim=2)
        a = torch.cat([a[:, :, :offset], a_next], dim=2)
        offset <<= 1

    if not is_variable_c:
        out = torch.einsum("bdln,dn->bdl", h, C_f)
    elif C_f.dim() == 3:
        out = torch.einsum("bdln,bnl->bdl", h, C_f)
    else:
        out = torch.einsum("bdln,bdnl->bdl", h, C_f)

    if D is not None:
        out = out + u * D.float()[..., None]
    if z is not None:
        out = out * F.silu(z.float())
    out = out.to(dtype=dtype_in)
    return (out, h[:, :, -1].to(dtype=dtype_in)) if return_last_state else out


def _ensure_mamba_ssm_available() -> bool:
    """Register pure-PyTorch selective_scan_fn fallback ONLY if mamba_ssm is not installed.

    Returns ``True`` if native ``mamba_ssm`` is installed, ``False`` if fallback was registered.
    """
    if "mamba_ssm.ops.selective_scan_interface" in sys.modules:
        return getattr(sys.modules["mamba_ssm"], "__spec__", None) is not None
    if importlib.util.find_spec("mamba_ssm") is not None:
        return True

    warnings.warn(
        "mamba_ssm CUDA extension not found; registering pure-PyTorch selective_scan_ref fallback "
        "for MambaVision-T (suitable for local inference/smoke tests; use mamba_ssm on Colab).",
        RuntimeWarning,
        stacklevel=2,
    )
    pkg = types.ModuleType("mamba_ssm")
    pkg.__path__ = []  # type: ignore[attr-defined]
    ops_pkg = types.ModuleType("mamba_ssm.ops")
    ops_pkg.__path__ = []  # type: ignore[attr-defined]
    iface_mod = types.ModuleType("mamba_ssm.ops.selective_scan_interface")
    iface_mod.selective_scan_fn = _selective_scan_ref  # type: ignore[attr-defined]

    pkg.ops = ops_pkg  # type: ignore[attr-defined]
    ops_pkg.selective_scan_interface = iface_mod  # type: ignore[attr-defined]

    sys.modules["mamba_ssm"] = pkg
    sys.modules["mamba_ssm.ops"] = ops_pkg
    sys.modules["mamba_ssm.ops.selective_scan_interface"] = iface_mod
    return False


class MambaVisionBackbone(VisualBackbone):
    """Hybrid Vision Mamba (MambaVision-T) visual feature extractor."""

    def __init__(
        self,
        pretrained: bool = True,
        model_id: str = MAMBAVISION_HF_ID,
        use_dummy_fallback: bool = False,
    ) -> None:
        super().__init__()
        self.model_id = model_id
        self.use_dummy_fallback = use_dummy_fallback
        self.using_native_mamba_ssm = False

        if use_dummy_fallback:
            # Tiny deterministic CNN stub for offline unit tests only.
            self.encoder = nn.Sequential(
                nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
                nn.GELU(),
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Flatten(),
            )
            self.feature_dim = 32
            return

        self.using_native_mamba_ssm = _ensure_mamba_ssm_available()
        try:
            from transformers import AutoConfig, AutoModel

            if pretrained:
                try:
                    self.encoder = AutoModel.from_pretrained(model_id, trust_remote_code=True)
                except AttributeError as attr_err:
                    if "all_tied_weights_keys" not in str(attr_err):
                        raise
                    # Compatibility path for transformers v5.x with remote MambaVisionModel code.
                    from huggingface_hub import hf_hub_download
                    from safetensors.torch import load_file

                    cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
                    self.encoder = AutoModel.from_config(cfg, trust_remote_code=True)
                    weights_path = hf_hub_download(repo_id=model_id, filename="model.safetensors")
                    state_dict = load_file(weights_path)
                    self.encoder.load_state_dict(state_dict, strict=False)
            else:
                cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
                self.encoder = AutoModel.from_config(cfg, trust_remote_code=True)
            # MambaVision-T-1K exposes final stage dim (640) via config.dim * 2**(len(depths)-1)
            if hasattr(self.encoder.config, "hidden_size"):
                self.feature_dim = int(self.encoder.config.hidden_size)
            elif hasattr(self.encoder.config, "dim") and hasattr(self.encoder.config, "depths"):
                self.feature_dim = int(
                    self.encoder.config.dim * (2 ** (len(self.encoder.config.depths) - 1))
                )
            else:
                self.feature_dim = 640
        except Exception as exc:
            raise RuntimeError(
                f"Failed to initialize MambaVision-T ({model_id}). "
                "Verify einops / transformers / HF remote code availability."
            ) from exc

    def forward_features(self, images: torch.Tensor) -> torch.Tensor:
        if self.use_dummy_fallback:
            return self.encoder(images)

        outputs = self.encoder(images)
        if isinstance(outputs, tuple):
            # MambaVision HF returns (avg_pool, features_list)
            pooled = outputs[0]
        elif hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
            pooled = outputs.pooler_output
        elif hasattr(outputs, "last_hidden_state"):
            hs = outputs.last_hidden_state
            pooled = hs.mean(dim=(-2, -1)) if hs.ndim == 4 else hs.mean(dim=1)
        else:
            pooled = outputs
        return pooled.flatten(1)
