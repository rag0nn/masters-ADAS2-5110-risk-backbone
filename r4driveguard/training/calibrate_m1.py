"""M1 Validation-Only Calibration (Temperature Scaling + Safety Lock) & M1Output Exporter.

Enforces the locked-test-set rule:
- Temperature ``T`` and ``entropy_threshold`` are fitted STRICTLY on ``val``.
- Never tunes any threshold on ``test`` or ``adverse_test``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.optimize import minimize_scalar
from torch.utils.data import DataLoader

from r4driveguard.data.corruptions import simulate_temporal_window
from r4driveguard.data.dataset import DrivingMultimodalDataset
from r4driveguard.data.prepare_bdd100k import load_jsonl, save_jsonl
from r4driveguard.models.multimodal_fusion import M1MultimodalNet
from r4driveguard.models.safety_lock import (
    M1SafetyLock,
    SafetyLockConfig,
    compute_shannon_entropy,
)
from r4driveguard.schemas import SensorContext
from r4driveguard.tools.metrics import compute_ece, compute_nll


def fit_temperature_scaling(logits: np.ndarray, targets: np.ndarray) -> float:
    """Find scalar temperature T > 0 minimizing NLL on validation logits."""

    def _nll_for_t(temp: float) -> float:
        scaled = logits / max(temp, 1e-4)
        scaled = scaled - np.max(scaled, axis=1, keepdims=True)
        exp_s = np.exp(scaled)
        probs = exp_s / np.sum(exp_s, axis=1, keepdims=True)
        return compute_nll(probs, targets)

    res = minimize_scalar(_nll_for_t, bounds=(0.2, 5.0), method="bounded")
    return float(round(float(res.x), 4))


def apply_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Apply scalar temperature scaling and return normalized probabilities."""
    scaled = logits / max(temperature, 1e-4)
    scaled = scaled - np.max(scaled, axis=1, keepdims=True)
    exp_s = np.exp(scaled)
    return exp_s / np.sum(exp_s, axis=1, keepdims=True)


def calibrate_entropy_threshold(
    camera_probs: np.ndarray,
    targets: np.ndarray,
    target_error_rejection_quantile: float = 0.95,
) -> float:
    """Doğrulama kümesindeki doğru tahminlerin entropi dağılımından eşik belirler."""
    entropies = np.array([compute_shannon_entropy(p) for p in camera_probs], dtype=np.float64)
    preds = np.argmax(camera_probs, axis=1)
    correct_ent = entropies[preds == targets]
    if len(correct_ent) == 0:
        return 0.95
    tau = float(np.quantile(correct_ent, target_error_rejection_quantile))
    return float(round(np.clip(tau, 0.75, 1.05), 4))


@torch.no_grad()
def collect_m1_logits(
    model: M1MultimodalNet,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, np.ndarray]:
    """Collect raw fusion, camera-only, and aux-only logits + targets from a DataLoader."""
    model.eval()
    f_list, c_list, a_list, y_list = [], [], [], []
    for batch in loader:
        imgs = batch["image"].to(device, non_blocking=True)
        w = batch["weather_idx"].to(device, non_blocking=True)
        t = batch["timeofday_idx"].to(device, non_blocking=True)
        s = batch["scene_idx"].to(device, non_blocking=True)

        out = model(imgs, w, t, s)
        f_list.append(out.fusion_logits.cpu().numpy())
        c_list.append(out.camera_only_logits.cpu().numpy())
        a_list.append(out.aux_only_logits.cpu().numpy())
        y_list.append(batch["target"].numpy())

    return {
        "fusion_logits": np.concatenate(f_list, axis=0),
        "camera_logits": np.concatenate(c_list, axis=0),
        "aux_logits": np.concatenate(a_list, axis=0),
        "targets": np.concatenate(y_list, axis=0),
    }


def calibrate_m1_on_val(
    model: M1MultimodalNet,
    val_manifest: Path,
    base_lock_cfg: SafetyLockConfig,
    image_size: int = 224,
    batch_size: int = 32,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Fit Temperature Scaling & entropy threshold strictly on the validation manifest."""
    device = device or next(model.parameters()).device
    val_ds = DrivingMultimodalDataset(val_manifest, image_size=image_size, is_train=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    collected = collect_m1_logits(model, val_loader, device)
    f_logits = collected["fusion_logits"]
    c_logits = collected["camera_logits"]
    targets = collected["targets"]

    raw_probs = apply_temperature(f_logits, 1.0)
    temp_fusion = fit_temperature_scaling(f_logits, targets)
    cal_probs = apply_temperature(f_logits, temp_fusion)

    temp_cam = fit_temperature_scaling(c_logits, targets)
    cal_cam_probs = apply_temperature(c_logits, temp_cam)
    entropy_tau = calibrate_entropy_threshold(cal_cam_probs, targets)

    return {
        "temperature_fusion": temp_fusion,
        "temperature_camera": temp_cam,
        "val_ece_before": round(compute_ece(raw_probs, targets), 4),
        "val_ece_after": round(compute_ece(cal_probs, targets), 4),
        "val_nll_before": round(compute_nll(raw_probs, targets), 4),
        "val_nll_after": round(compute_nll(cal_probs, targets), 4),
        "calibrated_safety_lock": {
            "high_risk_threshold": base_lock_cfg.high_risk_threshold,
            "entropy_threshold": entropy_tau,
            "blur_corrupted_threshold": base_lock_cfg.blur_corrupted_threshold,
            "blur_degraded_threshold": base_lock_cfg.blur_degraded_threshold,
            "dark_ratio_corrupted_threshold": base_lock_cfg.dark_ratio_corrupted_threshold,
            "overexposed_corrupted_threshold": base_lock_cfg.overexposed_corrupted_threshold,
            "conflict_js_weight": base_lock_cfg.conflict_js_weight,
            "conflict_phys_weight": base_lock_cfg.conflict_phys_weight,
            "conflict_threshold": base_lock_cfg.conflict_threshold,
        },
    }


@torch.no_grad()
def export_m1_outputs(
    model: M1MultimodalNet,
    manifest_path: Path,
    output_jsonl: Path,
    lock_cfg: SafetyLockConfig,
    temperature_fusion: float = 1.0,
    temperature_camera: float = 1.0,
    image_size: int = 224,
    batch_size: int = 32,
    device: torch.device | None = None,
) -> int:
    """Run calibrated M1 over a manifest and export serialized ``M1Output`` records to JSONL."""
    device = device or next(model.parameters()).device
    records = load_jsonl(manifest_path)
    if not records:
        print(f"[UYARI] Boş manifest atlandı: {manifest_path}")
        return 0
    ds = DrivingMultimodalDataset(manifest_path, image_size=image_size, is_train=False)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

    collected = collect_m1_logits(model, loader, device)
    f_probs_all = apply_temperature(collected["fusion_logits"], temperature_fusion)
    c_probs_all = apply_temperature(collected["camera_logits"], temperature_camera)
    a_probs_all = F.softmax(torch.from_numpy(collected["aux_logits"]), dim=-1).numpy()

    lock = M1SafetyLock(lock_cfg)
    exported: list[dict[str, Any]] = []

    for idx, rec in enumerate(records):
        img_rgb = np.asarray(Image.open(rec["image_path"]).convert("RGB"), dtype=np.uint8)
        ctx = SensorContext(
            weather=rec["weather"],
            timeofday=rec["timeofday"],
            scene=rec["scene"],
        )
        expected_score = float(0.5 * f_probs_all[idx, 1] + 1.0 * f_probs_all[idx, 2])
        frames, delta, flicker = simulate_temporal_window(expected_score, mode="stable")

        m1_out = lock.build_m1_output(
            sample_id=rec["sample_id"],
            image_rgb=img_rgb,
            fusion_probs=f_probs_all[idx],
            camera_only_probs=c_probs_all[idx],
            aux_only_probs=a_probs_all[idx],
            sensor_context=ctx,
            temporal_window=frames,
            risk_delta=delta,
            flicker_flag=flicker,
        )
        exported.append(
            {
                "m1_output": m1_out.model_dump(),
                "sensor_context": ctx.model_dump(),
                "gt_risk_class": rec["risk_class"],
                "dataset": rec.get("dataset", "unknown"),
            }
        )

    save_jsonl(exported, output_jsonl)
    return len(exported)
