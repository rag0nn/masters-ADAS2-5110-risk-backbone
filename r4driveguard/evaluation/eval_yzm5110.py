"""YZM5110 6'lı M1 değerlendirme, ablasyon, stres testi ve hata analizi motoru.

Bu modül yalnızca ham JSON/CSV metrik çıktılarını `results/yzm5110/` altına yazar;
hiçbir çizim/grafik üretmez (çizimler `r4driveguard/tools/vi/plot_yzm5110.py` içindedir).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from r4driveguard.constants import IDX_TO_RISK_CLASS
from r4driveguard.data.corruptions import apply_camera_corruption, corrupt_sensor_context
from r4driveguard.data.dataset import DrivingMultimodalDataset
from r4driveguard.data.prepare_bdd100k import load_jsonl
from r4driveguard.models.base import build_visual_backbone
from r4driveguard.models.context_encoder import ContextEncoder
from r4driveguard.models.multimodal_fusion import M1MultimodalNet
from r4driveguard.models.safety_lock import M1SafetyLock, SafetyLockConfig
from r4driveguard.schemas import SensorContext
from r4driveguard.tools.metrics import (
    compute_aurc,
    compute_classification_metrics,
    compute_ece,
    compute_nll,
)
from r4driveguard.training.calibrate_m1 import apply_temperature
from r4driveguard.training.train_m1 import CameraOnlyNet


def load_trained_m1_model(
    cfg: dict[str, Any],
    ckpt_path: Path,
    device: torch.device,
) -> tuple[nn.Module, str]:
    """Kaydedilmiş M1 checkpoint dosyasını moduna uygun mimariyle yükler.

    Parametreler:
        cfg: `configs/m1_base.yaml` yapılandırma sözlüğü.
        ckpt_path: Eğitilmiş `best.pt` dosya yolu.
        device: Hedef PyTorch cihazı (`cuda` veya `cpu`).

    Döndürür:
        `(model, mode)` ikilisi.
    """
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    mode = str(ckpt["mode"])
    backbone_name = str(ckpt.get("backbone", cfg["model"]["visual_backbone"]))
    aux_cfg = cfg["model"]["aux_encoder"]

    if mode in {"multimodal", "multimodal_no_dropout"}:
        vis = build_visual_backbone(backbone_name, pretrained=False)
        ctx_enc = ContextEncoder(
            embed_dim=int(aux_cfg["embed_dim"]),
            hidden_dim=int(aux_cfg["hidden_dim"]),
            out_dim=int(aux_cfg["out_dim"]),
            dropout=float(aux_cfg["dropout"]),
        )
        fus_cfg = cfg["model"]["fusion"]
        model: nn.Module = M1MultimodalNet(
            visual_backbone=vis,
            context_encoder=ctx_enc,
            fusion_hidden_dim=int(fus_cfg["hidden_dim"]),
            fusion_dropout=float(fus_cfg["dropout"]),
            modality_dropout_prob=0.0,
        )
    elif mode == "camera_only":
        kwargs = {"dynamic_img_size": True} if backbone_name == "vit_small" else {}
        model = CameraOnlyNet(backbone_name, pretrained=False, **kwargs)
    elif mode == "aux_only":
        model = ContextEncoder(
            embed_dim=int(aux_cfg["embed_dim"]),
            hidden_dim=int(aux_cfg["hidden_dim"]),
            out_dim=int(aux_cfg["out_dim"]),
            dropout=float(aux_cfg["dropout"]),
        )
    else:
        raise ValueError(f"Desteklenmeyen model modu: {mode}")

    model.load_state_dict(ckpt["model_state_dict"])
    return model.to(device).eval(), mode


@torch.no_grad()
def predict_manifest_logits(
    model: nn.Module,
    mode: str,
    dataset: DrivingMultimodalDataset,
    batch_size: int,
    device: torch.device,
    desc: str = "Değerlendirme",
) -> dict[str, Any]:
    """Bir veri kümesi üzerinde modelin ham logitlerini ve hedeflerini toplar.

    Parametreler:
        model: Değerlendirme modundaki M1 modeli.
        mode: Model modu (`aux_only`, `camera_only`, `multimodal`, `multimodal_no_dropout`).
        dataset: Değerlendirilecek `DrivingMultimodalDataset` örneği.
        batch_size: Toplu iş boyutu.
        device: Hedef PyTorch cihazı.
        desc: `tqdm` ilerleme çubuğu açıklaması.

    Döndürür:
        Logitler, hedefler ve örnek kimliklerini içeren sözlük.
    """
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    f_logits, c_logits, a_logits, targets, sample_ids = [], [], [], [], []

    for batch in tqdm(loader, desc=desc, leave=False):
        imgs = batch["image"].to(device, non_blocking=True)
        w = batch["weather_idx"].to(device, non_blocking=True)
        t = batch["timeofday_idx"].to(device, non_blocking=True)
        s = batch["scene_idx"].to(device, non_blocking=True)

        if mode in {"multimodal", "multimodal_no_dropout"}:
            out = model(imgs, w, t, s)
            f_logits.append(out.fusion_logits.cpu().numpy())
            c_logits.append(out.camera_only_logits.cpu().numpy())
            a_logits.append(out.aux_only_logits.cpu().numpy())
        elif mode == "camera_only":
            logits = model(imgs).cpu().numpy()
            f_logits.append(logits)
            c_logits.append(logits)
        else:
            _, logits = model(w, t, s)
            arr = logits.cpu().numpy()
            f_logits.append(arr)
            a_logits.append(arr)

        targets.append(batch["target"].numpy())
        sample_ids.extend(batch["sample_id"])

    return {
        "fusion_logits": np.concatenate(f_logits, axis=0),
        "camera_logits": np.concatenate(c_logits, axis=0) if c_logits else None,
        "aux_logits": np.concatenate(a_logits, axis=0) if a_logits else None,
        "targets": np.concatenate(targets, axis=0),
        "sample_ids": sample_ids,
    }


def summarize_predictions(
    logits: np.ndarray,
    targets: np.ndarray,
    temperature: float = 1.0,
) -> dict[str, float]:
    """Logitlerden sınıflandırma, kalibrasyon (ECE/NLL) ve seçici reddetme (AURC) metriklerini hesaplar.

    Parametreler:
        logits: `(N, 3)` ham model logit dizisi.
        targets: `(N,)` gerçek sınıf indeksleri.
        temperature: Doğrulama kümesinde kalibre edilmiş sıcaklık katsayısı.

    Döndürür:
        Tüm temel sayısal metrikleri içeren sözlük.
    """
    probs = apply_temperature(logits, temperature)
    preds = np.argmax(probs, axis=1)
    metrics = compute_classification_metrics(targets, preds)
    metrics["ece"] = round(compute_ece(probs, targets), 4)
    metrics["nll"] = round(compute_nll(probs, targets), 4)
    aurc_info = compute_aurc(probs, targets)
    metrics["aurc"] = round(aurc_info["aurc"], 4)
    metrics["auroc_error_detection"] = round(aurc_info["auroc_error_detection"], 4)
    return {k: round(v, 4) for k, v in metrics.items()}


def evaluate_camera_corruption_failsafe(
    model: M1MultimodalNet,
    manifest_path: Path,
    lock_cfg: SafetyLockConfig,
    corruption_type: str,
    severity: int,
    temperature_fusion: float,
    temperature_camera: float,
    image_size: int,
    batch_size: int,
    device: torch.device,
) -> dict[str, float]:
    """Bozuk kamera girdilerinde M1 Sert Emniyet Kilidi oranını ve False Green oranını ölçer.

    Parametreler:
        model: Eğitilmiş `M1MultimodalNet` modeli.
        manifest_path: Test manifesti yolu (`bdd100k_test.jsonl`).
        lock_cfg: Doğrulama kümesinde kalibre edilmiş `SafetyLockConfig`.
        corruption_type: Kamera bozulma türü (`black_frame`, `motion_blur`, `fog`, `low_light`, `occlusion`).
        severity: Bozulma şiddeti (`1..5`).
        temperature_fusion: Füzyon sıcaklık katsayısı.
        temperature_camera: Kamera başlığı sıcaklık katsayısı.
        image_size: Görüntü boyutu.
        batch_size: Toplu iş boyutu.
        device: Hedef PyTorch cihazı.

    Döndürür:
        `hard_disengage_rate_pct`, `false_green_rate_pct` ve `degraded_macro_f1` sözlüğü.
    """
    records = load_jsonl(manifest_path)
    ds = DrivingMultimodalDataset(
        manifest_path,
        image_size=image_size,
        is_train=False,
        camera_corruption=corruption_type,
        corruption_severity=severity,
    )
    preds_dict = predict_manifest_logits(
        model, "multimodal", ds, batch_size, device, desc=f"Bozulma:{corruption_type}"
    )
    f_probs = apply_temperature(preds_dict["fusion_logits"], temperature_fusion)
    c_probs = apply_temperature(preds_dict["camera_logits"], temperature_camera)
    a_probs = F.softmax(torch.from_numpy(preds_dict["aux_logits"]), dim=-1).numpy()

    lock = M1SafetyLock(lock_cfg)
    hard_disengage = 0
    false_green = 0

    for idx, rec in enumerate(records):
        raw_img = np.asarray(Image.open(rec["image_path"]).convert("RGB"), dtype=np.uint8)
        corrupted_img = apply_camera_corruption(
            raw_img, corruption_type, severity=severity, rng=np.random.default_rng(42 + idx)
        )
        ctx = SensorContext(weather=rec["weather"], timeofday=rec["timeofday"], scene=rec["scene"])
        m1_out = lock.build_m1_output(
            sample_id=rec["sample_id"],
            image_rgb=corrupted_img,
            fusion_probs=f_probs[idx],
            camera_only_probs=c_probs[idx],
            aux_only_probs=a_probs[idx],
            sensor_context=ctx,
        )
        if m1_out.m1_gate_status == "HARD_DISENGAGE":
            hard_disengage += 1
        elif m1_out.risk_class == "LOW":
            false_green += 1

    n = max(len(records), 1)
    cls_metrics = summarize_predictions(
        preds_dict["fusion_logits"], preds_dict["targets"], temperature=temperature_fusion
    )
    return {
        "hard_disengage_rate_pct": round(100.0 * hard_disengage / n, 2),
        "false_green_rate_pct": round(100.0 * false_green / n, 2),
        "degraded_macro_f1": cls_metrics["macro_f1"],
    }


def evaluate_sensor_conflict_detection(
    model: M1MultimodalNet,
    manifest_path: Path,
    lock_cfg: SafetyLockConfig,
    temperature_fusion: float,
    temperature_camera: float,
    image_size: int,
    batch_size: int,
    device: torch.device,
) -> dict[str, float]:
    """Gündüz açık karelerine `night + foggy` sensörü enjekte ederek çift kanallı çelişki yakalamasını ölçer.

    Parametreler:
        model: Eğitilmiş `M1MultimodalNet` modeli.
        manifest_path: Test manifesti yolu.
        lock_cfg: Kalibre edilmiş `SafetyLockConfig`.
        temperature_fusion: Füzyon sıcaklık katsayısı.
        temperature_camera: Kamera sıcaklık katsayısı.
        image_size: Görüntü boyutu.
        batch_size: Toplu iş boyutu.
        device: Hedef PyTorch cihazı.

    Döndürür:
        Çelişki yakalama oranı ve bozulmuş Macro-F1 metrikleri.
    """
    records = load_jsonl(manifest_path)
    ds = DrivingMultimodalDataset(
        manifest_path,
        image_size=image_size,
        is_train=False,
        sensor_corruption="conflict_day_to_night_fog",
    )
    preds_dict = predict_manifest_logits(
        model, "multimodal", ds, batch_size, device, desc="Sensör Çelişkisi"
    )
    f_probs = apply_temperature(preds_dict["fusion_logits"], temperature_fusion)
    c_probs = apply_temperature(preds_dict["camera_logits"], temperature_camera)
    a_probs = F.softmax(torch.from_numpy(preds_dict["aux_logits"]), dim=-1).numpy()

    lock = M1SafetyLock(lock_cfg)
    day_total = 0
    conflict_caught = 0
    for idx, rec in enumerate(records):
        if rec["timeofday"] != "daytime":
            continue
        day_total += 1
        img = np.asarray(Image.open(rec["image_path"]).convert("RGB"), dtype=np.uint8)
        bad_ctx = corrupt_sensor_context(
            SensorContext(weather=rec["weather"], timeofday=rec["timeofday"], scene=rec["scene"]),
            mode="conflict_day_to_night_fog",
        )
        m1_out = lock.build_m1_output(
            sample_id=rec["sample_id"],
            image_rgb=img,
            fusion_probs=f_probs[idx],
            camera_only_probs=c_probs[idx],
            aux_only_probs=a_probs[idx],
            sensor_context=bad_ctx,
        )
        if m1_out.modality_conflict_flag:
            conflict_caught += 1

    cls_metrics = summarize_predictions(
        preds_dict["fusion_logits"], preds_dict["targets"], temperature=temperature_fusion
    )
    return {
        "daytime_samples_tested": day_total,
        "conflict_detection_rate_pct": round(100.0 * conflict_caught / max(day_total, 1), 2),
        "conflicted_macro_f1": cls_metrics["macro_f1"],
    }


def extract_top_failure_cases(
    manifest_path: Path,
    logits: np.ndarray,
    targets: np.ndarray,
    temperature: float = 1.0,
    top_k: int = 12,
) -> list[dict[str, Any]]:
    """En yüksek güvenle yanlış tahmin edilen zorlu örnekleri hata analizi için seçer.

    Parametreler:
        manifest_path: İlgili veri manifesti yolu.
        logits: `(N, 3)` model logitleri.
        targets: `(N,)` gerçek etiket indeksleri.
        temperature: Sıcaklık katsayısı.
        top_k: Dışa aktarılacak en zorlu hata sayısı.

    Döndürür:
        Hata analizi kayıt listesi.
    """
    records = load_jsonl(manifest_path)
    probs = apply_temperature(logits, temperature)
    preds = np.argmax(probs, axis=1)
    confs = np.max(probs, axis=1)

    wrong_indices = [i for i in range(len(records)) if preds[i] != targets[i]]
    wrong_indices.sort(key=lambda i: float(confs[i]), reverse=True)

    failures: list[dict[str, Any]] = []
    for idx in wrong_indices[:top_k]:
        rec = records[idx]
        failures.append(
            {
                "sample_id": rec["sample_id"],
                "image_path": rec["image_path"],
                "weather": rec["weather"],
                "timeofday": rec["timeofday"],
                "scene": rec["scene"],
                "gt_class": IDX_TO_RISK_CLASS[int(targets[idx])],
                "pred_class": IDX_TO_RISK_CLASS[int(preds[idx])],
                "confidence": round(float(confs[idx]), 4),
            }
        )
    return failures


def save_json_report(payload: dict[str, Any], path: Path) -> None:
    """Sonuç sözlüğünü okunabilir UTF-8 JSON dosyasına kaydeder."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
