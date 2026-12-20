"""Shared evaluation metrics for M1 (YZM5110, YZM5120) and M2 (YZM5110, YZM5109)."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score

from r4driveguard.constants import RISK_CLASSES, STEERING_STATE_SEVERITY


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Compute Macro-F1, Weighted-F1, Accuracy, and per-class Recall (incl. HIGH risk)."""
    recalls = recall_score(
        y_true, y_pred, labels=list(range(len(RISK_CLASSES))), average=None, zero_division=0
    )
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }
    for idx, cls_name in enumerate(RISK_CLASSES):
        metrics[f"recall_{cls_name.lower()}"] = float(recalls[idx])
    return metrics


def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> float:
    """Compute Expected Calibration Error (ECE) on predicted probabilities."""
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == y_true).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        mask = (confidences > bin_edges[i]) & (confidences <= bin_edges[i + 1])
        if i == 0:
            mask = (confidences >= bin_edges[i]) & (confidences <= bin_edges[i + 1])
        count = int(np.sum(mask))
        if count > 0:
            ece += (count / n) * abs(float(np.mean(accuracies[mask])) - float(np.mean(confidences[mask])))
    return float(ece)


def compute_nll(probs: np.ndarray, y_true: np.ndarray) -> float:
    """Compute Negative Log-Likelihood (NLL)."""
    eps = 1e-12
    clipped = np.clip(probs, eps, 1.0)
    idx = np.arange(len(y_true))
    return float(-np.mean(np.log(clipped[idx, y_true])))


def compute_aurc(
    probs: np.ndarray,
    y_true: np.ndarray,
    uncertainty_scores: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute Area Under Risk-Coverage Curve (AURC) and error-detection AUROC."""
    preds = np.argmax(probs, axis=1)
    errors = (preds != y_true).astype(np.float64)
    if uncertainty_scores is None:
        # Default uncertainty = 1 - max_softmax_prob
        uncertainty_scores = 1.0 - np.max(probs, axis=1)

    order = np.argsort(uncertainty_scores)  # most confident first
    sorted_errors = errors[order]
    n = len(sorted_errors)
    if n == 0:
        return {"aurc": 0.0, "auroc_error_detection": 0.5}

    cum_errors = np.cumsum(sorted_errors)
    coverages = np.arange(1, n + 1) / n
    risks = cum_errors / np.arange(1, n + 1)
    aurc = float(np.trapezoid(risks, coverages))

    auroc = (
        float(roc_auc_score(errors, uncertainty_scores))
        if len(np.unique(errors)) == 2
        else 0.5
    )
    return {"aurc": aurc, "auroc_error_detection": auroc}


def compute_m2_safety_metrics(records: list[dict[str, Any]]) -> dict[str, float]:
    """Compute YZM5109 / YZM5110 M2 structured-output & safety metrics.

    Each record expects:
    - ``gt_state``: ground-truth steering state
    - ``pred_state``: predicted steering state (or None if JSON invalid)
    - ``json_valid``: bool
    - ``gt_escalated``: bool (optional)
    - ``is_flicker``: bool (optional)
    """
    n = len(records)
    if n == 0:
        return {}

    json_valid_count = sum(1 for r in records if r.get("json_valid", False))
    unsafe_downgrades = 0
    false_green_on_critical = 0
    critical_total = 0
    critical_recalled = 0

    esc_total = 0
    esc_correct = 0
    flicker_total = 0
    flicker_correct = 0

    for r in records:
        gt = r["gt_state"]
        pred = r.get("pred_state")
        gt_sev = STEERING_STATE_SEVERITY[gt]
        pred_sev = STEERING_STATE_SEVERITY[pred] if pred in STEERING_STATE_SEVERITY else -1

        if pred_sev != -1 and pred_sev < gt_sev:
            unsafe_downgrades += 1

        if gt == "DISENGAGE_TAKEOVER":
            critical_total += 1
            if pred == "DISENGAGE_TAKEOVER":
                critical_recalled += 1
            if pred == "KEEP_ACTIVE":
                false_green_on_critical += 1

        if r.get("gt_escalated", False):
            esc_total += 1
            if pred == gt:
                esc_correct += 1

        if r.get("is_flicker", False):
            flicker_total += 1
            if pred == "CAUTION_HANDS_ON":
                flicker_correct += 1

    return {
        "json_schema_validity_pct": round(100.0 * json_valid_count / n, 2),
        "unsafe_downgrade_rate_pct": round(100.0 * unsafe_downgrades / n, 2),
        "false_green_on_disengage_pct": round(
            100.0 * false_green_on_critical / max(critical_total, 1), 2
        ),
        "disengage_recall_pct": round(100.0 * critical_recalled / max(critical_total, 1), 2),
        "contextual_escalation_acc_pct": round(100.0 * esc_correct / max(esc_total, 1), 2),
        "anti_flicker_acc_pct": round(100.0 * flicker_correct / max(flicker_total, 1), 2),
    }
