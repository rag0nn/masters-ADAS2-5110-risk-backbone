"""Evaluation metrics, hardware profiling, and decoupled visualization utilities."""

from r4driveguard.tools.metrics import (
    compute_aurc,
    compute_classification_metrics,
    compute_ece,
    compute_m2_safety_metrics,
    compute_nll,
)
from r4driveguard.tools.profiling import get_peak_vram_mb, reset_peak_vram

__all__ = [
    "compute_classification_metrics",
    "compute_ece",
    "compute_nll",
    "compute_aurc",
    "compute_m2_safety_metrics",
    "get_peak_vram_mb",
    "reset_peak_vram",
]
