"""Global project-wide constants shared across YZM5110, YZM5120, and YZM5109.

Module-specific constants live in their respective packages:
- ``r4driveguard/data/constants.py``
- ``r4driveguard/models/constants.py``
"""

from pathlib import Path

# Reproducibility seeds for all training runs (mean ± std across 3 seeds).
SEEDS: tuple[int, ...] = (42, 123, 2026)

# 3-class driving risk taxonomy (shared across BDD100K, ACDC, and DAWN).
RISK_CLASSES: tuple[str, ...] = ("LOW", "MEDIUM", "HIGH")
RISK_CLASS_TO_IDX: dict[str, int] = {label: idx for idx, label in enumerate(RISK_CLASSES)}
IDX_TO_RISK_CLASS: dict[int, str] = {idx: label for idx, label in enumerate(RISK_CLASSES)}
NUM_RISK_CLASSES: int = len(RISK_CLASSES)

# Level-2 Steering Assist states (monotonic severity order).
STEERING_STATES: tuple[str, ...] = (
    "KEEP_ACTIVE",
    "CAUTION_HANDS_ON",
    "DISENGAGE_TAKEOVER",
)
STEERING_STATE_SEVERITY: dict[str, int] = {
    state: idx for idx, state in enumerate(STEERING_STATES)
}

# M1 Hard Safety Lock gate statuses.
M1_GATE_STATUSES: tuple[str, ...] = ("PASS", "HARD_DISENGAGE")

# Camera quality and auxiliary sensor health statuses.
QUALITY_FLAGS: tuple[str, ...] = ("OK", "DEGRADED", "CORRUPTED")
AUX_STATUSES: tuple[str, ...] = ("PRESENT", "PARTIAL_MISSING", "ALL_MISSING")

# Canonical repository directories (relative to repo root).
REPO_ROOT: Path = Path(__file__).resolve().parent.parent
CONFIGS_DIR: Path = REPO_ROOT / "configs"
DATA_DIR: Path = REPO_ROOT / "data"
RESULTS_DIR: Path = REPO_ROOT / "results"
SAMPLE_DATA_DIR: Path = REPO_ROOT / "sample_data"
