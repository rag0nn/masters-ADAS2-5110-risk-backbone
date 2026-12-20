"""YZM5120 plotting module: reads ONLY saved JSON/CSV from results/yzm5120/."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_yzm5120_results(results_dir: Path) -> dict[str, Any]:
    """Load saved YZM5120 Vision Mamba vs. CNN vs. ViT benchmark summary JSON."""
    summary_path = results_dir / "summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing YZM5120 results file: {summary_path}")
    return json.loads(summary_path.read_text(encoding="utf-8"))
