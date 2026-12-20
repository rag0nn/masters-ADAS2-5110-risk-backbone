"""YZM5109 plotting module: reads ONLY saved JSON/CSV from results/yzm5109/."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_yzm5109_results(results_dir: Path) -> dict[str, Any]:
    """Load saved YZM5109 E1-E6 LLM evaluation summary JSON."""
    summary_path = results_dir / "summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing YZM5109 results file: {summary_path}")
    return json.loads(summary_path.read_text(encoding="utf-8"))
