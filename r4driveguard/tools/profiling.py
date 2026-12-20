"""Real hardware resource profiling: Peak VRAM (MB), Latency (ms/s), and Tokens/sec.

Follows MAIN_PLAN.md standard: no FLOPs or real-time video FPS claims.
"""

from __future__ import annotations

import time
from typing import Callable, TypeVar

T = TypeVar("T")


def reset_peak_vram() -> None:
    """Reset CUDA peak memory statistics if CUDA is available."""
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
    except ImportError:
        pass


def get_peak_vram_mb() -> float:
    """Return peak CUDA allocated memory in megabytes (0.0 on CPU)."""
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            return round(float(torch.cuda.max_memory_allocated() / (1024**2)), 2)
    except ImportError:
        pass
    return 0.0


def measure_latency_ms(
    fn: Callable[[], T],
    warmup: int = 5,
    iters: int = 20,
) -> dict[str, float]:
    """Measure mean/p95 latency (ms) and Peak VRAM (MB) of a callable."""
    for _ in range(warmup):
        fn()

    reset_peak_vram()
    times_ms: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.synchronize()
        except ImportError:
            pass
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    times_sorted = sorted(times_ms)
    p95_idx = min(len(times_sorted) - 1, int(0.95 * len(times_sorted)))
    return {
        "mean_latency_ms": round(sum(times_ms) / max(len(times_ms), 1), 3),
        "p95_latency_ms": round(times_sorted[p95_idx], 3),
        "peak_vram_mb": get_peak_vram_mb(),
    }
