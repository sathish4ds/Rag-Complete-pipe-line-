from __future__ import annotations

import time
from collections import defaultdict
from typing import Any

import structlog

logger = structlog.get_logger(__name__)


class LatencyMonitor:
    """Monitor and track latencies across pipeline stages."""

    def __init__(self) -> None:
        self._latencies: dict[str, list[float]] = defaultdict(list)

    def record(self, stage: str, latency_ms: float) -> None:
        self._latencies[stage].append(latency_ms)

    def time(self, stage: str) -> _Timer:
        return _Timer(self, stage)

    def stats(self) -> dict[str, dict[str, float]]:
        stats: dict[str, dict[str, float]] = {}
        for stage, times in self._latencies.items():
            if not times:
                continue
            sorted_times = sorted(times)
            n = len(sorted_times)
            stats[stage] = {
                "count": n,
                "min_ms": round(min(times), 2),
                "max_ms": round(max(times), 2),
                "avg_ms": round(sum(times) / n, 2),
                "p50_ms": round(sorted_times[n // 2], 2),
                "p95_ms": round(sorted_times[int(n * 0.95)], 2),
                "p99_ms": round(sorted_times[int(n * 0.99)], 2),
            }
        return stats

    def summary(self) -> dict[str, Any]:
        return {
            "stages": self.stats(),
            "total_calls": sum(len(v) for v in self._latencies.values()),
        }

    def reset(self) -> None:
        self._latencies.clear()


class _Timer:
    def __init__(self, monitor: LatencyMonitor, stage: str) -> None:
        self.monitor = monitor
        self.stage = stage
        self.start: float = 0.0

    def __enter__(self) -> _Timer:
        self.start = time.perf_counter()
        return self

    def __exit__(self, *args: Any) -> None:
        elapsed = (time.perf_counter() - self.start) * 1000
        self.monitor.record(self.stage, elapsed)
