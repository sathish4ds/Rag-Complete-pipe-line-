# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
# ---
# %% [markdown]
# # Latency Benchmark
# 
# Measure P50/P95/P99 latency across pipeline stages.

# %%
import sys
sys.path.insert(0, "..")

import time
import numpy as np
from collections import defaultdict
from app.observability.latency_monitor import LatencyMonitor

# %%
monitor = LatencyMonitor()

# Simulate pipeline stages
stages = ["ingestion", "chunking", "embedding", "indexing", "retrieval", "reranking", "generation"]
for _ in range(100):
    for stage in stages:
        import random
        latency = random.gauss(50, 20) if stage != "generation" else random.gauss(500, 200)
        monitor.record(stage, max(1, latency))

# %%
stats = monitor.stats()
print(f"{'Stage':<15} {'Count':<8} {'Avg(ms)':<12} {'P50(ms)':<12} {'P95(ms)':<12} {'P99(ms)':<12}")
print("="*80)
for stage in stages:
    s = stats[stage]
    print(f"{stage:<15} {s['count']:<8} {s['avg_ms']:<12.1f} {s['p50_ms']:<12.1f} {s['p95_ms']:<12.1f} {s['p99_ms']:<12.1f}")

# %%
print("\n\nTotal pipeline latency breakdown:")
total = sum(s['avg_ms'] for s in stats.values())
for stage in stages:
    pct = stats[stage]['avg_ms'] / total * 100
    print(f"  {stage:<15}: {stats[stage]['avg_ms']:.1f}ms ({pct:.1f}%)")

print(f"\n  {'TOTAL':<15}: {total:.1f}ms")

# %% [markdown]
# ## Key Insights
# - Generation is typically the bottleneck (60-80% of total)
# - Embedding and retrieval are memory-bound
# - Chunking and ingestion are CPU-bound
# - Use caching to reduce latency on repeated queries
