"""Synthetic traffic stream + replay driver.

The replay simulates one day of production traffic: a mix of paraphrased queries
(should hit the cache after warmup), genuinely new questions (should miss and
generate fresh answers), and out-of-domain questions (should miss the cache AND
quietly ratchet up the drift signal).

The 30/60/10 split is deliberate. Real traffic in a stable product is roughly
that shape: a long tail of "the same question worded differently" that the cache
should eat, a steady stream of new but in-domain questions, and a small but
nonzero trickle of garbage that shouldn't crash the system.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class ReplayMetrics:
    total_queries: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    latencies_cached: list[float] = field(default_factory=list)
    latencies_uncached: list[float] = field(default_factory=list)
    drift_alerts: list[dict] = field(default_factory=list)
    per_kind_counts: dict[str, int] = field(default_factory=dict)
    cost_estimate_usd: float = 0.0

    @property
    def hit_rate(self) -> float:
        return self.cache_hits / self.total_queries if self.total_queries else 0.0

    @property
    def mean_latency_cached(self) -> float:
        return sum(self.latencies_cached) / len(self.latencies_cached) if self.latencies_cached else 0.0

    @property
    def mean_latency_uncached(self) -> float:
        return sum(self.latencies_uncached) / len(self.latencies_uncached) if self.latencies_uncached else 0.0

    def as_dict(self) -> dict:
        return {
            "total": self.total_queries,
            "hits": self.cache_hits,
            "misses": self.cache_misses,
            "hit_rate": round(self.hit_rate, 3),
            "mean_latency_cached_ms": round(self.mean_latency_cached * 1000, 1),
            "mean_latency_uncached_ms": round(self.mean_latency_uncached * 1000, 1),
            "drift_alerts": self.drift_alerts,
            "per_kind": self.per_kind_counts,
            "cost_estimate_usd": round(self.cost_estimate_usd, 4),
        }


def load_traffic(path: str) -> list[dict]:
    """Load the synthetic 100-query stream. Each entry: {id, kind, query, parent_id}."""
    return json.loads(Path(path).read_text())


# Rough cost-estimate constants — Groq Llama 3.1 8B-instant pricing as of 2025.
# Cached call = ~free (cache_control hit). Uncached call ~ 2k input + 80 output tokens.
COST_PER_UNCACHED_USD = 0.0008  # ballpark for a tiny Groq call
COST_PER_CACHED_USD = 0.0       # local Chroma cosine + dict lookup, no LLM


def replay(
    stream: list[dict],
    pipeline_run_fn,
    cache,
    trace_logger,
    drift_detector,
    batch_size: int = 10,
    on_batch=None,
) -> ReplayMetrics:
    """Drive the queries through the wrapped pipeline, batched.

    pipeline_run_fn is the INSTRUMENTED runner from trace.instrument_pipeline —
    it knows how to consult the cache, write spans, and feed the drift detector.
    """
    metrics = ReplayMetrics()

    for i, entry in enumerate(stream):
        kind = entry.get("kind", "unknown")
        metrics.per_kind_counts[kind] = metrics.per_kind_counts.get(kind, 0) + 1

        t0 = time.perf_counter()
        out = pipeline_run_fn(entry["query"])
        elapsed = time.perf_counter() - t0

        cache_hit = bool(out.get("cache_hit"))
        metrics.total_queries += 1
        if cache_hit:
            metrics.cache_hits += 1
            metrics.latencies_cached.append(elapsed)
            metrics.cost_estimate_usd += COST_PER_CACHED_USD
        else:
            metrics.cache_misses += 1
            metrics.latencies_uncached.append(elapsed)
            metrics.cost_estimate_usd += COST_PER_UNCACHED_USD

        # End-of-batch: check drift, fire alert if needed.
        if (i + 1) % batch_size == 0:
            batch_idx = (i + 1) // batch_size
            divergence = drift_detector.divergence()
            alerting = drift_detector.should_alert()
            snap = {
                "batch": batch_idx,
                "divergence": round(divergence, 4),
                "alerting": alerting,
            }
            if alerting:
                metrics.drift_alerts.append(snap)
            if on_batch is not None:
                on_batch(snap)

    return metrics
