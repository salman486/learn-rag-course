"""Replay driver — runs the 200-query stream through the pipeline + cache.

Two responsibilities:
  1. Drive queries through whatever instrumented runner you give it.
  2. Collect ReplayMetrics so you can answer the lesson's gating questions:
        - Did we hit the >=25% cache-hit-rate target at threshold 0.93?
        - Was the wrong-answer rate on cached responses below 1%?
        - How does latency compare on cached vs uncached paths?

The replay does NOT compute RAGAS faithfulness inline (that's expensive). It
records cached-response samples in `cached_response_samples` so a downstream
`ci_eval --cache-aware` pass can score them with the LLM judge.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable


@dataclass
class ReplayMetrics:
    total_queries: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    latencies_cached: list[float] = field(default_factory=list)
    latencies_uncached: list[float] = field(default_factory=list)
    per_kind_counts: dict[str, int] = field(default_factory=dict)
    per_kind_hits: dict[str, int] = field(default_factory=dict)
    cached_response_samples: list[dict] = field(default_factory=list)
    cost_estimate_usd: float = 0.0

    @property
    def hit_rate(self) -> float:
        return self.cache_hits / self.total_queries if self.total_queries else 0.0

    @property
    def mean_latency_cached(self) -> float:
        return (sum(self.latencies_cached) / len(self.latencies_cached)
                if self.latencies_cached else 0.0)

    @property
    def mean_latency_uncached(self) -> float:
        return (sum(self.latencies_uncached) / len(self.latencies_uncached)
                if self.latencies_uncached else 0.0)

    def per_kind_hit_rate(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for kind, total in self.per_kind_counts.items():
            hits = self.per_kind_hits.get(kind, 0)
            out[kind] = hits / total if total else 0.0
        return out

    def as_dict(self) -> dict:
        return {
            "total": self.total_queries,
            "hits": self.cache_hits,
            "misses": self.cache_misses,
            "hit_rate": round(self.hit_rate, 3),
            "mean_latency_cached_ms": round(self.mean_latency_cached * 1000, 1),
            "mean_latency_uncached_ms": round(self.mean_latency_uncached * 1000, 1),
            "per_kind_counts": self.per_kind_counts,
            "per_kind_hits": self.per_kind_hits,
            "per_kind_hit_rate": {k: round(v, 3) for k, v in self.per_kind_hit_rate().items()},
            "n_cached_samples": len(self.cached_response_samples),
            "cost_estimate_usd": round(self.cost_estimate_usd, 4),
        }


def load_traffic(path: str) -> list[dict]:
    """Load the 200-query stream. Each entry: {id, kind, query, parent_id}."""
    return json.loads(Path(path).read_text())


# Cost estimate constants — Groq Llama 3.1 8B-instant ballpark.
# Cached call = ~free (skip embed+retrieve+LLM). Uncached = real Groq + Jina.
COST_PER_UNCACHED_USD = 0.0008
COST_PER_CACHED_USD = 0.00002


def _instrumented_runner(
    pipeline_run_fn: Callable[[str], dict],
    cache,
    embed_fn: Callable[[str], list[float]],
    trace_logger=None,
) -> Callable[[str], dict]:
    """Wrap pipeline_run_fn with cache lookup + insert + (optional) tracing.

    The wrapper is what makes the replay observable. Without it, the pipeline
    runs fine but you get no traces — the same pattern as agent-1.
    """
    # Track tracer inside a 1-element list so the inner closure can disable it.
    tracer_state = [trace_logger]

    def wrapped(query: str) -> dict:
        tracer = tracer_state[0]
        # Optional: rotate trace_id per query so a flame chart per query is easy.
        if tracer is not None and hasattr(tracer, "new_trace"):
            try:
                tracer.new_trace()
            except NotImplementedError:
                tracer_state[0] = None
                tracer = None

        def _maybe_span(name: str):
            if tracer is None:
                return _Nullspan()
            try:
                return tracer.start_span(name)
            except NotImplementedError:
                return _Nullspan()

        with _maybe_span("pipeline.run") as root:
            _safe_set(root, "input.value", query)

            # Embed the query once and reuse for cache.
            with _maybe_span("embed.query") as s_emb:
                q_emb = embed_fn(query)
                _safe_set(s_emb, "embedding.dim", len(q_emb))

            # Cache lookup.
            with _maybe_span("cache.lookup") as s_cache:
                hit = cache.lookup(query, q_emb)
                _safe_set(s_cache, "cache.threshold", getattr(cache, "threshold", None))
                if hit is not None:
                    _safe_set(s_cache, "cache.hit", True)
                    _safe_set(s_cache, "cache.score", hit.score)
                    _safe_set(root, "output.value", hit.answer)
                    _safe_set(root, "cache.hit", True)
                    return {
                        "answer": hit.answer,
                        "chunk_ids": hit.chunk_ids,
                        "contexts": [],
                        "latency_s": 0.0,
                        "cache_hit": True,
                        "cache_score": hit.score,
                    }
                _safe_set(s_cache, "cache.hit", False)

            # Cache miss path: run the real pipeline and store the answer.
            with _maybe_span("retrieve_rerank_generate") as s_run:
                result = pipeline_run_fn(query)
                _safe_set(s_run, "retrieval.documents", result.get("chunk_ids", []))
                _safe_set(s_run, "llm.latency_s", result.get("latency_s", 0.0))

            with _maybe_span("cache.insert"):
                cache.insert(query, q_emb, result["answer"], result["chunk_ids"])

            _safe_set(root, "output.value", result.get("answer", ""))
            _safe_set(root, "cache.hit", False)
            return {**result, "cache_hit": False, "cache_score": 0.0}

    return wrapped


class _Nullspan:
    """No-op span used when the trace logger is stubbed or absent."""

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None


def _safe_set(span, key, value):
    if span is None:
        return
    setter = getattr(span, "set_attribute", None)
    if setter is None:
        return
    try:
        setter(key, value)
    except NotImplementedError:
        pass


def replay(
    stream: list[dict],
    pipeline_run_fn: Callable[[str], dict],
    cache,
    trace_logger=None,
    embed_fn: Callable[[str], list[float]] | None = None,
    batch_size: int = 20,
    on_batch: Callable[[dict], None] | None = None,
    sample_cached_for_eval: int = 20,
) -> ReplayMetrics:
    """Drive the queries through the wrapped pipeline.

    pipeline_run_fn must take a query string and return
    {answer, chunk_ids, contexts, latency_s}. The wrapping with cache + traces
    happens here.

    embed_fn is required so the cache can compute query embeddings. If omitted,
    we'll error on the first cache lookup.
    """
    if embed_fn is None:
        raise ValueError("replay() needs embed_fn — give it pipeline.embed_query or a mock.")

    metrics = ReplayMetrics()
    wrapped = _instrumented_runner(pipeline_run_fn, cache, embed_fn, trace_logger)

    n_cached_collected = 0
    for i, entry in enumerate(stream):
        kind = entry.get("kind", "unknown")
        metrics.per_kind_counts[kind] = metrics.per_kind_counts.get(kind, 0) + 1

        t0 = time.perf_counter()
        out = wrapped(entry["query"])
        elapsed = time.perf_counter() - t0

        cache_hit = bool(out.get("cache_hit"))
        metrics.total_queries += 1
        if cache_hit:
            metrics.cache_hits += 1
            metrics.per_kind_hits[kind] = metrics.per_kind_hits.get(kind, 0) + 1
            metrics.latencies_cached.append(elapsed)
            metrics.cost_estimate_usd += COST_PER_CACHED_USD
            # Sample some cached responses for the cache-aware faithfulness check.
            if n_cached_collected < sample_cached_for_eval:
                metrics.cached_response_samples.append({
                    "id": entry["id"],
                    "kind": kind,
                    "query": entry["query"],
                    "answer": out.get("answer", ""),
                    "chunk_ids": out.get("chunk_ids", []),
                    "cache_score": out.get("cache_score", 0.0),
                })
                n_cached_collected += 1
        else:
            metrics.cache_misses += 1
            metrics.latencies_uncached.append(elapsed)
            metrics.cost_estimate_usd += COST_PER_UNCACHED_USD

        if (i + 1) % batch_size == 0:
            snap = {
                "batch": (i + 1) // batch_size,
                "total_so_far": metrics.total_queries,
                "hits_so_far": metrics.cache_hits,
                "hit_rate_so_far": round(metrics.hit_rate, 3),
            }
            if on_batch is not None:
                on_batch(snap)

    return metrics
