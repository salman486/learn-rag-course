"""Lesson 10 CLI — replay synthetic traffic through the production ops shell.

Run:
    python main.py [--threshold 0.95] [--limit 100]

Optional --mock skips Jina/Groq entirely and uses deterministic fake embeddings —
handy for showing the orchestration without burning API credits.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from cache import SemanticCache
from drift import DriftDetector
from trace import TraceLogger, instrument_pipeline
from traffic import load_traffic, replay


def _fake_embed(text: str, dim: int = 1024) -> list[float]:
    """Deterministic hash-based fake embedding. Used in --mock mode and tests."""
    # Sample two normal-ish floats per byte of digest, repeat to fill `dim`.
    digest = hashlib.sha256(text.encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))
    v = rng.standard_normal(dim)
    v /= np.linalg.norm(v) or 1.0
    return v.tolist()


def _fake_pipeline_run(query: str) -> dict:
    """Mocked pipeline — returns a templated answer with no LLM call."""
    return {
        "answer": f"[mock answer for {query!r}]",
        "chunk_ids": ["mock_chunk_0", "mock_chunk_1"],
        "contexts": [f"mock context for {query!r}"],
        "latency_s": 0.01,
    }


def _build_reference_embeddings(mock: bool, corpus_size: int = 60) -> np.ndarray:
    """Reference centroid source: real corpus embeddings if available, else seeded fake."""
    if not mock:
        try:
            from pipeline import load_corpus_embeddings
            embs = load_corpus_embeddings()
            if embs:
                return np.asarray(embs, dtype=np.float64)
        except Exception as e:
            print(f"[warn] corpus embedding load failed ({e!r}); falling back to mock reference.")
    rng = np.random.default_rng(42)
    base = rng.standard_normal((corpus_size, 1024))
    base /= np.linalg.norm(base, axis=1, keepdims=True)
    return base


def main():
    parser = argparse.ArgumentParser(description="Lesson 10 — production RAG ops replay.")
    parser.add_argument("--threshold", type=float, default=0.95, help="semantic cache cosine threshold")
    parser.add_argument("--drift-threshold", type=float, default=0.25)
    parser.add_argument("--limit", type=int, default=100, help="how many traffic entries to replay")
    parser.add_argument("--mock", action="store_true", help="skip Jina/Groq; use deterministic fake embeddings + mock pipeline")
    parser.add_argument("--traffic", default=str(HERE / "data" / "traffic_replay.json"))
    parser.add_argument("--cache-dir", default=str(HERE / ".cache_run"))
    parser.add_argument("--trace-log", default=str(HERE / "traces.jsonl"))
    args = parser.parse_args()

    # Wipe the cache so the run is reproducible.
    import shutil
    if Path(args.cache_dir).exists():
        shutil.rmtree(args.cache_dir)

    cache = SemanticCache(args.cache_dir, threshold=args.threshold)

    if args.mock:
        embed_fn = _fake_embed
        run_fn = _fake_pipeline_run
    else:
        from pipeline import embed_query, run as real_run
        embed_fn = embed_query
        run_fn = lambda q: real_run(q, "baseline")  # noqa: E731

    ref_embeddings = _build_reference_embeddings(args.mock)
    drift = DriftDetector(
        ref_embeddings, threshold=args.drift_threshold, window_size=50, warmup=20,
    )

    logger = TraceLogger(args.trace_log)
    wrapped = instrument_pipeline(logger, run_fn, cache=cache, drift_detector=drift, embed_fn=embed_fn)

    stream = load_traffic(args.traffic)[: args.limit]

    print(f"=== lesson 10 — production ops replay ===")
    print(f"threshold={args.threshold}  drift_threshold={args.drift_threshold}  mock={args.mock}  N={len(stream)}")
    print(f"trace log -> {args.trace_log}")
    print()

    def on_batch(snap):
        marker = "ALERT" if snap["alerting"] else " ok  "
        print(f"  [batch {snap['batch']:>2}] divergence={snap['divergence']:.4f}  {marker}")

    metrics = replay(stream, wrapped, cache, logger, drift, batch_size=10, on_batch=on_batch)
    logger.close()

    cache_stats = cache.stats()
    drift_snap = drift.snapshot()

    print()
    print("=== metrics ===")
    rows = [
        ("total queries",      metrics.total_queries),
        ("cache hits",         metrics.cache_hits),
        ("cache misses",       metrics.cache_misses),
        ("hit rate",           f"{metrics.hit_rate:.2%}"),
        ("mean cached lat",    f"{metrics.mean_latency_cached * 1000:.1f} ms"),
        ("mean uncached lat",  f"{metrics.mean_latency_uncached * 1000:.1f} ms"),
        ("drift divergence",   f"{drift_snap['divergence']:.4f}"),
        ("drift alerting now", drift_snap["alerting"]),
        ("alerts fired",       len(metrics.drift_alerts)),
        ("est. cost (USD)",    f"${metrics.cost_estimate_usd:.4f}"),
        ("per-kind counts",    metrics.per_kind_counts),
        ("cache entries",      cache_stats["entries"]),
    ]
    width = max(len(k) for k, _ in rows)
    for k, v in rows:
        print(f"  {k.ljust(width)}  {v}")


if __name__ == "__main__":
    main()
