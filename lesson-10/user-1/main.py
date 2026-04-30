"""CLI — drive the 200-query replay through cache + observe + the lesson-09 pipeline.

Run:
    python main.py [--threshold 0.93] [--limit 200] [--mock] [--measure-false-positives]

`--mock` does TWO things:
  1. Skips Jina/Groq (deterministic fake embeddings + templated answer).
  2. Bypasses the user-implemented cache + observe (uses no-op shims) so you
     can smoke-test orchestration BEFORE you've implemented `cache.py` /
     `observe.py`. Once the stubs are filled in, drop --mock and the real
     cache + tracer get used.

`--measure-false-positives` re-runs the cached-response samples through the
RAGAS-style claim_overlap eval. Use this for the postmortem to pick a
threshold that meets BOTH targets (>=25% hit rate, <1% wrong-answer rate).
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from datetime import date
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))


def _fake_embed(text: str, dim: int = 256) -> list[float]:
    """Deterministic hash-based embedding — used in --mock mode and tests."""
    import numpy as np  # local import keeps the module load cheap
    digest = hashlib.sha256(text.encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))
    v = rng.standard_normal(dim)
    v /= float(np.linalg.norm(v)) or 1.0
    return v.tolist()


def _fake_pipeline_run(query: str) -> dict:
    """Mock pipeline — returns a templated answer with no LLM call."""
    return {
        "answer": f"[mock] support answer for: {query}",
        "chunk_ids": ["mock_ticket_1", "mock_ticket_2"],
        "contexts": [f"mock context body matching: {query}"],
        "latency_s": 0.005,
    }


class _NullCache:
    """No-op cache — used by --mock so the orchestration runs with stubs.

    Every lookup misses; insert is a no-op. Lets you smoke-test traffic.replay
    BEFORE implementing cache.py.
    """

    def __init__(self, threshold: float):
        self.threshold = threshold
        self._hit_count = 0
        self._miss_count = 0

    def lookup(self, query, query_embedding):
        self._miss_count += 1
        return None

    def insert(self, query, query_embedding, answer, chunk_ids):
        return "noop"

    def stats(self):
        return {"entries": 0, "hits": self._hit_count, "misses": self._miss_count, "hit_rate": 0.0}


def _print_metrics(metrics, cache_stats: dict, threshold: float, hit_target: float) -> None:
    rows = [
        ("threshold",          threshold),
        ("total queries",      metrics.total_queries),
        ("cache hits",         metrics.cache_hits),
        ("cache misses",       metrics.cache_misses),
        ("hit rate",           f"{metrics.hit_rate:.2%}"),
        ("hit-rate target",    f">= {hit_target:.0%}"),
        ("hit-rate target met", metrics.hit_rate >= hit_target),
        ("mean cached lat",    f"{metrics.mean_latency_cached * 1000:.1f} ms"),
        ("mean uncached lat",  f"{metrics.mean_latency_uncached * 1000:.1f} ms"),
        ("per-kind counts",    metrics.per_kind_counts),
        ("per-kind hit rate",  metrics.per_kind_hit_rate()),
        ("cached samples",     len(metrics.cached_response_samples)),
        ("cache entries",      cache_stats.get("entries", "n/a")),
        ("est. cost (USD)",    f"${metrics.cost_estimate_usd:.4f}"),
    ]
    width = max(len(k) for k, _ in rows)
    print()
    print("=== replay metrics ===")
    for k, v in rows:
        print(f"  {k.ljust(width)}  {v}")


def main():
    import argparse  # argparse stays INSIDE main(): no module-level side effects.

    parser = argparse.ArgumentParser(description="Lesson 10 user-1 — production replay.")
    parser.add_argument("--threshold", type=float, default=0.93,
                        help="semantic cache cosine similarity threshold")
    parser.add_argument("--hit-target", type=float, default=0.25,
                        help="target hit rate to claim the cache works")
    parser.add_argument("--limit", type=int, default=200,
                        help="how many traffic entries to replay")
    parser.add_argument("--mock", action="store_true",
                        help="skip Jina/Groq; use deterministic fake embeddings + mock pipeline")
    parser.add_argument("--measure-false-positives", action="store_true",
                        help="run a cache-aware faithfulness pass on the cached samples")
    parser.add_argument("--traffic", default=str(HERE / "data" / "traffic_replay_200.json"))
    parser.add_argument("--golden", default=str(HERE / "data" / "golden_set_5.json"))
    parser.add_argument("--cache-dir", default=str(HERE / ".cache_run"))
    parser.add_argument("--trace-log", default=str(HERE / "traces.jsonl"))
    parser.add_argument("--evals-dir", default=str(HERE / "evals"))
    args = parser.parse_args()

    # Reset the cache so each run is reproducible.
    if Path(args.cache_dir).exists():
        shutil.rmtree(args.cache_dir)

    # Resolve embedding + pipeline functions.
    if args.mock:
        embed_fn = _fake_embed
        run_fn = _fake_pipeline_run
    else:
        from pipeline import embed_query, has_keys, run as real_run
        if not has_keys():
            print("[warn] JINA_API_KEY / GROQ_API_KEY not set — falling back to --mock.")
            embed_fn = _fake_embed
            run_fn = _fake_pipeline_run
        else:
            embed_fn = embed_query
            run_fn = lambda q: real_run(q, "baseline")  # noqa: E731

    from traffic import load_traffic, replay

    # Cache + tracer. Both are *user* stubs at first. In --mock mode we use
    # no-op shims so you can verify orchestration before implementing them.
    if args.mock:
        cache = _NullCache(args.threshold)
        logger = None
    else:
        from cache import SemanticCache
        from observe import TraceLogger
        cache = SemanticCache(args.cache_dir, threshold=args.threshold)
        try:
            logger = TraceLogger(args.trace_log)
        except NotImplementedError:
            logger = None

    stream = load_traffic(args.traffic)[: args.limit]

    print(f"=== lesson 10 user-1 — production ops replay ===")
    print(f"  threshold={args.threshold}  mock={args.mock}  N={len(stream)}")
    print(f"  trace log -> {args.trace_log}")

    def on_batch(snap):
        print(f"  [batch {snap['batch']:>2}] {snap['hits_so_far']}/{snap['total_so_far']} hits"
              f"  hit_rate={snap['hit_rate_so_far']:.2%}")

    metrics = replay(
        stream,
        run_fn,
        cache,
        trace_logger=logger,
        embed_fn=embed_fn,
        batch_size=20,
        on_batch=on_batch,
    )
    if logger is not None:
        try:
            logger.close()
        except NotImplementedError:
            pass

    try:
        cache_stats = cache.stats()
    except NotImplementedError:
        cache_stats = {}
    _print_metrics(metrics, cache_stats, args.threshold, args.hit_target)

    # Persist the run.
    Path(args.evals_dir).mkdir(parents=True, exist_ok=True)
    out_path = Path(args.evals_dir) / f"{date.today().isoformat()}_replay.json"
    out_path.write_text(json.dumps({
        "threshold": args.threshold,
        "limit": args.limit,
        "mock": args.mock,
        "metrics": metrics.as_dict(),
        "cached_samples": metrics.cached_response_samples,
    }, indent=2))
    print(f"\nwrote {out_path}")

    # Optional: cache-aware false-positive pass.
    if args.measure_false_positives and metrics.cached_response_samples:
        from ci_eval import run_gate
        print("\n=== cache-aware faithfulness pass ===")
        res = run_gate(
            golden_path=args.golden,
            evals_dir=args.evals_dir,
            pipeline_run_fn=run_fn,
            cache_aware_samples=metrics.cached_response_samples,
        )
        print(json.dumps({
            "passed": res.passed,
            "aggregate": round(res.aggregate, 4),
            "reason": res.reason,
            "cache_aware": res.cache_aware,
        }, indent=2))


if __name__ == "__main__":
    main()
