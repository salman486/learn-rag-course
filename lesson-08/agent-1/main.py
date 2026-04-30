"""Lesson 8 CLI — pick a chunking strategy, run a query, print top-k.

Examples:
    python main.py --strategy naive      --query "what is the Maillard reaction"
    python main.py --strategy contextual --query "at what temperature does this browning happen"
    python main.py --strategy parent     --query "why does mayonnaise break"
    python main.py --strategy late       --query "what holds the suspension together"
"""

from __future__ import annotations

import argparse
import time

from chunking_v2 import (
    STRATEGY_CONFIG,
    VALID_STRATEGIES,
    index_with_strategy,
    search_parent,
)
from retrieval import (
    build_bm25_index,
    get_or_create_collection,
    load_corpus,
    reciprocal_rank_fusion,
    search_bm25,
    search_dense,
)


def _run_strategy(strategy: str, query: str, top_k: int) -> list[tuple[str, str, float]]:
    """Returns [(id, snippet_text, score), ...] for printing.

    naive + contextual use hybrid (dense + BM25). parent uses dense only and
    returns large parents. late uses dense only — late-chunked vectors are
    the whole point; mixing in BM25 here would muddy the comparison.
    """
    cfg = STRATEGY_CONFIG[strategy]

    if strategy == "parent":
        rows = search_parent(query, top_k=top_k)
        return [(pid, text, score) for pid, text, score in rows]

    collection = index_with_strategy(strategy)
    dense_hits = search_dense(collection, query, top_k=top_k * 3)

    if strategy in ("naive", "contextual"):
        bm25 = build_bm25_index(collection)
        bm25_hits = search_bm25(bm25, query, top_k=top_k * 3)
        fused = reciprocal_rank_fusion(
            [[cid for cid, _ in dense_hits], [cid for cid, _ in bm25_hits]]
        )[:top_k]
    else:
        fused = dense_hits[:top_k]

    data = collection.get(ids=[cid for cid, _ in fused])
    text_by_id = {cid: doc for cid, doc in zip(data["ids"], data["documents"])}
    return [(cid, text_by_id.get(cid, ""), score) for cid, score in fused]


def main():
    parser = argparse.ArgumentParser(description="Lesson 8 chunking strategies CLI.")
    parser.add_argument("--query", required=True)
    parser.add_argument("--strategy", choices=VALID_STRATEGIES, required=True)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    print(f"[setup] building index for strategy={args.strategy}...")
    t_index = time.perf_counter()
    if args.strategy == "parent":
        index_with_strategy("parent", load_corpus())
    else:
        index_with_strategy(args.strategy, load_corpus())
    print(f"[setup] ready in {time.perf_counter() - t_index:.1f}s")

    print(f"\nQuery:    {args.query!r}")
    print(f"Strategy: {args.strategy}")
    print("=" * 90)

    t0 = time.perf_counter()
    rows = _run_strategy(args.strategy, args.query, top_k=args.top_k)
    elapsed_ms = (time.perf_counter() - t0) * 1000

    print(f"\nTop {len(rows)} hits:")
    for i, (rid, text, score) in enumerate(rows, start=1):
        snippet = (text[:140] + "...") if len(text) > 140 else text
        snippet = snippet.replace("\n", " ")
        print(f"  {i}. {rid}  score={score:.4f}")
        print(f"     {snippet!r}")
    print(f"\nRetrieval latency: {elapsed_ms:.1f} ms")


if __name__ == "__main__":
    main()
