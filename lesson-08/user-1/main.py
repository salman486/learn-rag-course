"""Lesson 8 user-1 CLI — pick a pipeline, run a query, print top-k.

Examples:
    python3 main.py --mode baseline   --query "open enterprise webhook issue"
    python3 main.py --mode contextual --query "starter user can't install on macOS"
"""

from __future__ import annotations

import argparse
import time

from retrieval import (
    BASELINE_COLLECTION,
    BASELINE_PATH,
    CONTEXTUAL_COLLECTION,
    CONTEXTUAL_PATH,
    build_bm25_from_collection,
    build_id_index,
    get_or_create_collection,
    hits_to_chunks,
    index_baseline,
    load_tickets,
    search_hybrid_rerank,
)


def _build_pipeline(mode: str, tickets: list[dict]):
    if mode == "baseline":
        collection = index_baseline(tickets)
    elif mode == "contextual":
        try:
            from contextual import index_contextual
            collection = index_contextual(tickets)
        except NotImplementedError as exc:
            raise SystemExit(
                f"\n[!] contextual mode not yet implemented: {exc}\n"
                f"[!] Implement the TODOs in contextual.py and re-run.\n"
            )
    else:
        raise ValueError(f"unknown mode: {mode}")
    bm25 = build_bm25_from_collection(collection)
    return collection, bm25


def main():
    parser = argparse.ArgumentParser(description="Lesson 8 user-1 CLI.")
    parser.add_argument("--query", required=True, help="What to search for.")
    parser.add_argument(
        "--mode",
        choices=("baseline", "contextual"),
        required=True,
        help="Which pipeline to run.",
    )
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    print(f"[setup] loading tickets + building {args.mode} index (idempotent)...")
    tickets = load_tickets()
    id_index = build_id_index(tickets)
    t0 = time.perf_counter()
    collection, bm25 = _build_pipeline(args.mode, tickets)
    print(f"[setup] ready in {time.perf_counter() - t0:.1f}s ({collection.count()} docs)")

    print(f"\nQuery: {args.query!r}")
    print(f"Mode:  {args.mode}")
    print("=" * 90)

    t0 = time.perf_counter()
    hits = search_hybrid_rerank(collection, bm25, args.query, k=args.top_k)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    chunks = hits_to_chunks(hits, id_index)
    print(f"\nTop {len(chunks)} hits (rerank scores):")
    for i, ch in enumerate(chunks, start=1):
        print(f"  {i}. {ch.short()}")
        body_preview = ch.text[:160].replace("\n", " ")
        print(f"     {body_preview}...")
    print(f"\nLatency: {elapsed_ms:.1f} ms")


if __name__ == "__main__":
    main()
