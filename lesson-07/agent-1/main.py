"""Lesson 7 CLI — pick a strategy, run a query, print top-k.

Examples:
    python main.py --query "which baked recipe does NOT use any garlic at all?" --strategy passthrough
    python main.py --query "which baked recipe does NOT use any garlic at all?" --strategy hyde
    python main.py --query "which recipe has the longest single hands-off cooking step?" --strategy decomposition
    python main.py --query "best dish for date night?" --strategy auto
"""

import argparse
import time

from query_understanding import (
    VALID_STRATEGIES,
    route,
    run_with_strategy,
)
from retrieval import _get_bm25_index, _get_chunk_lookup


def _format_subqueries(sub_queries: list[str]) -> str:
    return "\n".join(f"    - {sq}" for sq in sub_queries)


def main():
    parser = argparse.ArgumentParser(description="Query understanding demo.")
    parser.add_argument("--query", required=True, help="The question to retrieve for.")
    parser.add_argument(
        "--strategy",
        choices=[*VALID_STRATEGIES, "auto"],
        default="auto",
        help="Which rewrite strategy (default: auto = route via LLM).",
    )
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    print("[setup] warming chroma + bm25...")
    _get_bm25_index()
    chunk_lookup = _get_chunk_lookup()

    chosen = args.strategy
    if chosen == "auto":
        print("[auto] routing query...")
        chosen = route(args.query)
        print(f"[auto] router picked: {chosen}")

    print(f"\nQuery:    {args.query!r}")
    print(f"Strategy: {chosen}")
    print("=" * 90)

    t0 = time.perf_counter()
    hits, rewrite = run_with_strategy(args.query, chosen, top_k=args.top_k)
    elapsed_ms = (time.perf_counter() - t0) * 1000

    print(f"\nRewrite reasoning: {rewrite.reasoning}")
    print(f"Rewrite latency:   {rewrite.elapsed_ms:.1f} ms")

    if rewrite.strategy == "hyde":
        hyp = rewrite.extra.get("hypothetical_doc", "")
        preview = hyp if len(hyp) <= 280 else hyp[:280] + "..."
        print(f"\nHypothetical doc (embedded as passage):\n    {preview}")
    elif rewrite.strategy in ("multi_query", "decomposition"):
        print(f"\nSub-queries ({len(rewrite.sub_queries)}):")
        print(_format_subqueries(rewrite.sub_queries))

    print("\nTop results:")
    for i, (cid, score) in enumerate(hits, start=1):
        chunk = chunk_lookup.get(cid)
        source = chunk.source if chunk else "?"
        snippet = chunk.text[:100].replace("\n", " ") if chunk else ""
        print(f"  {i}. [{source}] {cid}  score={score:.4f}")
        print(f"     {snippet!r}")

    print(f"\nTotal latency (rewrite + retrieve): {elapsed_ms:.1f} ms")


if __name__ == "__main__":
    main()
