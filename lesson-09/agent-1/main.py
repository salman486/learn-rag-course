"""Lesson 9 CLI — single-query inspection across the three configs.

Examples:
    python main.py --config baseline --query "how long do I bake the lasagna"
    python main.py --config llm_rerank --query "which baked recipe does NOT use garlic?"
    python main.py --config contextual_llm_rerank --query "..."
"""

from __future__ import annotations

import argparse
import time

from pipeline import VALID_CONFIGS, run_full_pipeline


def main():
    parser = argparse.ArgumentParser(description="Lesson 9 — pick a pipeline config, run a query.")
    parser.add_argument("--query", required=True)
    parser.add_argument("--config", choices=VALID_CONFIGS, required=True)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    print(f"[setup] config={args.config}")
    t0 = time.perf_counter()
    result = run_full_pipeline(args.query, args.config, top_k=args.top_k)
    total_s = time.perf_counter() - t0

    print(f"\nQuery:  {args.query!r}")
    print(f"Config: {args.config}")
    print("=" * 90)

    print(f"\nTop {len(result.chunk_ids)} retrieved chunks:")
    for i, (cid, text) in enumerate(zip(result.chunk_ids, result.contexts), start=1):
        snippet = (text[:140] + "...") if len(text) > 140 else text
        snippet = snippet.replace("\n", " ")
        print(f"  {i}. {cid}")
        print(f"     {snippet!r}")

    print(f"\nAnswer:\n  {result.answer}")
    print(f"\nRetrieval latency: {result.latency_s * 1000:.0f} ms")
    print(f"Total latency (incl. answer gen): {total_s:.1f} s")


if __name__ == "__main__":
    main()
