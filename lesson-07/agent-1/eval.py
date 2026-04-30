"""Lesson 7 eval — five strategies side by side on the lesson 6 hard set.

Strategies: passthrough, hyde, multi_query, decomposition, auto.
Metrics:    recall@5, MRR, chunk_hit@5 (keyword substring in any retrieved chunk).

Output:
    - aggregate table to stdout
    - per-question side-by-side breakdown (the recovery story)
    - eval_output.json with full details for the tour to reference
"""

import argparse
import json
import time
from pathlib import Path

from query_understanding import VALID_STRATEGIES, route, run_with_strategy
from retrieval import _get_bm25_index, _get_chunk_lookup


HERE = Path(__file__).parent
EVAL_HARD_PATH = HERE / "eval_hard.json"
OUTPUT_PATH = HERE / "eval_output.json"


def _recipe_id_from_chunk_id(chunk_id: str) -> str:
    return chunk_id.split("::", 1)[0]


def _expected_recipe_ids(q: dict) -> list[str]:
    expected_doc = q.get("expected_doc")
    if expected_doc == "multi":
        return [d.removesuffix(".md") for d in q.get("expected_docs_any", [])]
    if expected_doc:
        return [expected_doc.removesuffix(".md")]
    return []


def _first_rank_of_expected(retrieved_recipe_ids, expected_set):
    for i, rid in enumerate(retrieved_recipe_ids, start=1):
        if rid in expected_set:
            return i
    return None


def evaluate_strategy(
    strategy: str, eval_set: list[dict], chunk_texts: dict[str, str], k: int = 5,
) -> dict:
    per_question = []
    recall_sum = 0.0
    mrr_sum = 0.0
    chunk_hit_sum = 0
    chunk_hit_denom = 0
    latency_sum = 0.0

    for q in eval_set:
        query = q.get("question") or q.get("query")
        expected = _expected_recipe_ids(q)
        keyword = q.get("expected_keyword")

        t0 = time.perf_counter()
        if strategy == "auto":
            chosen = route(query)
            hits, rewrite = run_with_strategy(query, chosen, top_k=k)
        else:
            chosen = strategy
            hits, rewrite = run_with_strategy(query, strategy, top_k=k)
        elapsed_ms = (time.perf_counter() - t0) * 1000

        retrieved_chunk_ids = [cid for cid, _ in hits]
        retrieved_recipe_ids = [_recipe_id_from_chunk_id(cid) for cid in retrieved_chunk_ids]

        expected_set = set(expected)
        overlap = expected_set & set(retrieved_recipe_ids)
        recall = len(overlap) / len(expected_set) if expected_set else 0.0
        first_rank = _first_rank_of_expected(retrieved_recipe_ids, expected_set)
        mrr = (1.0 / first_rank) if first_rank else 0.0

        chunk_hit = None
        if keyword:
            chunk_hit = any(
                keyword.lower() in chunk_texts.get(cid, "").lower()
                for cid in retrieved_chunk_ids
            )
            chunk_hit_sum += int(chunk_hit)
            chunk_hit_denom += 1

        per_question.append({
            "query": query,
            "expected": expected,
            "expected_keyword": keyword,
            "chosen_strategy": chosen,
            "sub_queries": rewrite.sub_queries,
            "rewrite_reasoning": rewrite.reasoning,
            "rewrite_elapsed_ms": rewrite.elapsed_ms,
            "hypothetical_doc": rewrite.extra.get("hypothetical_doc"),
            "retrieved_recipe_ids": retrieved_recipe_ids,
            "retrieved_chunk_ids": retrieved_chunk_ids,
            "first_rank": first_rank,
            "recall": recall,
            "mrr": mrr,
            "chunk_hit": chunk_hit,
            "total_latency_ms": elapsed_ms,
        })

        recall_sum += recall
        mrr_sum += mrr
        latency_sum += elapsed_ms

    n = len(eval_set)
    aggregate = {
        "recall_at_k": recall_sum / n if n else 0.0,
        "mrr": mrr_sum / n if n else 0.0,
        "chunk_hit_at_k": (chunk_hit_sum / chunk_hit_denom) if chunk_hit_denom else None,
        "mean_latency_ms": latency_sum / n if n else 0.0,
        "n_questions": n,
    }
    return {"per_question": per_question, "aggregate": aggregate}


def _print_aggregate_table(results: dict, strategies: list[str]):
    print()
    print("Aggregate (k=5)")
    print("=" * 90)
    print(f"  {'strategy':<14}  {'recall':>7}  {'mrr':>7}  {'chunk_hit':>10}  {'mean_lat_ms':>12}")
    print("  " + "-" * 60)
    for s in strategies:
        agg = results[s]["aggregate"]
        ch = "  N/A " if agg["chunk_hit_at_k"] is None else f"{agg['chunk_hit_at_k']:.3f}"
        print(
            f"  {s:<14}  {agg['recall_at_k']:>7.3f}  {agg['mrr']:>7.3f}  {ch:>10}  "
            f"{agg['mean_latency_ms']:>12.1f}"
        )


def _per_query_recovery(results: dict, strategies: list[str], eval_set: list[dict]):
    print()
    print("Per-question breakdown (the recovery story)")
    print("=" * 90)
    by_query = {}
    for s in strategies:
        for entry in results[s]["per_question"]:
            by_query.setdefault(entry["query"], {})[s] = entry

    for q in eval_set:
        query = q.get("question") or q.get("query")
        expected_doc = q.get("expected_doc", "?")
        print(f"\nQuestion: {query}")
        print(f"  Expected: {expected_doc}")

        # Find best non-auto MRR for the FIXED tag.
        non_auto = [s for s in strategies if s != "auto"]
        best_mrr = max(
            (by_query[query][s]["mrr"] for s in non_auto if s in by_query[query]),
            default=0.0,
        )

        for s in strategies:
            entry = by_query.get(query, {}).get(s)
            if entry is None:
                continue
            top_doc = (
                entry["retrieved_recipe_ids"][0] + ".md"
                if entry["retrieved_recipe_ids"] else "-"
            )
            mrr = entry["mrr"]
            tag = ""
            if s != "auto" and mrr >= best_mrr and best_mrr > 0:
                tag = "  <- best"
            label = s
            if s == "auto":
                label = f"auto ({entry['chosen_strategy']})"
            print(f"  {label:<26}  MRR={mrr:.3f}  doc_at_1={top_doc}{tag}")


def main():
    parser = argparse.ArgumentParser(description="Side-by-side query-understanding eval.")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument(
        "--strategies",
        nargs="+",
        default=["passthrough", "hyde", "multi_query", "decomposition", "auto"],
        help="Subset of strategies to run.",
    )
    args = parser.parse_args()

    print(f"[eval] dataset: {EVAL_HARD_PATH.name}")
    eval_set = json.loads(EVAL_HARD_PATH.read_text(encoding="utf-8"))

    _get_bm25_index()
    chunk_lookup = _get_chunk_lookup()
    chunk_texts = {cid: c.text for cid, c in chunk_lookup.items()}

    strategies = args.strategies
    results = {}
    for s in strategies:
        print(f"[eval] running {s}...")
        results[s] = evaluate_strategy(s, eval_set, chunk_texts, k=args.k)

    _print_aggregate_table(results, strategies)
    _per_query_recovery(results, strategies, eval_set)

    OUTPUT_PATH.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    print(f"\n[eval] wrote {OUTPUT_PATH.name}")


if __name__ == "__main__":
    main()
