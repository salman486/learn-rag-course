"""Three-way retrieval eval: dense vs bm25 vs hybrid.

Runs the 12-question eval_set.json through each retriever and prints a
comparison table with recall@5, precision@5, MRR, and chunk_hit@5.

Also prints a per-query breakdown for the three hard queries that dense
retrieval missed in lesson 4:
    - "which recipes serve four people?"              (multi-recipe)
    - "which recipe traditionally uses a raw egg yolk?"  (distractor-prone)
    - "how long should the noodle soup base simmer?"  (heavy paraphrase)

So you can see, per query, which retriever wins.

Usage:
    python eval.py                         # run all three, print comparison
    python eval.py --retriever hybrid      # run just one
"""

import argparse
import json
from pathlib import Path

from main import (
    _get_bm25_index,
    _get_collection,
    search_bm25,
    search_dense,
    search_hybrid,
)

EVAL_PATH = Path(__file__).parent / "eval_set.json"

# Queries that dense retrieval missed in lesson 4 — we highlight these in
# the per-query breakdown so the dense-vs-hybrid comparison is obvious.
LESSON_4_FAILURES = {
    "which recipes serve four people?",
    "which recipe traditionally uses a raw egg yolk?",
    "how long should the noodle soup base simmer?",
}


def load_eval_set(path=None) -> list[dict]:
    if path is None:
        path = EVAL_PATH
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _recipe_id_from_chunk_id(chunk_id: str) -> str:
    # Chunk ids look like "miso-ramen::003".
    return chunk_id.split("::", 1)[0]


def _chunk_text_lookup() -> dict:
    """Map chunk_id -> document text (for chunk_hit keyword scoring)."""
    collection = _get_collection()
    data = collection.get()
    return dict(zip(data["ids"], data["documents"]))


def _first_rank_of_expected(retrieved_recipe_ids, expected_set):
    for i, rid in enumerate(retrieved_recipe_ids, start=1):
        if rid in expected_set:
            return i
    return None


def evaluate_one(search_fn, eval_set, chunk_texts, k=5) -> dict:
    """Run the given retriever over every eval query; collect per-query metrics."""
    per_question = []
    recall_sum = 0.0
    precision_sum = 0.0
    mrr_sum = 0.0
    chunk_hit_sum = 0
    chunk_hit_denom = 0
    scored = 0

    for q in eval_set:
        query = q["query"]
        expected = list(q.get("expected_recipe_ids", []))
        keyword = q.get("expected_keyword")

        hits = search_fn(query, top_k=k)  # list of (chunk_id, score)
        retrieved_chunk_ids = [cid for cid, _ in hits]
        retrieved_recipe_ids = [_recipe_id_from_chunk_id(cid) for cid in retrieved_chunk_ids]

        entry = {
            "query": query,
            "expected": expected,
            "retrieved_recipe_ids": retrieved_recipe_ids,
            "retrieved_chunk_ids": retrieved_chunk_ids,
            "difficulty": q.get("difficulty", ""),
            "keyword": keyword,
        }

        if not expected:
            entry.update({"recall": None, "precision": None, "mrr": None,
                          "chunk_hit": None, "abstention": True})
            per_question.append(entry)
            continue

        expected_set = set(expected)
        overlap = expected_set & set(retrieved_recipe_ids)
        recall = len(overlap) / len(expected_set)
        relevant_in_topk = sum(1 for rid in retrieved_recipe_ids if rid in expected_set)
        precision = relevant_in_topk / len(retrieved_recipe_ids) if retrieved_recipe_ids else 0.0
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

        entry.update({
            "recall": recall,
            "precision": precision,
            "mrr": mrr,
            "chunk_hit": chunk_hit,
            "abstention": False,
            "first_rank": first_rank,
        })
        per_question.append(entry)

        recall_sum += recall
        precision_sum += precision
        mrr_sum += mrr
        scored += 1

    agg = {
        "recall_at_k": recall_sum / scored if scored else 0.0,
        "precision_at_k": precision_sum / scored if scored else 0.0,
        "mrr": mrr_sum / scored if scored else 0.0,
        "chunk_hit_at_k": (chunk_hit_sum / chunk_hit_denom) if chunk_hit_denom else None,
        "scored_questions": scored,
    }
    return {"per_question": per_question, "aggregate": agg}


def _fmt_row(label, agg):
    chunk_hit = "  N/A " if agg["chunk_hit_at_k"] is None else f"{agg['chunk_hit_at_k']:.3f}"
    return (
        f"  {label:<8}"
        f"  recall={agg['recall_at_k']:.3f}"
        f"  prec={agg['precision_at_k']:.3f}"
        f"  mrr={agg['mrr']:.3f}"
        f"  chunk_hit={chunk_hit}"
    )


def _print_lesson4_failure_breakdown(results_by_retriever):
    """For each lesson-4 failure query, show dense vs bm25 vs hybrid side by side."""
    print()
    print("Lesson-4 failure queries — dense vs bm25 vs hybrid")
    print("=" * 90)

    # Build a lookup: query -> {retriever: entry}
    per_query = {}
    for retriever_name, result in results_by_retriever.items():
        for entry in result["per_question"]:
            per_query.setdefault(entry["query"], {})[retriever_name] = entry

    for query in LESSON_4_FAILURES:
        if query not in per_query:
            continue
        print(f"\nQ: {query}")
        entries = per_query[query]
        expected = entries["dense"]["expected"]
        print(f"   expected recipes: {expected}")
        for retriever in ("dense", "bm25", "hybrid"):
            e = entries[retriever]
            if e.get("abstention"):
                continue
            status = "OK  " if (e["mrr"] or 0) > 0 else "MISS"
            print(
                f"   [{retriever:<6}] {status} "
                f"mrr={e['mrr']:.2f} recall={e['recall']:.2f} "
                f"prec={e['precision']:.2f} "
                f"top: {e['retrieved_recipe_ids']}"
            )


def main():
    parser = argparse.ArgumentParser(description="Compare dense/bm25/hybrid retrieval.")
    parser.add_argument("--k", type=int, default=5, help="Top-k per query.")
    parser.add_argument(
        "--retriever",
        choices=["dense", "bm25", "hybrid", "all"],
        default="all",
        help="Which retriever to run (default: all three and print comparison).",
    )
    args = parser.parse_args()

    eval_set = load_eval_set()
    # Force lazy-singleton builds once so we can reuse chunk text lookup.
    _get_bm25_index()
    chunk_texts = _chunk_text_lookup()

    retrievers = {
        "dense": search_dense,
        "bm25": search_bm25,
        "hybrid": search_hybrid,
    }

    selected = list(retrievers.keys()) if args.retriever == "all" else [args.retriever]

    results = {}
    for name in selected:
        print(f"[eval] running {name}...")
        results[name] = evaluate_one(retrievers[name], eval_set, chunk_texts, k=args.k)

    print()
    print(f"Aggregate over {results[selected[0]]['aggregate']['scored_questions']} scored questions (k={args.k})")
    print("=" * 90)
    for name in selected:
        print(_fmt_row(name, results[name]["aggregate"]))

    if len(selected) > 1:
        _print_lesson4_failure_breakdown(results)


if __name__ == "__main__":
    main()
