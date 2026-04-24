"""Eval for the cooking-assistant RAG.

Metrics:
    - recall@k        — of the expected recipe_ids, what fraction showed up in top-k?
    - hit@k           — did ANY expected recipe appear in top-k (0/1)?
    - precision@k     — of the k retrieved chunks, what fraction were from expected recipes?
    - chunk_hit@k     — (only for questions with expected_keyword): did the keyword
                        appear in the TEXT of any retrieved chunk? A stricter
                        doc-level proxy for "did the right chunk get retrieved?"
    - MRR             — mean reciprocal rank of the first expected recipe in top-k.

Abstention probes (expected_recipe_ids == []) are flagged separately and not
counted in the aggregate averages.
"""

import argparse
import json
import sys
from pathlib import Path

from main import (
    get_or_create_collection,
    ingest,
    load_recipes,
    retrieve,
)

EVAL_PATH = Path(__file__).parent / "eval_set.json"
RECIPES_DIR = Path(__file__).parent / "data" / "recipes"


def load_eval_set(path: str = None) -> list[dict]:
    """Load the golden-set JSON file."""
    if path is None:
        path = EVAL_PATH
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _first_rank_of_expected(retrieved_ids: list, expected: set) -> int | None:
    """Return 1-indexed rank of the first retrieved id that is in `expected`, or None."""
    for i, rid in enumerate(retrieved_ids, start=1):
        if rid in expected:
            return i
    return None


def evaluate(collection, eval_set: list[dict], k: int = 5) -> dict:
    """Run retrieval for each question and compute per-question + aggregate metrics."""
    per_question = []
    abstention_cases = []
    recall_sum = 0.0
    hit_sum = 0
    precision_sum = 0.0
    mrr_sum = 0.0
    chunk_hit_sum = 0
    chunk_hit_denom = 0
    scored = 0

    for q in eval_set:
        query = q["query"]
        expected = list(q.get("expected_recipe_ids", []))
        keyword = q.get("expected_keyword")
        hits = retrieve(collection, query, k=k)
        retrieved_ids = [h["recipe_id"] for h in hits]

        if not expected:
            entry = {
                "query": query,
                "expected": [],
                "retrieved_top_recipe_ids": retrieved_ids,
                "recall": None,
                "hit": None,
                "precision": None,
                "mrr": None,
                "chunk_hit": None,
                "abstention": True,
                "difficulty": q.get("difficulty", ""),
            }
            per_question.append(entry)
            abstention_cases.append(entry)
            continue

        expected_set = set(expected)
        retrieved_set = set(retrieved_ids)
        overlap = expected_set & retrieved_set
        recall = len(overlap) / len(expected_set)
        hit = 1 if overlap else 0

        # Precision@k: what fraction of the k retrieved chunks are from expected recipes.
        relevant_in_topk = sum(1 for rid in retrieved_ids if rid in expected_set)
        precision = relevant_in_topk / len(retrieved_ids) if retrieved_ids else 0.0

        # MRR: reciprocal rank of the FIRST retrieved expected recipe.
        first_rank = _first_rank_of_expected(retrieved_ids, expected_set)
        reciprocal_rank = (1.0 / first_rank) if first_rank else 0.0

        # Chunk-level keyword hit: stricter — did the keyword appear in any chunk text?
        chunk_hit = None
        if keyword:
            chunk_hit = any(keyword.lower() in h["text"].lower() for h in hits)
            chunk_hit_sum += int(chunk_hit)
            chunk_hit_denom += 1

        per_question.append({
            "query": query,
            "expected": expected,
            "retrieved_top_recipe_ids": retrieved_ids,
            "recall": recall,
            "hit": hit,
            "precision": precision,
            "mrr": reciprocal_rank,
            "chunk_hit": chunk_hit,
            "abstention": False,
            "difficulty": q.get("difficulty", ""),
            "keyword": keyword,
            "first_rank": first_rank,
        })
        recall_sum += recall
        hit_sum += hit
        precision_sum += precision
        mrr_sum += reciprocal_rank
        scored += 1

    aggregate = {
        "recall_at_k": (recall_sum / scored) if scored else 0.0,
        "hit_at_k": (hit_sum / scored) if scored else 0.0,
        "precision_at_k": (precision_sum / scored) if scored else 0.0,
        "mrr": (mrr_sum / scored) if scored else 0.0,
        "chunk_hit_at_k": (chunk_hit_sum / chunk_hit_denom) if chunk_hit_denom else None,
        "chunk_hit_denom": chunk_hit_denom,
        "scored_questions": scored,
        "abstention_cases": len(abstention_cases),
    }

    return {
        "per_question": per_question,
        "aggregate": aggregate,
        "abstention_cases": abstention_cases,
    }


def main():
    parser = argparse.ArgumentParser(description="Recall@k eval for cooking-assistant RAG.")
    parser.add_argument("--k", type=int, default=5, help="Top-k to retrieve per question.")
    args = parser.parse_args()

    eval_set = load_eval_set()
    collection = get_or_create_collection()
    added = ingest(collection, load_recipes(str(RECIPES_DIR)))
    if added:
        print(f"[ingest] added {added} chunks\n")

    results = evaluate(collection, eval_set, k=args.k)
    per_q = results["per_question"]
    agg = results["aggregate"]
    abst = results["abstention_cases"]
    k = args.k

    print(f"Per-question results (k={k}):")
    print("=" * 88)
    for r in per_q:
        if r.get("abstention"):
            print(f"  [abstain] {r['query']}")
            print(f"            top recipes: {r.get('retrieved_top_recipe_ids', [])}")
            continue

        mark = "OK  " if r["hit"] else "MISS"
        diff = r.get("difficulty", "")
        kw_flag = ""
        if r.get("keyword") is not None:
            kw_flag = " ✓kw" if r["chunk_hit"] else " ✗kw"

        print(
            f"  [{mark}] recall={r['recall']:.2f} "
            f"prec={r['precision']:.2f} "
            f"mrr={r['mrr']:.2f}{kw_flag}  "
            f"({diff})"
        )
        print(f"         Q: {r['query']}")
        print(f"         expected: {r['expected']}")
        print(f"         got:      {r['retrieved_top_recipe_ids']}")
        if r.get("keyword") is not None:
            status = "FOUND in a retrieved chunk" if r["chunk_hit"] else "NOT FOUND in any retrieved chunk"
            print(f"         keyword '{r['keyword']}': {status}")
        print()
    print("=" * 88)
    print(f"Aggregate over {agg['scored_questions']} scored questions:")
    print(f"  recall@{k}    = {agg['recall_at_k']:.3f}")
    print(f"  hit@{k}       = {agg['hit_at_k']:.3f}")
    print(f"  precision@{k} = {agg['precision_at_k']:.3f}")
    print(f"  MRR         = {agg['mrr']:.3f}")
    if agg["chunk_hit_at_k"] is not None:
        print(
            f"  chunk_hit@{k} = {agg['chunk_hit_at_k']:.3f}  "
            f"(over {agg['chunk_hit_denom']} questions with a specified keyword)"
        )
    if abst:
        print(f"  abstention probes: {len(abst)} (not counted in aggregates)")

    target = 0.70
    if agg["recall_at_k"] < target:
        print(f"\nNote: recall@{k} is below the {target:.2f} target. Inspect the MISSes above.")
        sys.exit(0)


if __name__ == "__main__":
    main()
