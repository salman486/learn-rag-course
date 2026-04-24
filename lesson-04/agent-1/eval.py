import argparse
import json
import sys
from pathlib import Path

from main import (
    DOCS_DIR,
    get_or_create_collection,
    ingest,
    load_docs,
    retrieve,
)

EVAL_PATH = Path(__file__).parent / "eval_set.json"


def evaluate(collection, questions, k):
    per_question = []
    recall_total, recall_n = 0.0, 0
    hit_total, hit_n = 0, 0
    abstention_cases = []

    for q in questions:
        query = q["query"]
        expected = set(q["expected_doc_ids"])
        hits = retrieve(collection, query, k=k)
        retrieved_docs = [h["doc_id"] for h in hits]
        retrieved_set = set(retrieved_docs)

        if not expected:
            # Unanswerable / abstention probe: no ground-truth docs exist.
            abstention_cases.append({
                "query": query,
                "top_doc_ids": retrieved_docs,
            })
            per_question.append({
                "query": query,
                "expected": [],
                "retrieved_top_doc_ids": retrieved_docs,
                "recall": None,
                "hit": None,
                "note": "unanswerable (abstention probe) — not counted",
            })
            continue

        overlap = expected & retrieved_set
        recall = len(overlap) / len(expected)
        hit = 1 if overlap else 0

        recall_total += recall
        recall_n += 1
        hit_total += hit
        hit_n += 1

        per_question.append({
            "query": query,
            "expected": sorted(expected),
            "retrieved_top_doc_ids": retrieved_docs,
            "recall": recall,
            "hit": hit,
        })

    aggregate = {
        "recall_at_k": recall_total / recall_n if recall_n else 0.0,
        "hit_at_k":    hit_total / hit_n if hit_n else 0.0,
        "scored_questions": recall_n,
        "abstention_cases": len(abstention_cases),
    }
    return per_question, aggregate, abstention_cases


def main():
    parser = argparse.ArgumentParser(description="Recall@k eval for the Lesson 4 RAG.")
    parser.add_argument("--k", type=int, default=5, help="Top-k to retrieve per question.")
    args = parser.parse_args()

    questions = json.loads(EVAL_PATH.read_text(encoding="utf-8"))

    collection = get_or_create_collection()
    added = ingest(collection, load_docs(DOCS_DIR))
    if added:
        print(f"[ingest] added {added} chunks\n")

    per_q, agg, abst = evaluate(collection, questions, args.k)

    k = args.k
    print(f"Per-question results (k={k}):")
    print("-" * 72)
    for r in per_q:
        if r["recall"] is None:
            print(f"  [abstain] {r['query']}")
            print(f"            top docs: {r['retrieved_top_doc_ids']}")
            continue
        mark = "OK " if r["hit"] else "MISS"
        print(f"  [{mark}] recall={r['recall']:.2f}  {r['query']}")
        print(f"         expected: {r['expected']}")
        print(f"         got:      {r['retrieved_top_doc_ids']}")
    print("-" * 72)
    print(f"Aggregate over {agg['scored_questions']} scored questions:")
    print(f"  recall@{k} = {agg['recall_at_k']:.3f}")
    print(f"  hit@{k}    = {agg['hit_at_k']:.3f}")
    if abst:
        print(f"  abstention probes: {len(abst)} (not counted in recall/hit)")

    target = 0.70
    if agg["recall_at_k"] < target:
        print(f"\nNote: recall@{k} is below the {target:.2f} target. Inspect the MISSes above.")
        sys.exit(0)


if __name__ == "__main__":
    main()
