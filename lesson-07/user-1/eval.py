"""Eval: compares the lesson 6 baseline (hybrid+rerank, no filter) against
the self-query pipeline on the 25-query held-out set.

Reports recall@5, MRR, filter-extraction accuracy, and the abstention check.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from retrieval import (
    BM25Index,
    build_id_index,
    get_or_create_collection,
    hits_to_chunks,
    ingest_dense,
    load_tickets,
    search_hybrid_rerank,
)
from self_query import search_with_self_query


EVAL_PATH = Path(__file__).parent / "eval_self_query.json"
TOP_K = 5


def recall_at_k(retrieved_ids: list[str], expected_ids: list[str], k: int = TOP_K) -> float:
    if not expected_ids:
        return 1.0 if not retrieved_ids else 0.0
    top = set(retrieved_ids[:k])
    return len(top & set(expected_ids)) / len(expected_ids)


def mrr(retrieved_ids: list[str], expected_ids: list[str]) -> float:
    if not expected_ids:
        return 1.0 if not retrieved_ids else 0.0
    expected = set(expected_ids)
    for i, rid in enumerate(retrieved_ids, start=1):
        if rid in expected:
            return 1.0 / i
    return 0.0


def _flatten_filter(f: dict | None) -> set:
    """Reduce a where-filter to a set of (field, op, value) tuples for set comparison."""
    if f is None:
        return set()
    out = set()
    if "$and" in f:
        for sub in f["$and"]:
            out |= _flatten_filter(sub)
    elif "$or" in f:
        for sub in f["$or"]:
            out |= _flatten_filter(sub)
    else:
        for field, op_dict in f.items():
            if isinstance(op_dict, dict):
                for op, val in op_dict.items():
                    out.add((field, op, str(val)))
    return out


def filter_match(predicted: dict | None, expected: dict | None) -> bool:
    return _flatten_filter(predicted) == _flatten_filter(expected)


def main():
    with open(EVAL_PATH) as f:
        evals = json.load(f)

    print(f"[eval] dataset: {EVAL_PATH.name}  ({len(evals)} queries)")

    # Bootstrap baseline pipeline (lesson 6 hybrid+rerank, no filter)
    tickets = load_tickets()
    collection = get_or_create_collection()
    added = ingest_dense(collection, tickets)
    if added:
        print(f"[ingest] embedded {added} tickets", file=sys.stderr)
    bm25 = BM25Index(tickets)
    id_index = build_id_index(tickets)
    id2text = {tid: t["text"] for tid, t in id_index.items()}

    bl_recalls, bl_mrrs = [], []
    sq_recalls, sq_mrrs = [], []
    filter_correct = 0
    abstention_pass = None

    print()
    print("Per-question (bl=baseline, sq=self-query)")
    print("=" * 100)

    for i, ev in enumerate(evals, start=1):
        q = ev["question"]
        expected = ev["expected_doc_ids"]

        bl_hits = search_hybrid_rerank(collection, bm25, id2text, q, k=TOP_K)
        bl_ids = [h[0] for h in bl_hits]

        sq_chunks, sq_result = search_with_self_query(q, top_k=TOP_K)
        sq_ids = [c.id for c in sq_chunks]

        bl_r = recall_at_k(bl_ids, expected)
        sq_r = recall_at_k(sq_ids, expected)
        bl_m = mrr(bl_ids, expected)
        sq_m = mrr(sq_ids, expected)

        bl_recalls.append(bl_r)
        sq_recalls.append(sq_r)
        bl_mrrs.append(bl_m)
        sq_mrrs.append(sq_m)

        ok = filter_match(sq_result.where_filter, ev["expected_filter"])
        if ok:
            filter_correct += 1

        if not expected:
            abstention_pass = (sq_ids == [])

        delta = sq_r - bl_r
        flag = "+" if delta > 0 else ("-" if delta < 0 else " ")
        print(f"Q{i:02d} {flag} bl r={bl_r:.2f} m={bl_m:.2f}  sq r={sq_r:.2f} m={sq_m:.2f}  filter_ok={ok}  | {q[:60]}")

    n = len(evals)
    bl_rec = sum(bl_recalls) / n
    sq_rec = sum(sq_recalls) / n
    bl_mrr = sum(bl_mrrs) / n
    sq_mrr = sum(sq_mrrs) / n

    print()
    print("=" * 100)
    print(f"Baseline    recall@5 = {bl_rec:.3f}   MRR = {bl_mrr:.3f}")
    print(f"Self-query  recall@5 = {sq_rec:.3f}   MRR = {sq_mrr:.3f}")
    print()
    print(f"Recall lift          = {sq_rec - bl_rec:+.3f}   target >= +0.150   {'PASS' if (sq_rec - bl_rec) >= 0.15 else 'FAIL'}")
    print(f"Filter accuracy      = {filter_correct}/{n} = {filter_correct/n:.1%}   target >= 70%   {'PASS' if filter_correct/n >= 0.70 else 'FAIL'}")
    print(f"Abstention check     = {abstention_pass}   target = True   {'PASS' if abstention_pass else 'FAIL'}")


if __name__ == "__main__":
    main()
