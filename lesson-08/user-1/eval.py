"""Lesson 8 user-1 eval — baseline (lesson-6 hybrid+rerank) vs contextual.

Runs the same 30-query eval set against two pipelines and compares:

  baseline    : lesson-6 hybrid (dense+BM25+RRF) + Jina cross-encoder rerank
                over RAW ticket text (no contextual prepending)

  contextual  : same hybrid+rerank pipeline, but indexed over
                "[CONTEXT]\\n\\n[TICKET]" — your contextual.py runs first

Metrics:
  doc_hit@5         : did the expected ticket appear in top-5?
  MRR               : 1 / rank of the first correct hit (0 if missing)
  chunk_hit@5       : did any retrieved chunk's text contain expected_keyword?
  failure_rate      : fraction of queries where doc_hit@5 == 0  (the metric
                      Anthropic reports as "retrieval failure rate")
  avg_latency_ms    : mean per-query wall clock, excluding one-time index build

  Plus a slice on `depends_on_context==true` queries — that's where contextual
  retrieval is supposed to win. If it doesn't lift on these, the technique
  isn't earning its cost on this corpus.

Pass criteria (per spec):
  Contextual reduces failure_rate by >=20% (relative) vs baseline.
  Equivalently: contextual failure rate <= 0.8 * baseline failure rate.

Output:
  - Two aggregate tables (overall, anaphora subset)
  - Per-question recovery breakdown
  - eval_output.json with full per-query details
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from retrieval import (
    BASELINE_PATH,
    BASELINE_COLLECTION,
    CONTEXTUAL_PATH,
    CONTEXTUAL_COLLECTION,
    build_bm25_from_collection,
    build_id_index,
    get_or_create_collection,
    index_baseline,
    load_tickets,
    search_hybrid_rerank,
)


HERE = Path(__file__).parent
EVAL_PATH = HERE / "data" / "eval_contextual.json"
OUTPUT_PATH = HERE / "eval_output.json"


def _evaluate(collection, bm25_index, id_to_ticket: dict, eval_set: list[dict], top_k: int = 5) -> dict:
    per_q = []
    doc_hit_sum = 0
    mrr_sum = 0.0
    chunk_hit_sum = 0
    chunk_hit_denom = 0
    latency_sum = 0.0

    for q in eval_set:
        query = q["question"]
        expected = q["expected_id"]
        keyword = q.get("expected_keyword", "")

        t0 = time.perf_counter()
        hits = search_hybrid_rerank(collection, bm25_index, query, k=top_k)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        ids = [doc_id for (doc_id, _) in hits]
        # Look up the rerank-stage doc text from the collection (this is the
        # *contextual* doc when running the contextual pipeline — that's what
        # we want to chunk_hit-check against).
        data = collection.get(ids=ids) if ids else {"ids": [], "documents": []}
        text_by_id = {d_id: doc for d_id, doc in zip(data["ids"], data["documents"])}
        texts = [text_by_id.get(d, "") for d in ids]

        doc_hit = expected in ids
        first_rank = next((i + 1 for i, d in enumerate(ids) if d == expected), None)
        mrr = (1.0 / first_rank) if first_rank else 0.0

        chunk_hit = None
        if keyword:
            chunk_hit = any(keyword.lower() in t.lower() for t in texts)
            chunk_hit_sum += int(chunk_hit)
            chunk_hit_denom += 1

        per_q.append({
            "id": q["id"],
            "query": query,
            "expected_id": expected,
            "expected_keyword": keyword,
            "depends_on_context": q.get("depends_on_context", False),
            "retrieved_ids": ids,
            "first_rank": first_rank,
            "doc_hit": doc_hit,
            "mrr": mrr,
            "chunk_hit": chunk_hit,
            "latency_ms": elapsed_ms,
        })

        doc_hit_sum += int(doc_hit)
        mrr_sum += mrr
        latency_sum += elapsed_ms

    n = len(eval_set)
    return {
        "per_question": per_q,
        "aggregate": {
            "doc_hit_at_k": doc_hit_sum / n if n else 0.0,
            "mrr": mrr_sum / n if n else 0.0,
            "chunk_hit_at_k": (chunk_hit_sum / chunk_hit_denom) if chunk_hit_denom else None,
            "failure_rate": 1.0 - (doc_hit_sum / n) if n else 1.0,
            "mean_latency_ms": latency_sum / n if n else 0.0,
            "n": n,
        },
    }


def _aggregate_subset(per_q: list[dict], pred) -> dict:
    rows = [r for r in per_q if pred(r)]
    n = len(rows)
    if not n:
        return {"doc_hit_at_k": 0.0, "mrr": 0.0, "chunk_hit_at_k": None,
                "failure_rate": 0.0, "mean_latency_ms": 0.0, "n": 0}
    doc_hit = sum(int(r["doc_hit"]) for r in rows)
    mrr = sum(r["mrr"] for r in rows)
    ch_rows = [r for r in rows if r["chunk_hit"] is not None]
    ch = sum(int(r["chunk_hit"]) for r in ch_rows) / len(ch_rows) if ch_rows else None
    lat = sum(r["latency_ms"] for r in rows)
    return {
        "doc_hit_at_k": doc_hit / n,
        "mrr": mrr / n,
        "chunk_hit_at_k": ch,
        "failure_rate": 1.0 - (doc_hit / n),
        "mean_latency_ms": lat / n,
        "n": n,
    }


def _print_table(title: str, baseline: dict, contextual: dict):
    print(f"\n{title}")
    print("=" * 90)
    cols = ["doc_hit@5", "MRR", "chunk_hit@5", "failure_rate", "avg_lat_ms", "n"]
    print(f"  {'pipeline':<14}  " + "  ".join(f"{c:>13}" for c in cols))
    print("  " + "-" * 90)
    for label, agg in (("baseline", baseline), ("contextual", contextual)):
        ch = "         N/A " if agg["chunk_hit_at_k"] is None else f"{agg['chunk_hit_at_k']:>13.3f}"
        print(
            f"  {label:<14}  "
            f"{agg['doc_hit_at_k']:>13.3f}  "
            f"{agg['mrr']:>13.3f}  "
            f"{ch}  "
            f"{agg['failure_rate']:>13.3f}  "
            f"{agg['mean_latency_ms']:>13.1f}  "
            f"{agg['n']:>13d}"
        )
    # Failure-rate delta — the headline metric
    base_fr = baseline["failure_rate"]
    ctx_fr = contextual["failure_rate"]
    if base_fr > 0:
        rel_reduction = (base_fr - ctx_fr) / base_fr * 100.0
    else:
        rel_reduction = 0.0 if ctx_fr == 0 else float("-inf")
    print(f"\n  failure_rate: baseline={base_fr:.3f}  contextual={ctx_fr:.3f}  "
          f"relative reduction = {rel_reduction:+.1f}%")
    if rel_reduction >= 20.0:
        print(f"  PASS — target was >=20% relative reduction.")
    else:
        print(f"  FAIL — target was >=20% relative reduction.")


def _print_recovery(per_q_baseline: list[dict], per_q_contextual: list[dict]):
    print("\nPer-question recovery — baseline vs contextual")
    print("=" * 90)
    by_id_b = {r["id"]: r for r in per_q_baseline}
    by_id_c = {r["id"]: r for r in per_q_contextual}
    for qid in sorted(by_id_b.keys(), key=lambda s: int(s.lstrip("Q"))):
        b = by_id_b[qid]
        c = by_id_c[qid]
        marker = "[ctx]" if b["depends_on_context"] else "     "
        b_mark = "OK " if b["doc_hit"] else "MISS"
        c_mark = "OK " if c["doc_hit"] else "MISS"
        delta = c["mrr"] - b["mrr"]
        delta_str = f"{delta:+.3f}"
        print(
            f"  {qid:>4} {marker} {b['query'][:60]:<60}  "
            f"baseline={b_mark} mrr={b['mrr']:.3f} | "
            f"contextual={c_mark} mrr={c['mrr']:.3f}  Δmrr={delta_str}"
        )


def main():
    print("[eval] loading tickets...")
    tickets = load_tickets()
    id_to_ticket = build_id_index(tickets)
    print(f"[eval] {len(tickets)} tickets loaded")

    eval_set = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    print(f"[eval] {len(eval_set)} queries  "
          f"({sum(1 for q in eval_set if q.get('depends_on_context'))} anaphora-dependent)")

    print("\n[eval] building baseline index (idempotent)...")
    t0 = time.perf_counter()
    baseline_collection = index_baseline(tickets)
    baseline_bm25 = build_bm25_from_collection(baseline_collection)
    print(f"[eval] baseline ready in {time.perf_counter() - t0:.1f}s "
          f"({baseline_collection.count()} docs)")

    print("\n[eval] building contextual index (idempotent — uses your contextual.py)...")
    t0 = time.perf_counter()
    try:
        from contextual import index_contextual
        contextual_collection = index_contextual(tickets)
    except NotImplementedError as exc:
        print(f"\n  [!] contextual.py is not implemented yet: {exc}")
        print(f"  [!] Implement the four TODOs in contextual.py and re-run.\n")
        return
    contextual_bm25 = build_bm25_from_collection(contextual_collection)
    print(f"[eval] contextual ready in {time.perf_counter() - t0:.1f}s "
          f"({contextual_collection.count()} docs)")

    print("\n[eval] running queries on baseline pipeline...")
    baseline_result = _evaluate(baseline_collection, baseline_bm25, id_to_ticket, eval_set)
    print("[eval] running queries on contextual pipeline...")
    contextual_result = _evaluate(contextual_collection, contextual_bm25, id_to_ticket, eval_set)

    _print_table(
        "Aggregate — full eval (k=5, hybrid+rerank both pipelines)",
        baseline_result["aggregate"],
        contextual_result["aggregate"],
    )

    base_anaphora = _aggregate_subset(baseline_result["per_question"], lambda r: r["depends_on_context"])
    ctx_anaphora = _aggregate_subset(contextual_result["per_question"], lambda r: r["depends_on_context"])
    _print_table(
        "Aggregate — anaphora-dependent subset (where contextual SHOULD shine)",
        base_anaphora,
        ctx_anaphora,
    )

    base_direct = _aggregate_subset(baseline_result["per_question"], lambda r: not r["depends_on_context"])
    ctx_direct = _aggregate_subset(contextual_result["per_question"], lambda r: not r["depends_on_context"])
    _print_table(
        "Aggregate — direct-query subset (where naive should already be fine)",
        base_direct,
        ctx_direct,
    )

    _print_recovery(baseline_result["per_question"], contextual_result["per_question"])

    out = {
        "baseline": baseline_result,
        "contextual": contextual_result,
        "subsets": {
            "anaphora_dependent": {"baseline": base_anaphora, "contextual": ctx_anaphora},
            "direct": {"baseline": base_direct, "contextual": ctx_direct},
        },
    }
    OUTPUT_PATH.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print(f"\n[eval] wrote {OUTPUT_PATH.name}")


if __name__ == "__main__":
    main()
