"""Lesson 8 eval — four chunking strategies side by side, on two eval sets.

Eval sets:
    eval_anaphora.json — 7 queries on the technique articles where the answer
                         paragraph refers back via "this", "the trick", etc.
                         Designed to bite naive recursive chunking.
    (lesson-07's eval_hard.json — 6 paraphrase / multi-doc / negation queries
     on the recipe corpus. Listed as `recipes` set; copied locally so this
     project is self-contained.)

Metrics:
    doc_hit@5    — did the expected doc appear among top-5 hits?
    MRR          — 1 / rank of first correct hit (0 if missing).
    chunk_hit@5  — did any retrieved chunk text contain the expected keyword?
                   (parent strategy returns large parents; chunk_hit there is
                   computed against parent text — flagged in output.)
    avg latency  — wall clock per query (excludes one-time index build).

Output:
    - aggregate table to stdout
    - per-question recovery breakdown
    - eval_output.json with full details
"""

from __future__ import annotations

import json
import time
from pathlib import Path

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


HERE = Path(__file__).parent
EVAL_ANAPHORA_PATH = HERE / "eval_anaphora.json"
EVAL_RECIPES_PATH = HERE.parent.parent / "lesson-07" / "agent-1" / "eval_hard.json"
OUTPUT_PATH = HERE / "eval_output.json"


def _doc_id_from_id(rid: str, strategy: str) -> str:
    # naive/contextual/late: "<doc_id>::<idx>"
    # parent (parent_chunk_id): "<doc_id>::P<idx>"
    return rid.split("::", 1)[0]


def _expected_doc_id(q: dict) -> str:
    expected = q.get("expected_doc", "")
    return expected.removesuffix(".md")


def _evaluate(
    strategy: str,
    eval_set: list[dict],
    top_k: int = 5,
) -> dict:
    cfg = STRATEGY_CONFIG[strategy]
    collection = index_with_strategy(strategy)
    bm25 = None
    if strategy in ("naive", "contextual"):
        bm25 = build_bm25_index(collection)

    per_q = []
    doc_hit_sum = 0
    mrr_sum = 0.0
    chunk_hit_sum = 0
    chunk_hit_denom = 0
    latency_sum = 0.0

    for q in eval_set:
        query = q.get("question") or q.get("query")
        expected_doc = _expected_doc_id(q)
        keyword = q.get("expected_keyword", "")

        t0 = time.perf_counter()
        if strategy == "parent":
            rows = search_parent(query, top_k=top_k)
            ids = [pid for pid, _, _ in rows]
            texts = [t for _, t, _ in rows]
        else:
            dense_hits = search_dense(collection, query, top_k=top_k * 3)
            if bm25 is not None:
                bm25_hits = search_bm25(bm25, query, top_k=top_k * 3)
                fused = reciprocal_rank_fusion(
                    [[cid for cid, _ in dense_hits], [cid for cid, _ in bm25_hits]]
                )[:top_k]
            else:
                fused = dense_hits[:top_k]
            ids = [cid for cid, _ in fused]
            data = collection.get(ids=ids)
            text_map = {cid: doc for cid, doc in zip(data["ids"], data["documents"])}
            texts = [text_map.get(cid, "") for cid in ids]
        elapsed_ms = (time.perf_counter() - t0) * 1000

        retrieved_doc_ids = [_doc_id_from_id(rid, strategy) for rid in ids]

        doc_hit = expected_doc in retrieved_doc_ids
        first_rank = next(
            (i + 1 for i, d in enumerate(retrieved_doc_ids) if d == expected_doc),
            None,
        )
        mrr = (1.0 / first_rank) if first_rank else 0.0

        chunk_hit = None
        if keyword:
            chunk_hit = any(keyword.lower() in t.lower() for t in texts)
            chunk_hit_sum += int(chunk_hit)
            chunk_hit_denom += 1

        per_q.append({
            "query": query,
            "expected_doc": expected_doc,
            "expected_keyword": keyword,
            "retrieved_ids": ids,
            "retrieved_doc_ids": retrieved_doc_ids,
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
            "mean_latency_ms": latency_sum / n if n else 0.0,
            "n": n,
        },
    }


def _print_table(title: str, results: dict, strategies: list[str]):
    print()
    print(title)
    print("=" * 90)
    print(
        f"  {'strategy':<14}  {'doc_hit@5':>10}  {'MRR':>7}  "
        f"{'chunk_hit@5':>12}  {'avg_lat_ms':>11}"
    )
    print("  " + "-" * 70)
    for s in strategies:
        agg = results[s]["aggregate"]
        ch = "    N/A " if agg["chunk_hit_at_k"] is None else f"{agg['chunk_hit_at_k']:.3f}"
        print(
            f"  {s:<14}  {agg['doc_hit_at_k']:>10.3f}  {agg['mrr']:>7.3f}  "
            f"{ch:>12}  {agg['mean_latency_ms']:>11.1f}"
        )


def _print_recovery(title: str, results: dict, strategies: list[str], eval_set: list[dict]):
    print()
    print(title)
    print("=" * 90)
    by_query: dict[str, dict] = {}
    for s in strategies:
        for entry in results[s]["per_question"]:
            by_query.setdefault(entry["query"], {})[s] = entry

    for q in eval_set:
        query = q.get("question") or q.get("query")
        expected = _expected_doc_id(q)
        print(f"\n> {query}")
        print(f"  expected: {expected}.md  (keyword: {q.get('expected_keyword')!r})")
        for s in strategies:
            e = by_query.get(query, {}).get(s)
            if not e:
                continue
            mark = "OK " if e["doc_hit"] else "   "
            ch_mark = ""
            if e["chunk_hit"] is True:
                ch_mark = "  [+kw]"
            elif e["chunk_hit"] is False:
                ch_mark = "  [-kw]"
            top = e["retrieved_doc_ids"][0] if e["retrieved_doc_ids"] else "-"
            print(
                f"  [{mark}] {s:<12} MRR={e['mrr']:.3f}  top={top}{ch_mark}"
            )


def main():
    print("[eval] loading corpus...")
    docs = load_corpus()
    print(f"[eval] {len(docs)} docs loaded ({sum(1 for d in docs if d.corpus=='recipes')} recipes,"
          f" {sum(1 for d in docs if d.corpus=='techniques')} techniques)")

    print("[eval] building all four indexes (one-time, idempotent)...")
    for s in VALID_STRATEGIES:
        t0 = time.perf_counter()
        index_with_strategy(s, docs)
        print(f"  - {s} ready in {time.perf_counter() - t0:.1f}s")

    anaphora = json.loads(EVAL_ANAPHORA_PATH.read_text(encoding="utf-8"))
    recipes_set = (
        json.loads(EVAL_RECIPES_PATH.read_text(encoding="utf-8"))
        if EVAL_RECIPES_PATH.exists() else []
    )

    strategies = list(VALID_STRATEGIES)
    out: dict = {}

    print("\n[eval] anaphora set (technique articles)...")
    out["anaphora"] = {s: _evaluate(s, anaphora) for s in strategies}
    _print_table("Aggregate — anaphora set (k=5)", out["anaphora"], strategies)
    _print_recovery("Per-question — anaphora set", out["anaphora"], strategies, anaphora)

    if recipes_set:
        print("\n[eval] recipes set (lesson-07 hard set)...")
        out["recipes"] = {s: _evaluate(s, recipes_set) for s in strategies}
        _print_table("Aggregate — recipes set (k=5)", out["recipes"], strategies)
        _print_recovery("Per-question — recipes set", out["recipes"], strategies, recipes_set)

    OUTPUT_PATH.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print(f"\n[eval] wrote {OUTPUT_PATH.name}")


if __name__ == "__main__":
    main()
