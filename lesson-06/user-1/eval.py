"""Three-way retrieval eval: dense vs hybrid vs rerank.

By default runs eval_set.json (the lesson-5 regression set — should still be
near-perfect for hybrid). With --hard, runs eval_hard.json — the 6-question
hard set designed to stress retrieval where hybrid fails and rerank should
shine.

For each mode, prints:
  - Aggregate metrics: recall@5, precision@5, MRR, chunk_hit@5, mean latency.
  - Per-query mode comparison table — see WHICH queries the reranker fixed.
  - Per-query latency delta (rerank latency vs hybrid latency).
  - Saves full output to eval_hard_output.json (or eval_set_output.json).

Usage:
    python eval.py                  # regression check on eval_set.json
    python eval.py --hard           # the hard set, all 3 modes
    python eval.py --hard --mode rerank  # one mode only
"""

import argparse
import json
import time
from pathlib import Path

from main import (
    _get_bm25_index,
    _get_chunk_lookup,
    _get_collection,
    search_dense,
    search_hybrid,
    search_hybrid_rerank,
)

EVAL_PATH = Path(__file__).parent / "eval_set.json"
EVAL_HARD_PATH = Path(__file__).parent / "eval_hard.json"


def load_eval_set(path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _recipe_id_from_chunk_id(chunk_id: str) -> str:
    return chunk_id.split("::", 1)[0]


def _expected_recipe_ids(q: dict) -> list[str]:
    """Extract expected recipe ids from a query, supporting both eval shapes.

    Old shape (eval_set.json): "expected_recipe_ids": ["miso-ramen"]
    New shape (eval_hard.json): "expected_doc": "miso-ramen.md" OR
                                "expected_doc": "multi" + "expected_docs_any": [...]
    """
    if "expected_recipe_ids" in q:
        return list(q["expected_recipe_ids"])

    expected_doc = q.get("expected_doc")
    if expected_doc == "multi":
        return [d.removesuffix(".md") for d in q.get("expected_docs_any", [])]
    if expected_doc:
        return [expected_doc.removesuffix(".md")]
    return []


def _normalize_hits(hits):
    """Convert mode output into a uniform (chunk_id, score) list.

    Hybrid/dense return (chunk_id, score). Rerank returns (Chunk, score).
    """
    normalized = []
    for item, score in hits:
        if isinstance(item, str):
            normalized.append((item, float(score)))
        else:
            # Chunk dataclass — has .chunk_id
            normalized.append((item.chunk_id, float(score)))
    return normalized


def _first_rank_of_expected(retrieved_recipe_ids, expected_set):
    for i, rid in enumerate(retrieved_recipe_ids, start=1):
        if rid in expected_set:
            return i
    return None


def evaluate_one(search_fn, eval_set, chunk_texts, k=5) -> dict:
    """Run the given retriever over every eval query; collect per-query metrics + latency."""
    per_question = []
    recall_sum = 0.0
    precision_sum = 0.0
    mrr_sum = 0.0
    chunk_hit_sum = 0
    chunk_hit_denom = 0
    latency_sum = 0.0
    scored = 0

    for q in eval_set:
        query = q.get("query") or q.get("question")
        expected = _expected_recipe_ids(q)
        keyword = q.get("expected_keyword")

        t0 = time.perf_counter()
        raw_hits = search_fn(query, top_k=k)
        latency_ms = (time.perf_counter() - t0) * 1000

        hits = _normalize_hits(raw_hits)
        retrieved_chunk_ids = [cid for cid, _ in hits]
        retrieved_recipe_ids = [_recipe_id_from_chunk_id(cid) for cid in retrieved_chunk_ids]

        entry = {
            "query": query,
            "expected": expected,
            "retrieved_recipe_ids": retrieved_recipe_ids,
            "retrieved_chunk_ids": retrieved_chunk_ids,
            "difficulty": q.get("difficulty") or q.get("difficulty_reason", ""),
            "keyword": keyword,
            "latency_ms": latency_ms,
        }

        if not expected:
            entry.update({"recall": None, "precision": None, "mrr": None,
                          "chunk_hit": None, "abstention": True})
            per_question.append(entry)
            latency_sum += latency_ms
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
        latency_sum += latency_ms
        scored += 1

    total_questions = len(eval_set)
    agg = {
        "recall_at_k": recall_sum / scored if scored else 0.0,
        "precision_at_k": precision_sum / scored if scored else 0.0,
        "mrr": mrr_sum / scored if scored else 0.0,
        "chunk_hit_at_k": (chunk_hit_sum / chunk_hit_denom) if chunk_hit_denom else None,
        "mean_latency_ms": latency_sum / total_questions if total_questions else 0.0,
        "scored_questions": scored,
    }
    return {"per_question": per_question, "aggregate": agg}


def _fmt_aggregate_row(label, agg):
    chunk_hit = "  N/A " if agg["chunk_hit_at_k"] is None else f"{agg['chunk_hit_at_k']:.3f}"
    return (
        f"  {label:<8}"
        f"  recall={agg['recall_at_k']:.3f}"
        f"  prec={agg['precision_at_k']:.3f}"
        f"  mrr={agg['mrr']:.3f}"
        f"  chunk_hit={chunk_hit}"
        f"  lat={agg['mean_latency_ms']:>6.1f}ms"
    )


def _print_per_query_comparison(results_by_mode, modes):
    """For every query, show (mode -> top-1 recipe, mrr, latency_ms) side by side."""
    print()
    print("Per-query mode comparison")
    print("=" * 100)

    # Build a query -> {mode: entry} index
    per_query = {}
    for mode in modes:
        for entry in results_by_mode[mode]["per_question"]:
            per_query.setdefault(entry["query"], {})[mode] = entry

    # Header
    header = f"  {'Query':<55}  " + "  ".join(f"{m:<22}" for m in modes)
    print(header)
    print("-" * len(header))

    for query, by_mode in per_query.items():
        short_q = (query[:52] + "...") if len(query) > 55 else query
        cells = []
        for mode in modes:
            e = by_mode.get(mode)
            if e is None:
                cells.append(f"{'-':<22}")
                continue
            if e.get("abstention"):
                cells.append(f"{'(abstain)':<22}")
                continue
            top_recipe = e["retrieved_recipe_ids"][0] if e["retrieved_recipe_ids"] else "-"
            mrr = e.get("mrr") or 0.0
            lat = e.get("latency_ms") or 0.0
            tick = "✓" if (mrr or 0) >= 1.0 else ("~" if (mrr or 0) > 0 else "x")
            cell = f"{tick} {top_recipe[:12]:<12} m={mrr:.2f}"
            cells.append(f"{cell:<22}")
        print(f"  {short_q:<55}  " + "  ".join(cells))


def _print_latency_deltas(results_by_mode):
    """Per-query: rerank_latency - hybrid_latency."""
    if "hybrid" not in results_by_mode or "rerank" not in results_by_mode:
        return
    print()
    print("Per-query latency delta (rerank vs hybrid)")
    print("=" * 90)
    hybrid_by_q = {e["query"]: e for e in results_by_mode["hybrid"]["per_question"]}
    for e in results_by_mode["rerank"]["per_question"]:
        q = e["query"]
        h = hybrid_by_q.get(q)
        if not h:
            continue
        delta = (e.get("latency_ms") or 0) - (h.get("latency_ms") or 0)
        short_q = (q[:60] + "...") if len(q) > 63 else q
        print(f"  {short_q:<63}  hybrid={h['latency_ms']:>6.1f}ms  rerank={e['latency_ms']:>6.1f}ms  delta=+{delta:>6.1f}ms")


def _print_rerank_wins(results_by_mode):
    """Highlight queries where rerank's top-1 was correct but hybrid's was wrong."""
    if "hybrid" not in results_by_mode or "rerank" not in results_by_mode:
        return
    print()
    print("Queries where rerank fixed hybrid's wrong top-1")
    print("=" * 90)
    hybrid_by_q = {e["query"]: e for e in results_by_mode["hybrid"]["per_question"]}
    rerank_by_q = {e["query"]: e for e in results_by_mode["rerank"]["per_question"]}
    fixes = 0
    for q, r_entry in rerank_by_q.items():
        h_entry = hybrid_by_q.get(q)
        if not h_entry or r_entry.get("abstention"):
            continue
        h_first = h_entry.get("first_rank")
        r_first = r_entry.get("first_rank")
        # Hybrid did NOT have top-1 (rank > 1 or None) AND rerank had top-1.
        if r_first == 1 and (h_first is None or h_first > 1):
            fixes += 1
            print(f"  {q}")
            print(f"     expected:  {r_entry['expected']}")
            print(f"     hybrid top: {h_entry['retrieved_recipe_ids'][:3]}")
            print(f"     rerank top: {r_entry['retrieved_recipe_ids'][:3]}")
            print(f"     reason:    {r_entry.get('difficulty', '')}")
            print()
    print(f"Total fixes: {fixes}")


def main():
    parser = argparse.ArgumentParser(description="Compare dense/hybrid/rerank retrieval.")
    parser.add_argument("--k", type=int, default=5, help="Top-k per query.")
    parser.add_argument(
        "--hard",
        action="store_true",
        help="Use eval_hard.json (the 6-question hard set) instead of eval_set.json.",
    )
    parser.add_argument(
        "--mode",
        choices=["dense", "hybrid", "rerank", "all"],
        default="all",
        help="Which retrieval mode to run (default: all three).",
    )
    args = parser.parse_args()

    eval_path = EVAL_HARD_PATH if args.hard else EVAL_PATH
    output_path = eval_path.with_name(eval_path.stem + "_output.json")

    print(f"[eval] dataset: {eval_path.name}")
    eval_set = load_eval_set(eval_path)

    # Force lazy-singleton builds once so chunk_text lookup is cheap.
    _get_bm25_index()
    chunk_lookup = _get_chunk_lookup()
    chunk_texts = {cid: c.text for cid, c in chunk_lookup.items()}

    retrievers = {
        "dense": search_dense,
        "hybrid": search_hybrid,
        "rerank": search_hybrid_rerank,
    }

    selected = list(retrievers.keys()) if args.mode == "all" else [args.mode]

    results = {}
    for name in selected:
        print(f"[eval] running {name}...")
        results[name] = evaluate_one(retrievers[name], eval_set, chunk_texts, k=args.k)

    print()
    print(f"Aggregate over {results[selected[0]]['aggregate']['scored_questions']} scored questions (k={args.k})")
    print("=" * 90)
    for name in selected:
        print(_fmt_aggregate_row(name, results[name]["aggregate"]))

    if len(selected) > 1:
        _print_per_query_comparison(results, selected)
        _print_latency_deltas(results)
        _print_rerank_wins(results)

    # Save full output to disk.
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n[eval] wrote {output_path.name}")

    # Final hard-set verdict.
    if args.hard and "hybrid" in results and "rerank" in results:
        h_mrr = results["hybrid"]["aggregate"]["mrr"]
        r_mrr = results["rerank"]["aggregate"]["mrr"]
        delta = r_mrr - h_mrr
        target = 0.15
        verdict = "PASS" if delta >= target else "FAIL"
        print()
        print("=" * 90)
        print(f"  Hard-set lift target: rerank MRR >= hybrid MRR + {target}")
        print(f"  hybrid MRR: {h_mrr:.3f}")
        print(f"  rerank MRR: {r_mrr:.3f}")
        print(f"  delta:      {delta:+.3f}    [{verdict}]")
        print("=" * 90)


if __name__ == "__main__":
    main()
