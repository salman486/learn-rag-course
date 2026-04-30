"""Lesson 7 challenge — Self-query layer on the support-ticket corpus.

Spec contract:
    The test file's `from self_query import (...)` list is your contract.
    Open tests/test_main.py BEFORE writing code.

What's already done (scaffolded, working — see retrieval.py):
    - Corpus loading from data/tickets.json with rich metadata
    - Jina v3 embeddings (asymmetric query/passage)
    - Chroma persistent collection + idempotent ingestion
    - tokenize, search_dense, search_bm25, reciprocal_rank_fusion, search_hybrid
    - Jina cross-encoder rerank
    - Optional `where=` plumbed through the entire hybrid pipeline
    - Helpers: hits_to_chunks, build_id_index, time_call

What YOU implement (in self_query.py):
    - extract_filter(query) -> SelfQueryResult
    - search_with_self_query(query, top_k) -> (list[Chunk], SelfQueryResult)

Run:
    python main.py --query "billing issues from enterprise customers"
    python main.py --query "feature requests" --top-k 5
"""

from __future__ import annotations

import argparse
import json
import sys

from retrieval import (
    BM25Index,
    build_id_index,
    get_or_create_collection,
    ingest_dense,
    load_tickets,
)


def bootstrap():
    """Load corpus + Chroma + BM25 once. Cheap to call repeatedly."""
    tickets = load_tickets()
    collection = get_or_create_collection()
    added = ingest_dense(collection, tickets)
    if added:
        print(f"[ingest] embedded {added} tickets into Chroma", file=sys.stderr)
    else:
        print(f"[ingest] reusing Chroma collection ({collection.count()} docs)", file=sys.stderr)
    bm25 = BM25Index(tickets)
    id_index = build_id_index(tickets)
    return tickets, collection, bm25, id_index


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", required=True)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    bootstrap()

    # Imported lazily so the scaffold runs (and prints a helpful error)
    # before Salman has implemented anything.
    try:
        from self_query import search_with_self_query
    except ImportError as e:
        print(f"ERROR: could not import from self_query: {e}", file=sys.stderr)
        sys.exit(1)

    try:
        chunks, result = search_with_self_query(args.query, top_k=args.top_k)
    except NotImplementedError as e:
        print(f"\n[stub] {e}", file=sys.stderr)
        print("[stub] implement extract_filter and search_with_self_query in self_query.py", file=sys.stderr)
        sys.exit(0)

    print(f"\nQuery:           {args.query}")
    print(f"Semantic query:  {result.semantic_query}")
    print(f"Where filter:    {json.dumps(result.where_filter)}")
    print(f"Reasoning:       {result.reasoning}")
    print(f"Elapsed:         {result.elapsed_ms:.0f} ms")
    print("=" * 80)
    if not chunks:
        print("(no results — abstention if filter was over-constrained)")
        return
    for i, c in enumerate(chunks, start=1):
        print(f"{i}. {c.short()}")


if __name__ == "__main__":
    main()
