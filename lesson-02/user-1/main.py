"""
personal-notes-search — lesson 2 challenge.

This file preserves your original solution (commented) alongside a clean version
that fixes the issues found by the verify pass. Same diff-the-mental-model
pattern as lesson 1.

Improvements in the clean version:
1. `get_or_create_collection(name="notes")` extracted as a top-level function.
   test_notes.py imports it by name with `name="notes_test"` — inlining it
   inside main() meant every test failed at import time. Same failure mode as
   lesson 1's `(index, score)` vs `(text, score)` miss: the test file's import
   list IS the contract; stub every name in it before writing code.
2. Persistence path `./chroma_data` → `./notes_data`. The README + test fixture
   both pin `./notes_data`; the test cleanup silently leaks collections if the
   path doesn't match.
3. Dead `ingest_animals` deleted — copy-paste residue from agent-1. It
   referenced keys that don't exist on notes, so it would've blown up the
   moment anything called it.
4. Indentation normalized to 4 spaces across all functions (search_notes +
   print_results had drifted to 6).
5. `search_notes(query, ...)` parameter renamed from `text` to match README.
6. Stray `\n` dropped from the print title.
"""

import os
import sys
import argparse
import numpy as np
import requests
import chromadb


# 15 notes — your mini "second brain." Each note is (text, tags).
NOTES = [
    (
        "Call mom Sunday afternoon — she wanted to hear about the new apartment.",
        ["family", "personal"],
    ),
    (
        "Read Chip Huyen's Designing Machine Learning Systems — chapters 4-6 this week.",
        ["learning", "ml"],
    ),
    (
        "Blood pressure was 118/76 at the clinic — doctor said keep doing what I'm doing.",
        ["health"],
    ),
    (
        "Refactor the auth module at work — JWT refresh flow is leaking tokens on logout.",
        ["work", "coding"],
    ),
    (
        "Try the vector DB comparison blog post idea — Chroma vs Qdrant vs pgvector for small teams.",
        ["learning", "ml"],
    ),
    (
        "Dentist appointment next Tuesday at 3pm — bring the old x-rays from the drawer.",
        ["health", "personal"],
    ),
    (
        "Move 20% of this month's paycheck into the index fund before the 25th.",
        ["finance"],
    ),
    (
        "Dad's birthday is April 29 — pick up the Miles Davis record he keeps mentioning.",
        ["family"],
    ),
    ("Fix the kitchen faucet — the cold water handle is dripping again.", ["home"]),
    (
        "Finalize the Lisbon trip dates with Ayesha — flights are cheapest second week of June.",
        ["travel", "personal"],
    ),
    (
        "Review the Rust borrow checker notes before Thursday's study group meetup.",
        ["learning", "coding"],
    ),
    (
        "Standup note: unblock Priya on the Stripe webhook retry bug — hand her the idempotency key pattern.",
        ["work"],
    ),
    (
        "Cancel the old AWS account — still getting billed $7/month for an orphan S3 bucket.",
        ["finance", "work"],
    ),
    (
        "Meal prep Sunday — grilled chicken, brown rice, broccoli. Enough for four lunches.",
        ["health", "home"],
    ),
    (
        "Sketch the architecture for the RAG side project — ingest → chunk → embed → Chroma → rerank.",
        ["learning", "coding"],
    ),
]


# =============================================================================
# === Clean Version ===========================================================
# =============================================================================

def embed_texts(texts, dimensions=512):
    response = requests.post(
        "https://api.jina.ai/v1/embeddings",
        headers={"Authorization": f"Bearer {os.environ['JINA_API_KEY']}"},
        json={
            "model": "jina-embeddings-v3",
            "input": texts,
            "dimensions": dimensions,
        },
        timeout=30,
    )
    response.raise_for_status()
    return np.array([item["embedding"] for item in response.json()["data"]])


def get_or_create_collection(name="notes"):
    client = chromadb.PersistentClient(path="./notes_data")
    return client.get_or_create_collection(
        name,
        metadata={"hnsw:space": "cosine"},
    )


def ingest_notes(collection, notes):
    if collection.count() > 0:
        print(
            f"Loaded existing collection with {collection.count()} notes — skipping ingestion."
        )
        return

    print(f"Fresh collection — embedding + adding {len(notes)} notes...")
    texts = [text for text, _tags in notes]
    vectors = embed_texts(texts)

    collection.add(
        ids=[f"note-{i}" for i in range(len(notes))],
        documents=texts,
        embeddings=vectors.tolist(),
        metadatas=[{"tags": ",".join(tags)} for _text, tags in notes],
    )


def search_notes(collection, query, tag=None, top_k=3):
    query_vec = embed_texts([query])[0].tolist()

    kwargs = {
        "query_embeddings": [query_vec],
        "n_results": top_k,
    }
    if tag:
        kwargs["where"] = {"tags": {"$contains": tag}}

    raw = collection.query(**kwargs)

    docs = raw["documents"][0]
    metas = raw["metadatas"][0]
    dists = raw["distances"][0]

    return [
        (doc, meta["tags"].split(","), dist)
        for doc, meta, dist in zip(docs, metas, dists)
    ]


def print_results(title, results):
    print(f"\n=== {title} ===")
    for place, (text, tags, dist) in enumerate(results, start=1):
        similarity = 1 - dist
        tag_display = ", ".join(tags)
        print(f"{place}. similarity={similarity:.3f}  [{tag_display}]")
        print(f"     {text}")


def main():
    parser = argparse.ArgumentParser(description="Personal Notes Search")
    parser.add_argument("query", help="What do you want to search for?")
    parser.add_argument("--tag", help="Filter results to notes with this tag")
    parser.add_argument("--top", type=int, default=3, help="Number of results to show")
    args = parser.parse_args()

    if not os.environ.get("JINA_API_KEY"):
        print("Set JINA_API_KEY to run this.")
        sys.exit(0)

    collection = get_or_create_collection()
    ingest_notes(collection, NOTES)

    results = search_notes(collection, args.query, tag=args.tag, top_k=args.top)
    print_results(f"Search results for {args.query!r}", results)


if __name__ == "__main__":
    main()


# =============================================================================
# === My Solution (original — preserved for reference) ========================
# =============================================================================
#
# def embed_texts(texts, dimensions=512):
#     response = requests.post(
#         "https://api.jina.ai/v1/embeddings",
#         headers={"Authorization": f"Bearer {os.environ['JINA_API_KEY']}"},
#         json={
#             "model": "jina-embeddings-v3",
#             "input": texts,
#             "dimensions": dimensions,
#         },
#         timeout=30,
#     )
#     response.raise_for_status()
#     return np.array([item["embedding"] for item in response.json()["data"]])
#
#
# def ingest_animals(collection, animals):
#     print(f"Fresh collection — embedding + adding {len(animals)} animals...")
#     vectors = embed_texts([a["text"] for a in animals])
#     collection.add(
#         ids=[a["id"] for a in animals],
#         documents=[a["text"] for a in animals],
#         embeddings=vectors.tolist(),
#         metadatas=[
#             {"category": a["category"], "habitat": a["habitat"]} for a in animals
#         ],
#     )
#
#
# def ingest_notes(collection, notes):
#     if collection.count() > 0:
#         print(
#             f"Loaded existing collection with {collection.count()} notes — skipping ingestion."
#         )
#         return
#
#     print(f"Fresh collection — embedding + adding {len(notes)} notes...")
#     texts = [text for text, _tags in notes]
#     vectors = embed_texts(texts)
#
#     collection.add(
#         ids=[f"note-{i}" for i in range(len(notes))],
#         documents=texts,
#         embeddings=vectors.tolist(),
#         metadatas=[{"tags": ",".join(tags)} for _text, tags in notes],
#     )
#
#
# def search_notes(collection, text, tag=None, top_k=3):
#       query_vec = embed_texts([text])[0].tolist()
#
#       kwargs = {
#           "query_embeddings": [query_vec],
#           "n_results": top_k,
#       }
#       if tag:
#           kwargs["where"] = {"tags": {"$contains": tag}}
#
#       raw = collection.query(**kwargs)
#
#       docs = raw["documents"][0]
#       metas = raw["metadatas"][0]
#       dists = raw["distances"][0]
#
#       return [
#           (doc, meta["tags"].split(","), dist)
#           for doc, meta, dist in zip(docs, metas, dists)
#       ]
#
# def print_results(title, results):
#       print(f"\n=== {title} ===")
#       for place, (text, tags, dist) in enumerate(results, start=1):
#           similarity = 1 - dist
#           tag_display = ", ".join(tags)
#           print(f"{place}. similarity={similarity:.3f}  [{tag_display}]")
#           print(f"     {text}")
#
# def main():
#     parser = argparse.ArgumentParser(description="Personal Notes Search")
#     parser.add_argument("query", help="What do you want to search for?")
#     parser.add_argument("--tag", help="Filter results to notes with this tag")
#     parser.add_argument("--top", type=int, default=3, help="Number of results to show")
#     args = parser.parse_args()
#
#     if not os.environ.get("JINA_API_KEY"):
#         print("Set JINA_API_KEY to run this.")
#         sys.exit(0)
#
#     client = chromadb.PersistentClient(path="./chroma_data")
#     collection = client.get_or_create_collection(
#         "notes",
#         metadata={"hnsw:space": "cosine"},
#     )
#
#     ingest_notes(collection, NOTES)
#
#     result = search_notes(collection, args.query, tag=args.tag, top_k=args.top)
#     print_results(f"Search results for query {args.query} \n",result)
#
# if __name__ == "__main__":
#     main()
