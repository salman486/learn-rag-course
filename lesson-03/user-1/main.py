"""FAQ retriever — recursive chunking + Chroma + Jina embeddings.

Salman: this is the starter. Every public name below is in test_main.py's
import list — that's your spec contract. Replace each `raise NotImplementedError`
with a real implementation. Do NOT move these definitions inside main(); the
tests import them at module level.

Watch-outs (you've hit each of these in lessons 1 + 2):
  - argparse goes INSIDE main(), never at module top.
  - module-level constants and function defs must stay at module level so
    `from main import get_or_create_collection` works.
  - first pass on this file: delete every comment that isn't yours.
"""

import argparse
import os
import sys
from collections import namedtuple
from pathlib import Path

import chromadb
import numpy as np
import requests


# Module-level constants. Tests import these by name — keep the names exact.
SOURCE_NAME = "faq.md"
PARENT_DOC_ID = "support-faq"
COLLECTION_PATH = "./faq_data"
COLLECTION_NAME = "faq_chunks"

FAQ_PATH = Path(__file__).parent / "data" / "faq.md"

# Chunk record — one row per chunk after splitting.
Chunk = namedtuple("Chunk", ["text", "source", "position", "parent_doc_id", "char_range"])


def chunk_recursive(
    text: str,
    source: str,
    parent_doc_id: str,
    size: int = 500,
    overlap: int = 80,
) -> list:
    """Pure function. Split `text` using a separator hierarchy and return Chunk records.

    The separator hierarchy you saw in agent-1: ["\\n\\n", "\\n", ". ", " ", ""].
    Walk the list — pick the first separator that lets you split into pieces
    that fit `size`. If a piece still doesn't fit, recurse with the next-finer
    separator. Last resort ("") is a hard character split.

    After splitting, add `overlap` characters of the previous chunk to the
    front of each chunk (i > 0). Populate every Chunk field; tests check them.
    """
    separators = ["\n\n", "\n", ". ", " ", ""]

    def split_with_separator(s, seps):
        if len(s) <= size:
            return [s]
        for sep in seps:
            if sep == "":
                return [s[i:i + size] for i in range(0, len(s), size)]
            if sep in s:
                parts = s.split(sep)
                rebuilt = []
                for p in parts:
                    if len(p) <= size:
                        rebuilt.append(p)
                    else:
                        rebuilt.extend(split_with_separator(p, seps[seps.index(sep) + 1:]))
                merged, buf = [], ""
                for p in rebuilt:
                    candidate = (buf + sep + p) if buf else p
                    if len(candidate) <= size:
                        buf = candidate
                    else:
                        if buf:
                            merged.append(buf)
                        buf = p
                if buf:
                    merged.append(buf)
                return merged
        return [s]

    raw_chunks = split_with_separator(text, separators)

    chunks = []
    cursor = 0
    for i, piece in enumerate(raw_chunks):
        if i > 0 and overlap > 0:
            prev_tail = raw_chunks[i - 1][-overlap:]
            piece_with_overlap = prev_tail + piece
        else:
            piece_with_overlap = piece
        start = text.find(piece, cursor)
        if start == -1:
            start = cursor
        end = start + len(piece)
        cursor = end
        chunks.append(Chunk(
            text=piece_with_overlap,
            source=source,
            position=i,
            parent_doc_id=parent_doc_id,
            char_range=(start, end),
        ))
    return chunks


def embed_texts(texts: list, dimensions: int = 512) -> "np.ndarray":
    """Call the Jina v3 embeddings API and return a numpy array of vectors.

    Copy from lesson-02/agent-1/main.py — same model, same dimensions,
    same JINA_API_KEY env var.
    """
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


def get_or_create_collection(path: str = COLLECTION_PATH, name: str = COLLECTION_NAME):
    """Return a persistent Chroma collection with cosine HNSW space.

    Idempotent: calling twice with the same path+name returns the same
    underlying collection (Chroma handles this — you just need to ask
    correctly). Pass `metadata={"hnsw:space": "cosine"}` on creation.
    """
    client = chromadb.PersistentClient(path=path)
    return client.get_or_create_collection(
        name,
        metadata={"hnsw:space": "cosine"},
    )


def ingest_faq(collection, faq_path: str) -> int:
    """Read the FAQ, chunk it, embed, add to the collection. Return chunk count.

    Idempotent: if `collection.count() > 0`, return that count without
    re-embedding (you've paid for the API call once already).

    Build the metadata dict per chunk so search results carry source,
    position, parent_doc_id, and char_range back out. Chroma metadata
    values must be scalars — flatten char_range into two ints if you have to.
    """
    if collection.count() > 0:
        return collection.count()

    text = Path(faq_path).read_text(encoding="utf-8")
    chunks = chunk_recursive(text, source=SOURCE_NAME, parent_doc_id=PARENT_DOC_ID)
    vectors = embed_texts([c.text for c in chunks])

    collection.add(
        ids=[f"{c.parent_doc_id}-{c.position}" for c in chunks],
        documents=[c.text for c in chunks],
        embeddings=vectors.tolist(),
        metadatas=[
            {
                "source": c.source,
                "parent_doc_id": c.parent_doc_id,
                "position": c.position,
                "char_start": c.char_range[0],
                "char_end": c.char_range[1],
            }
            for c in chunks
        ],
    )
    return len(chunks)


def query_faq(collection, query: str, top_k: int = 3) -> list:
    """Embed the query, run collection.query, return list of citation dicts.

    Each dict must have keys: score, text, source, position, char_range.
    `score` is whatever cosine value you choose to expose — be consistent
    (similarity is friendlier; distance is what Chroma gives you raw).
    Reconstruct char_range as a (start, end) tuple from the flattened
    metadata you stored in ingest_faq.
    """
    query_vec = embed_texts([query])[0].tolist()
    raw = collection.query(query_embeddings=[query_vec], n_results=top_k)

    docs = raw["documents"][0]
    dists = raw["distances"][0]
    metas = raw["metadatas"][0]

    return [
        {
            "score": 1.0 - float(dist),
            "text": doc,
            "source": meta["source"],
            "position": int(meta["position"]),
            "char_range": (int(meta["char_start"]), int(meta["char_end"])),
        }
        for doc, dist, meta in zip(docs, dists, metas)
    ]


def main():
    """CLI entry point. Argparse goes HERE, not at module top."""
    parser = argparse.ArgumentParser(description="Query the FAQ via recursive-chunk RAG.")
    parser.add_argument(
        "query",
        nargs="?",
        default="how do I cancel my account",
        help="Question to ask. Defaults to a cancellation query.",
    )
    parser.add_argument("--top", type=int, default=3, help="Number of hits to return.")
    args = parser.parse_args()

    if not os.environ.get("JINA_API_KEY"):
        print("Set JINA_API_KEY to run this.")
        sys.exit(0)

    collection = get_or_create_collection()
    n = ingest_faq(collection, str(FAQ_PATH))
    print(f"Collection has {n} chunks (loaded from disk if already ingested).\n")

    print(f"Query: {args.query!r}")
    results = query_faq(collection, args.query, top_k=args.top)
    for rank, hit in enumerate(results, start=1):
        snippet = hit["text"][:300].replace("\n", " ")
        print(
            f"\n{rank}. score={hit['score']:.3f}  "
            f"pos={hit['position']}  "
            f"range={hit['char_range']}  "
            f"[{hit['source']}]"
        )
        print(f"   {snippet}{'...' if len(hit['text']) > 300 else ''}")


if __name__ == "__main__":
    main()
