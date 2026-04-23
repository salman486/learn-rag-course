import os
import re
import sys
from collections import namedtuple
from pathlib import Path

import numpy as np
import requests

ESSAY_PATH = Path(__file__).parent / "data" / "essay.txt"
SOURCE_NAME = "cities-and-ambition.txt"
PARENT_DOC_ID = "pg-cities-001"
QUERY = "what makes a city ambitious"

Chunk = namedtuple("Chunk", ["text", "strategy", "position", "char_range", "source", "parent_doc_id"])


def embed_texts(texts, dimensions=512):
    response = requests.post(
        "https://api.jina.ai/v1/embeddings",
        headers={"Authorization": f"Bearer {os.environ['JINA_API_KEY']}"},
        json={
            "model": "jina-embeddings-v3",
            "input": texts,
            "dimensions": dimensions,
        },
        timeout=60,
    )
    response.raise_for_status()
    return np.array([item["embedding"] for item in response.json()["data"]])


def cosine_sim(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def chunk_fixed(text, size=500):
    chunks = []
    for i, start in enumerate(range(0, len(text), size)):
        piece = text[start:start + size]
        chunks.append(Chunk(
            text=piece,
            strategy="fixed",
            position=i,
            char_range=(start, start + len(piece)),
            source=SOURCE_NAME,
            parent_doc_id=PARENT_DOC_ID,
        ))
    return chunks


def chunk_recursive(text, size=500, overlap=80, separators=None):
    if separators is None:
        separators = ["\n\n", "\n", ". ", " ", ""]

    def split_with_separator(s, seps):
        # Pick the first separator that actually appears in s; otherwise fall through.
        if len(s) <= size:
            return [s]
        for sep in seps:
            if sep == "":
                # Last resort: hard character split.
                return [s[i:i + size] for i in range(0, len(s), size)]
            if sep in s:
                parts = s.split(sep)
                # Re-join recursively until each piece fits.
                rebuilt = []
                for p in parts:
                    if len(p) <= size:
                        rebuilt.append(p)
                    else:
                        rebuilt.extend(split_with_separator(p, seps[seps.index(sep) + 1:]))
                # Greedy merge back up to `size` so we don't end up with sentence-sized fragments.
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

    # Add overlap: prepend the tail of the previous chunk to each chunk.
    chunks = []
    cursor = 0
    for i, piece in enumerate(raw_chunks):
        if i > 0 and overlap > 0:
            prev_tail = raw_chunks[i - 1][-overlap:]
            piece_with_overlap = prev_tail + piece
        else:
            piece_with_overlap = piece
        # Locate the underlying piece in the original text for char_range bookkeeping.
        start = text.find(piece, cursor)
        if start == -1:
            start = cursor
        end = start + len(piece)
        cursor = end
        chunks.append(Chunk(
            text=piece_with_overlap,
            strategy="recursive",
            position=i,
            char_range=(start, end),
            source=SOURCE_NAME,
            parent_doc_id=PARENT_DOC_ID,
        ))
    return chunks


def chunk_semantic(text, percentile=90):
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    if len(sentences) < 2:
        return [Chunk(text, "semantic", 0, (0, len(text)), SOURCE_NAME, PARENT_DOC_ID)]

    sentence_vecs = embed_texts(sentences)

    distances = []
    for i in range(len(sentences) - 1):
        sim = cosine_sim(sentence_vecs[i], sentence_vecs[i + 1])
        distances.append(1.0 - sim)

    threshold = float(np.percentile(distances, percentile))
    # Try changing percentile to 80 — chunks get smaller. Try 99 — chunks get huge.

    chunks, current = [], [sentences[0]]
    cursor_start = text.find(sentences[0])
    for i, dist in enumerate(distances):
        if dist > threshold:
            joined = " ".join(current)
            start = text.find(joined[:30], cursor_start) if joined else cursor_start
            end = start + len(joined)
            chunks.append(Chunk(
                text=joined,
                strategy="semantic",
                position=len(chunks),
                char_range=(start, end),
                source=SOURCE_NAME,
                parent_doc_id=PARENT_DOC_ID,
            ))
            cursor_start = end
            current = []
        current.append(sentences[i + 1])

    if current:
        joined = " ".join(current)
        start = text.find(joined[:30], cursor_start) if joined else cursor_start
        end = start + len(joined)
        chunks.append(Chunk(
            text=joined,
            strategy="semantic",
            position=len(chunks),
            char_range=(start, end),
            source=SOURCE_NAME,
            parent_doc_id=PARENT_DOC_ID,
        ))
    return chunks


def summarize(strategy, chunks):
    sizes = [len(c.text) for c in chunks]
    print(f"  {strategy:<10}{len(chunks):>4} chunks   "
          f"mean {int(np.mean(sizes)):>4}c   "
          f"min {min(sizes):>4}c   max {max(sizes):>4}c")


def top_k(query_vec, chunks, chunk_vecs, k=3):
    scored = [(cosine_sim(query_vec, v), c) for v, c in zip(chunk_vecs, chunks)]
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[:k]


def print_top(strategy, top):
    print(f"\n--- TOP 3 :: {strategy} ---")
    for rank, (score, c) in enumerate(top, start=1):
        snippet = c.text[:300].replace("\n", " ")
        print(f"{rank}. score={score:.3f}  pos={c.position}  range={c.char_range}  ({c.strategy})")
        print(f"   {snippet}{'...' if len(c.text) > 300 else ''}")


def main():
    if not os.environ.get("JINA_API_KEY"):
        print("Set JINA_API_KEY to run this.")
        sys.exit(0)

    text = ESSAY_PATH.read_text(encoding="utf-8")
    paragraphs = [p for p in text.split("\n\n") if p.strip()]
    approx_tokens = len(text) // 4  # rough rule of thumb: 1 token ~= 4 chars

    print(f"Essay: {SOURCE_NAME}")
    print(f"  chars: {len(text)}   ~tokens: {approx_tokens}   paragraphs: {len(paragraphs)}\n")

    fixed_chunks = chunk_fixed(text, size=500)
    recursive_chunks = chunk_recursive(text, size=500, overlap=80)
    semantic_chunks = chunk_semantic(text, percentile=90)

    print("Chunk size distribution:")
    summarize("fixed",     fixed_chunks)
    summarize("recursive", recursive_chunks)
    summarize("semantic",  semantic_chunks)

    print(f"\nQuery: {QUERY!r}")
    query_vec = embed_texts([QUERY])[0]

    fixed_vecs     = embed_texts([c.text for c in fixed_chunks])
    recursive_vecs = embed_texts([c.text for c in recursive_chunks])
    semantic_vecs  = embed_texts([c.text for c in semantic_chunks])

    print_top("fixed",     top_k(query_vec, fixed_chunks,     fixed_vecs))
    print_top("recursive", top_k(query_vec, recursive_chunks, recursive_vecs))
    print_top("semantic",  top_k(query_vec, semantic_chunks,  semantic_vecs))

    print("\n--- Verdict ---")
    print("Read the three top-3 lists above. Which one would you hand to an LLM")
    print("to answer the query? That is the only metric that actually matters.")
    print()
    print("2026 reality check: in the Vecta benchmark (Feb 2026) recursive 512-token")
    print("scored ~69% on retrieval quality vs ~54% for semantic on real long docs.")
    print("Vectara's NAACL 2025 paper found the same pattern — semantic over-splits")
    print("into ~40-token fragments that score well in isolation but starve the LLM")
    print("of context. Recursive is the production default. Reach for semantic only")
    print("when your eval metrics tell you to.")


if __name__ == "__main__":
    main()
