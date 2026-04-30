"""Lesson 6 challenge — Reranking on the cooking RAG.

Spec contract:
    The test file's `from main import (...)` list is your interface contract.
    Every name listed there must exist as a module-level function with the
    exact signature described in its docstring. Read tests/test_main.py BEFORE
    writing code.

What's already done (scaffolded, working — same code from lesson 5):
    - Corpus loading from data/recipes/
    - Recursive chunking (500 chars, 80 overlap)
    - Jina v3 embeddings (asymmetric passage/query)
    - Chroma persistent collection + idempotent ingestion
    - tokenize()
    - search_dense, search_bm25, reciprocal_rank_fusion, search_hybrid

What YOU implement (this is the learning):
    - search_hybrid_rerank(query, top_k) — two-stage: hybrid over-fetch -> Jina
      reranker -> top_k

The scaffolded retrievers all return list[tuple[str, float]] of (chunk_id, score).
search_hybrid_rerank returns list[tuple[Chunk, float]] — note the type change
from chunk_id strings to full Chunk objects. The eval and CLI both rely on
that shape, so don't drift from it.

Important: keep heavy setup (Chroma client, Jina calls, BM25 index build) out
of module scope. Use lazy singletons so `import main` is side-effect-free and
tests can collect without API keys.
"""

import argparse
import os
import string
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import chromadb
import requests
from rank_bm25 import BM25Okapi

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent / ".env")
    # Fallback: if no .env in this folder, try lesson-04/agent-1/.env
    # (same pattern Salman uses across lessons).
    if not os.environ.get("JINA_API_KEY"):
        fallback = Path(__file__).parent.parent.parent / "lesson-04" / "agent-1" / ".env"
        if fallback.exists():
            load_dotenv(fallback)
except ImportError:
    pass


# ------------------------------------------------------------------
# Constants
# ------------------------------------------------------------------

HERE = Path(__file__).parent
RECIPES_DIR = HERE / "data" / "recipes"
CHROMA_PATH = str(HERE / "chroma_data")
COLLECTION_NAME = "recipes"

JINA_EMBED_URL = "https://api.jina.ai/v1/embeddings"
JINA_EMBED_MODEL = "jina-embeddings-v3"

JINA_RERANK_URL = "https://api.jina.ai/v1/rerank"
JINA_RERANK_MODEL = "jina-reranker-v2-base-multilingual"

DEFAULT_TOP_K = 5
DEFAULT_RRF_K = 20
HYBRID_OVERFETCH = 3
RERANK_OVERFETCH = 15  # how many candidates hybrid fetches before reranking


# ------------------------------------------------------------------
# Chunk dataclass — replaces the (chunk_id, score) tuple shape for the
# rerank stage, because the reranker needs the actual text and we want
# to return source metadata to the caller.
# ------------------------------------------------------------------

@dataclass
class Chunk:
    chunk_id: str          # e.g. "miso-ramen::003"
    text: str              # full chunk text
    source: str            # filename, e.g. "miso-ramen.md"
    recipe_id: str         # e.g. "miso-ramen"
    chunk_index: int       # which chunk within the recipe (0-based)


# ------------------------------------------------------------------
# Tokenization — shared by BM25 (index + query)
# ------------------------------------------------------------------

_PUNCT = str.maketrans({c: " " for c in string.punctuation})


def tokenize(text: str) -> list[str]:
    """Whitespace split + lowercase + punctuation stripped."""
    return text.lower().translate(_PUNCT).split()


# ------------------------------------------------------------------
# Corpus loading
# ------------------------------------------------------------------

def load_recipes(recipes_dir=RECIPES_DIR) -> list[dict]:
    """Load every `*.md` file under `recipes_dir`."""
    paths = sorted(Path(recipes_dir).glob("*.md"))
    recipes = []
    for p in paths:
        recipes.append({
            "recipe_id": p.stem,
            "source": p.name,
            "text": p.read_text(encoding="utf-8"),
        })
    return recipes


# ------------------------------------------------------------------
# Chunking — copied verbatim from lesson 4
# ------------------------------------------------------------------

def chunk_recursive(
    text: str,
    chunk_size: int = 500,
    overlap: int = 80,
    separators: list[str] = None,
) -> list[str]:
    """Recursive character chunking with greedy merge + overlap."""
    if separators is None:
        separators = ["\n\n", "\n", ". ", " ", ""]

    def split_with_separator(s, seps):
        if len(s) <= chunk_size:
            return [s]
        for idx, sep in enumerate(seps):
            if sep == "":
                return [s[i:i + chunk_size] for i in range(0, len(s), chunk_size)]
            if sep in s:
                parts = s.split(sep)
                rebuilt = []
                for p in parts:
                    if len(p) <= chunk_size:
                        rebuilt.append(p)
                    else:
                        rebuilt.extend(split_with_separator(p, seps[idx + 1:]))
                merged, buf = [], ""
                for p in rebuilt:
                    candidate = (buf + sep + p) if buf else p
                    if len(candidate) <= chunk_size:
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
    for i, piece in enumerate(raw_chunks):
        if i > 0 and overlap > 0:
            prev_tail = raw_chunks[i - 1][-overlap:]
            piece = prev_tail + piece
        if piece.strip():
            chunks.append(piece)
    return chunks


# ------------------------------------------------------------------
# Jina v3 embeddings (asymmetric)
# ------------------------------------------------------------------

def _jina_embed(texts: list[str], task: str) -> list[list[float]]:
    if not os.environ.get("JINA_API_KEY"):
        raise RuntimeError(
            "JINA_API_KEY is not set. Put it in this folder's .env file "
            "(or in lesson-04/agent-1/.env as a fallback)."
        )
    response = requests.post(
        JINA_EMBED_URL,
        headers={
            "Authorization": f"Bearer {os.environ['JINA_API_KEY']}",
            "Content-Type": "application/json",
        },
        json={"model": JINA_EMBED_MODEL, "task": task, "input": texts},
        timeout=60,
    )
    response.raise_for_status()
    return [row["embedding"] for row in response.json()["data"]]


def embed_passages(texts: list[str]) -> list[list[float]]:
    return _jina_embed(texts, task="retrieval.passage")


def embed_query(query: str) -> list[float]:
    return _jina_embed([query], task="retrieval.query")[0]


# ------------------------------------------------------------------
# Chroma — persistent collection + idempotent ingestion
# ------------------------------------------------------------------

def get_or_create_collection(path=CHROMA_PATH, name=COLLECTION_NAME):
    client = chromadb.PersistentClient(path=path)
    return client.get_or_create_collection(
        name=name,
        metadata={"hnsw:space": "cosine"},
    )


def ingest(collection, recipes: list[dict]) -> int:
    """Chunk, embed, add every recipe to the collection. Idempotent."""
    if collection.count() > 0:
        return 0

    ids, documents, embeddings, metadatas = [], [], [], []
    total = 0
    for recipe in recipes:
        text = recipe["text"]
        chunks = chunk_recursive(text)
        if not chunks:
            continue
        chunk_embeddings = embed_passages(chunks)
        cursor = 0
        for idx, chunk in enumerate(chunks):
            probe = chunk.lstrip()[:40]
            start = text.find(probe, cursor) if probe else cursor
            if start == -1:
                start = cursor
            end = start + len(chunk)
            cursor = max(cursor, end - 1)

            ids.append(f"{recipe['recipe_id']}::{idx:03d}")
            documents.append(chunk)
            embeddings.append(chunk_embeddings[idx])
            metadatas.append({
                "source": recipe["source"],
                "recipe_id": recipe["recipe_id"],
                "chunk_index": idx,
                "char_start": start,
                "char_end": end,
            })
            total += 1

    if ids:
        collection.add(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )
    return total


# ------------------------------------------------------------------
# Lazy singletons — so `import main` has zero side effects
# ------------------------------------------------------------------

_collection = None
_bm25_index = None  # {"ids": [...], "bm25": BM25Okapi, "documents": [...]}
_chunk_lookup = None  # {chunk_id: Chunk}


def _get_collection():
    """Return a populated Chroma collection, building it on first call."""
    global _collection
    if _collection is None:
        _collection = get_or_create_collection()
        recipes = load_recipes()
        ingest(_collection, recipes)
    return _collection


def _get_bm25_index():
    """Build the BM25 index once, pulled from whatever is in Chroma."""
    global _bm25_index
    if _bm25_index is None:
        collection = _get_collection()
        data = collection.get()
        ids = data["ids"]
        documents = data["documents"]
        tokenized = [tokenize(doc) for doc in documents]
        _bm25_index = {
            "ids": ids,
            "documents": documents,
            "bm25": BM25Okapi(tokenized),
        }
    return _bm25_index


def _get_chunk_lookup() -> dict[str, Chunk]:
    """Map chunk_id -> Chunk dataclass, built once from the Chroma collection.

    The reranker needs the chunk text to send to Jina, plus the metadata
    (source, recipe_id) to surface back to the caller. This builds a
    Chunk object for every id in the collection so the rerank stage
    doesn't have to re-query Chroma per chunk.
    """
    global _chunk_lookup
    if _chunk_lookup is None:
        collection = _get_collection()
        data = collection.get()
        lookup = {}
        for cid, doc, meta in zip(data["ids"], data["documents"], data["metadatas"]):
            lookup[cid] = Chunk(
                chunk_id=cid,
                text=doc,
                source=meta["source"],
                recipe_id=meta["recipe_id"],
                chunk_index=meta["chunk_index"],
            )
        _chunk_lookup = lookup
    return _chunk_lookup


# ------------------------------------------------------------------
# Stage-1 retrievers (scaffolded, identical to lesson 5)
# ------------------------------------------------------------------

def search_dense(query: str, top_k: int = DEFAULT_TOP_K) -> list[tuple[str, float]]:
    """Dense retrieval over Chroma.

    Returns list of (chunk_id, similarity), descending.
    """
    collection = _get_collection()
    qvec = embed_query(query)
    result = collection.query(query_embeddings=[qvec], n_results=top_k)
    ids = result["ids"][0]
    distances = result["distances"][0]
    return [(cid, 1.0 - float(d)) for cid, d in zip(ids, distances)]


def search_bm25(query: str, top_k: int = DEFAULT_TOP_K) -> list[tuple[str, float]]:
    """BM25 lexical retrieval over all chunks. (chunk_id, score) descending."""
    index = _get_bm25_index()
    tokens = tokenize(query)
    scores = index["bm25"].get_scores(tokens)
    pairs = list(zip(index["ids"], scores))
    pairs.sort(key=lambda pair: pair[1], reverse=True)
    return pairs[:top_k]


def reciprocal_rank_fusion(
    ranked_lists: list[list[str]],
    k: int = DEFAULT_RRF_K,
) -> list[tuple[str, float]]:
    """RRF fusion: sum 1/(k + rank) across lists, sort descending."""
    scores: dict[str, float] = defaultdict(float)
    for lst in ranked_lists:
        for rank, chunk_id in enumerate(lst, start=1):
            scores[chunk_id] += 1 / (k + rank)
    return sorted(scores.items(), key=lambda pair: pair[1], reverse=True)


def search_hybrid(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    k_rrf: int = DEFAULT_RRF_K,
) -> list[tuple[str, float]]:
    """Hybrid retrieval: dense + BM25 fused with RRF, with HYBRID_OVERFETCH."""
    fetch_k = top_k * HYBRID_OVERFETCH
    dense_ids = [chunk_id for chunk_id, _ in search_dense(query, top_k=fetch_k)]
    bm25_ids = [chunk_id for chunk_id, _ in search_bm25(query, top_k=fetch_k)]
    fused = reciprocal_rank_fusion([dense_ids, bm25_ids], k=k_rrf)
    return fused[:top_k]


# =============================================================================
# Stage-2: RERANK (this is what you implement)
# =============================================================================

def search_hybrid_rerank(
    query: str,
    top_k: int = DEFAULT_TOP_K,
) -> list[tuple[Chunk, float]]:
    """Two-stage retrieval: hybrid (top-N over-fetch) -> Jina reranker -> top_k.

    Args:
        query: user question.
        top_k: final number of chunks to return after reranking.

    Returns:
        list of (Chunk, rerank_score) tuples, sorted descending by score,
        length top_k.

    Implementation hints:
    - Over-fetch from hybrid first. RERANK_OVERFETCH=15 is the default — bigger
      isn't always better (cost grows linearly with candidate count and the
      reranker has diminishing returns past ~20 docs on small corpora).
    - Call the Jina rerank API at https://api.jina.ai/v1/rerank
      Model: "jina-reranker-v2-base-multilingual"
      Request body: {"model": ..., "query": ..., "documents": [...], "top_n": ...}
      Response: {"results": [{"index": int, "relevance_score": float}, ...]}
    - The `index` in the response is into your candidate list, NOT a chunk_id.
      Map indices back to Chunk objects via _get_chunk_lookup().
    - If JINA_API_KEY is missing, raise RuntimeError with a clear message.
      Same fail-loud pattern as _jina_embed above.
    - Note the return type change: scaffolded retrievers return (chunk_id, float);
      this returns (Chunk, float). The eval and CLI both rely on that.

    Steps (pseudo this first, then code):
        1. Use search_hybrid to get RERANK_OVERFETCH candidate chunk_ids.
        2. Look up Chunk objects for each candidate (_get_chunk_lookup()).
        3. POST to JINA_RERANK_URL with the candidate texts.
        4. Parse the response: it gives you indices into your candidate list
           sorted by relevance, plus a score per result.
        5. Map indices back to the Chunk objects you already have.
        6. Return the first top_k as (Chunk, score) tuples.
    """
    if not os.environ.get("JINA_API_KEY"):
        raise RuntimeError(
            "JINA_API_KEY is not set. Put it in this folder's .env file "
            "(or in lesson-04/agent-1/.env as a fallback)."
        )

    candidates = search_hybrid(query, top_k=RERANK_OVERFETCH)
    chunk_lookup = _get_chunk_lookup()
    candidate_chunks = [chunk_lookup[cid] for cid, _ in candidates]
    candidate_texts = [chunk.text for chunk in candidate_chunks]

    response = requests.post(
        JINA_RERANK_URL,
        headers={
            "Authorization": f"Bearer {os.environ['JINA_API_KEY']}",
            "Content-Type": "application/json",
        },
        json={
            "model": JINA_RERANK_MODEL,
            "query": query,
            "documents": candidate_texts,
            "top_n": top_k,
        },
        timeout=60,
    )
    response.raise_for_status()

    return [
        (candidate_chunks[result["index"]], result["relevance_score"])
        for result in response.json()["results"]
    ][:top_k]


# ------------------------------------------------------------------
# Demo CLI — query a single mode
# ------------------------------------------------------------------

def _format_dense_or_hybrid(hits, chunk_lookup):
    """Format (chunk_id, score) tuples for display."""
    lines = []
    for i, (cid, score) in enumerate(hits, start=1):
        chunk = chunk_lookup.get(cid)
        source = chunk.source if chunk else "?"
        lines.append(f"  {i}. [{source}] {cid} (score={score:.4f})")
    return "\n".join(lines)


def _format_rerank(hits):
    """Format (Chunk, score) tuples for display."""
    lines = []
    for i, (chunk, score) in enumerate(hits, start=1):
        lines.append(f"  {i}. [{chunk.source}] {chunk.chunk_id} (score={score:.4f})")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(
        description="Cooking RAG retrieval demo — pick a mode."
    )
    parser.add_argument("query", nargs="?", help="The question to retrieve for.")
    parser.add_argument(
        "--mode",
        choices=["dense", "hybrid", "rerank"],
        default="hybrid",
        help="Which retrieval pipeline to run (default: hybrid).",
    )
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    args = parser.parse_args()

    if not args.query:
        parser.error("Provide a query. Example: python main.py 'how long do I bake the lasagna?' --mode rerank")

    print(f"[setup] building collection + bm25 index...")
    _get_bm25_index()
    chunk_lookup = _get_chunk_lookup()

    print(f"\nQuery: {args.query!r}")
    print(f"Mode:  {args.mode}")
    print("=" * 80)

    t0 = time.perf_counter()
    if args.mode == "dense":
        hits = search_dense(args.query, top_k=args.top_k)
        rendered = _format_dense_or_hybrid(hits, chunk_lookup)
    elif args.mode == "hybrid":
        hits = search_hybrid(args.query, top_k=args.top_k)
        rendered = _format_dense_or_hybrid(hits, chunk_lookup)
    elif args.mode == "rerank":
        hits = search_hybrid_rerank(args.query, top_k=args.top_k)
        rendered = _format_rerank(hits)
    elapsed_ms = (time.perf_counter() - t0) * 1000

    print(rendered)
    print(f"\nLatency: {elapsed_ms:.1f} ms")


if __name__ == "__main__":
    main()
