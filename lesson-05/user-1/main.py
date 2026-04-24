"""Lesson 5 challenge — Hybrid retrieval on the cooking RAG.

Spec contract:
    The test file's `from main import (...)` list is your interface contract.
    Every name listed there must exist as a module-level function with the
    exact signature described in its docstring. Read the tests BEFORE writing
    code.

What's already done for you (scaffolded, working):
    - Corpus loading from data/recipes/
    - Recursive chunking (500 chars, 80 overlap) — copied from lesson 4
    - Jina v3 embeddings (asymmetric passage/query)
    - Chroma persistent collection + idempotent ingestion
    - tokenize()                   — trivial, so no value in making you rewrite
    - search_dense(query, top_k)   — lesson-4 dense retrieval, reshaped to the
                                     (chunk_id, score) tuple contract

What YOU implement (this is the learning):
    - search_bm25(query, top_k)                      — BM25Okapi over all chunks
    - reciprocal_rank_fusion(ranked_lists, k)        — pure RRF fusion
    - search_hybrid(query, top_k, k_rrf)             — glue: dense + bm25 -> RRF

Important: keep heavy setup (Chroma client, Jina calls, BM25 index build) out
of module scope. Use lazy singletons via the `_get_*` helpers below so that
`import main` is side-effect-free and the tests can collect without API keys.
"""

import os
import string
from collections import defaultdict
from pathlib import Path

import chromadb
import requests
from rank_bm25 import BM25Okapi

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent / ".env")
except ImportError:
    pass


# ------------------------------------------------------------------
# Constants
# ------------------------------------------------------------------

HERE = Path(__file__).parent
RECIPES_DIR = HERE / "data" / "recipes"
CHROMA_PATH = str(HERE / "chroma_data")
COLLECTION_NAME = "recipes"

JINA_URL = "https://api.jina.ai/v1/embeddings"
JINA_MODEL = "jina-embeddings-v3"

DEFAULT_TOP_K = 5
DEFAULT_RRF_K = 20


# ------------------------------------------------------------------
# Tokenization — shared by BM25 (index + query)
# ------------------------------------------------------------------

_PUNCT = str.maketrans({c: " " for c in string.punctuation})


def tokenize(text: str) -> list[str]:
    """Whitespace split + lowercase + punctuation stripped.

    >>> tokenize("How long is the Bake-time, really?")
    ['how', 'long', 'is', 'the', 'bake', 'time', 'really']
    """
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
            "JINA_API_KEY is not set. Put it in this folder's .env file."
        )
    response = requests.post(
        JINA_URL,
        headers={
            "Authorization": f"Bearer {os.environ['JINA_API_KEY']}",
            "Content-Type": "application/json",
        },
        json={"model": JINA_MODEL, "task": task, "input": texts},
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


def _get_collection():
    """Return a populated Chroma collection, building it on first call."""
    global _collection
    if _collection is None:
        _collection = get_or_create_collection()
        recipes = load_recipes()
        ingest(_collection, recipes)
    return _collection


def _get_bm25_index():
    """Build the BM25 index once, pulled from whatever is in Chroma.

    We pull the corpus from Chroma (not from disk) so dense and BM25 are
    guaranteed to be indexing the EXACT same chunks — the same ids, same text.
    """
    global _bm25_index
    if _bm25_index is None:
        collection = _get_collection()
        data = collection.get()  # all ids + documents
        ids = data["ids"]
        documents = data["documents"]
        tokenized = [tokenize(doc) for doc in documents]
        _bm25_index = {
            "ids": ids,
            "documents": documents,
            "bm25": BM25Okapi(tokenized),  # defaults: k1=1.5, b=0.75
        }
    return _bm25_index


# ------------------------------------------------------------------
# Retrievers
# ------------------------------------------------------------------

def search_dense(query: str, top_k: int = DEFAULT_TOP_K) -> list[tuple[str, float]]:
    """Dense retrieval over Chroma.

    Returns a list of (chunk_id, similarity) tuples, descending by similarity.
    """
    collection = _get_collection()
    qvec = embed_query(query)
    result = collection.query(query_embeddings=[qvec], n_results=top_k)
    ids = result["ids"][0]
    distances = result["distances"][0]
    return [(cid, 1.0 - float(d)) for cid, d in zip(ids, distances)]


# =============================================================================
# === My Solution ===
# Original implementation, kept as the learning artifact. All 18 tests pass
# against this version. See === Clean Version === below for production refinements.
# =============================================================================

# def search_bm25(query: str, top_k: int = DEFAULT_TOP_K) -> list[tuple[str, float]]:
#     index = _get_bm25_index()
#     tokens = tokenize(query)
#     scores = index["bm25"].get_scores(tokens)
#     pairs = [(chunk_id, float(score)) for chunk_id, score in zip(index["ids"], scores)]
#     pairs.sort(key=lambda pair: pair[1], reverse=True)
#     return pairs[:top_k]


# def reciprocal_rank_fusion(
#     ranked_lists: list[list[str]],
#     k: int = DEFAULT_RRF_K,
# ) -> list[tuple[str, float]]:
#     scores: dict[str, float] = defaultdict(float)
#     for lst in ranked_lists:
#         for rank, chunk_id in enumerate(lst, start=1):
#             scores[chunk_id] += 1 / (k + rank)
#     return sorted(scores.items(), key=lambda pair: pair[1], reverse=True)


# def search_hybrid(
#     query: str,
#     top_k: int = DEFAULT_TOP_K,
#     k_rrf: int = DEFAULT_RRF_K,
# ) -> list[tuple[str, float]]:
#     dense_results = search_dense(query, top_k=top_k)
#     bm25_results = search_bm25(query, top_k=top_k)
#     dense_ids = [chunk_id for chunk_id, _ in dense_results]
#     bm25_ids = [chunk_id for chunk_id, _ in bm25_results]
#     fused = reciprocal_rank_fusion([dense_ids, bm25_ids], k=k_rrf)
#     return fused[:top_k]


# =============================================================================
# === Clean Version ===
# Improvements from the challenge review:
#   1. search_bm25: dropped the defensive `float(score)` cast. numpy.float64 is
#      a subclass of float — it passes isinstance(x, float) and all downstream
#      uses (comparison, arithmetic, JSON serialization). Cast was harmless but
#      unnecessary noise.
#   2. reciprocal_rank_fusion: unchanged. The `enumerate(lst, start=1)` +
#      defaultdict(float) combo is the idiomatic implementation — no refinement
#      needed.
#   3. search_hybrid: added an over-fetch factor. Now pulls top_k * OVERFETCH
#      from each retriever before fusing, then truncates to top_k at the end.
#      Rationale: if a doc is dense rank 7 + bm25 rank 1, it never reaches the
#      fuser when both retrievers only return top_k=5. Over-fetching gives RRF
#      a wider candidate pool — measurably helps on queries where both
#      retrievers disagree in their top-k (the "serves-four" regression in
#      this eval is exactly that shape). Production systems typically
#      over-fetch by 3x-10x; 3x is a sensible default.
# =============================================================================

HYBRID_OVERFETCH = 3


def search_bm25(query: str, top_k: int = DEFAULT_TOP_K) -> list[tuple[str, float]]:
    """BM25 lexical retrieval over all chunks.

    Returns a list of (chunk_id, bm25_score) tuples, descending by score.
    """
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
    """Reciprocal Rank Fusion — fuse multiple ranked id lists into one.

    Accumulates 1/(k + rank_position) per id per list (rank 1-indexed),
    then returns (id, fused_score) sorted descending. Scores from the
    original retrievers are intentionally discarded — only ranks matter.
    """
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
    """Hybrid retrieval: dense + BM25 fused with RRF.

    Over-fetches top_k * HYBRID_OVERFETCH from each retriever so RRF sees
    a wider candidate pool, then truncates to top_k after fusion.
    """
    fetch_k = top_k * HYBRID_OVERFETCH
    dense_ids = [chunk_id for chunk_id, _ in search_dense(query, top_k=fetch_k)]
    bm25_ids = [chunk_id for chunk_id, _ in search_bm25(query, top_k=fetch_k)]
    fused = reciprocal_rank_fusion([dense_ids, bm25_ids], k=k_rrf)
    return fused[:top_k]


# ------------------------------------------------------------------
# Demo CLI — show dense vs bm25 vs hybrid side-by-side
# ------------------------------------------------------------------

DEMO_QUERIES = [
    # The lesson-4 paraphrase failure — hybrid should rescue this.
    "how long should the noodle soup base simmer?",
    # A rare-word query — BM25 shines.
    "tell me about miso paste",
    # A heavy paraphrase — dense should shine.
    "I have raw chicken and yogurt in my fridge, what can I make?",
]


def _fmt_col(title, hits, score_fmt):
    lines = [title]
    for i, (cid, score) in enumerate(hits, start=1):
        lines.append(f"{i}. {cid} ({score_fmt.format(score)})")
    while len(lines) < DEFAULT_TOP_K + 1:
        lines.append("")
    return lines


def _print_three_columns(query, dense_hits, bm25_hits, hybrid_hits):
    print(f"\nQuery: {query!r}")
    print("=" * 90)
    dense_col = _fmt_col("Dense top-5:", dense_hits, "{:.3f}")
    bm25_col = _fmt_col("BM25 top-5:", bm25_hits, "{:.2f}")
    hybrid_col = _fmt_col("Hybrid (RRF) top-5:", hybrid_hits, "{:.4f}")
    width = 30
    for d, b, h in zip(dense_col, bm25_col, hybrid_col):
        print(f"{d:<{width}}{b:<{width}}{h:<{width}}")


def main():
    print("[setup] building collection + bm25 index (first run may take a moment)...")
    _get_bm25_index()  # forces both the collection build and bm25 build
    for query in DEMO_QUERIES:
        dense_hits = search_dense(query, top_k=DEFAULT_TOP_K)
        bm25_hits = search_bm25(query, top_k=DEFAULT_TOP_K)
        hybrid_hits = search_hybrid(query, top_k=DEFAULT_TOP_K)
        _print_three_columns(query, dense_hits, bm25_hits, hybrid_hits)
    print()


if __name__ == "__main__":
    main()
