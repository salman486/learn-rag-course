"""Lesson 7 — retrieval primitives.

Carved out of lesson 6 with the rerank stage stripped. Reranking happens
after retrieval; this lesson works at the QUERY layer, before retrieval.

Public surface:
    Chunk dataclass
    load_recipes, chunk_recursive
    embed_passages, embed_query
    get_or_create_collection, ingest
    tokenize
    search_dense, search_dense_with_embedding, search_bm25
    reciprocal_rank_fusion, search_hybrid
    retrieve_chunks
    HYBRID_OVERFETCH (constant — exposed so query_understanding can re-fan-out)
"""

import os
import string
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import chromadb
import requests
from rank_bm25 import BM25Okapi

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent / ".env")
    if not os.environ.get("JINA_API_KEY") or not os.environ.get("GROQ_API_KEY"):
        fallback = Path(__file__).parent.parent.parent / "lesson-04" / "agent-1" / ".env"
        if fallback.exists():
            load_dotenv(fallback)
except ImportError:
    pass


HERE = Path(__file__).parent
RECIPES_DIR = HERE / "data" / "recipes"
CHROMA_PATH = str(HERE / "chroma_data")
COLLECTION_NAME = "recipes"

JINA_EMBED_URL = "https://api.jina.ai/v1/embeddings"
JINA_EMBED_MODEL = "jina-embeddings-v3"

DEFAULT_TOP_K = 5
DEFAULT_RRF_K = 20
HYBRID_OVERFETCH = 3


@dataclass
class Chunk:
    chunk_id: str
    text: str
    source: str
    recipe_id: str
    chunk_index: int


_PUNCT = str.maketrans({c: " " for c in string.punctuation})


def tokenize(text: str) -> list[str]:
    return text.lower().translate(_PUNCT).split()


def load_recipes(recipes_dir=RECIPES_DIR) -> list[dict]:
    paths = sorted(Path(recipes_dir).glob("*.md"))
    recipes = []
    for p in paths:
        recipes.append({
            "recipe_id": p.stem,
            "source": p.name,
            "text": p.read_text(encoding="utf-8"),
        })
    return recipes


def chunk_recursive(
    text: str,
    chunk_size: int = 500,
    overlap: int = 80,
    separators: list[str] = None,
) -> list[str]:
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


def _jina_embed(texts: list[str], task: str) -> list[list[float]]:
    if not os.environ.get("JINA_API_KEY"):
        raise RuntimeError(
            "JINA_API_KEY is not set. Put it in this folder's .env "
            "(or fall back to lesson-04/agent-1/.env)."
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


def get_or_create_collection(path=CHROMA_PATH, name=COLLECTION_NAME):
    client = chromadb.PersistentClient(path=path)
    return client.get_or_create_collection(
        name=name,
        metadata={"hnsw:space": "cosine"},
    )


def ingest(collection, recipes: list[dict]) -> int:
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


_collection = None
_bm25_index = None
_chunk_lookup = None


def _get_collection():
    global _collection
    if _collection is None:
        _collection = get_or_create_collection()
        recipes = load_recipes()
        ingest(_collection, recipes)
    return _collection


def _get_bm25_index():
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


def retrieve_chunks(chunk_ids: list[str]) -> list[Chunk]:
    """Hydrate chunk_ids back into Chunk dataclasses."""
    lookup = _get_chunk_lookup()
    return [lookup[cid] for cid in chunk_ids if cid in lookup]


def search_dense(query: str, top_k: int = DEFAULT_TOP_K) -> list[tuple[str, float]]:
    qvec = embed_query(query)
    return search_dense_with_embedding(qvec, top_k=top_k)


def search_dense_with_embedding(
    embedding: list[float], top_k: int = DEFAULT_TOP_K,
) -> list[tuple[str, float]]:
    """Dense retrieval skipping the embed step — caller already has a vector.

    HyDE uses this: it embeds a hypothetical answer paragraph (passage task)
    instead of the literal user query, and feeds that vector here directly.
    """
    collection = _get_collection()
    result = collection.query(query_embeddings=[embedding], n_results=top_k)
    ids = result["ids"][0]
    distances = result["distances"][0]
    return [(cid, 1.0 - float(d)) for cid, d in zip(ids, distances)]


def search_bm25(query: str, top_k: int = DEFAULT_TOP_K) -> list[tuple[str, float]]:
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
    fetch_k = top_k * HYBRID_OVERFETCH
    dense_ids = [chunk_id for chunk_id, _ in search_dense(query, top_k=fetch_k)]
    bm25_ids = [chunk_id for chunk_id, _ in search_bm25(query, top_k=fetch_k)]
    fused = reciprocal_rank_fusion([dense_ids, bm25_ids], k=k_rrf)
    return fused[:top_k]
