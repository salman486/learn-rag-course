"""Retrieval primitives — Jina v3 embeddings, Chroma, BM25, RRF, cross-encoder rerank."""

from __future__ import annotations

import os
import string
from collections import defaultdict
from dataclasses import dataclass, field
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

JINA_EMBED_URL = "https://api.jina.ai/v1/embeddings"
JINA_EMBED_MODEL = "jina-embeddings-v3"

LOCAL_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

DEFAULT_TOP_K = 5
DEFAULT_RRF_K = 20


@dataclass
class Document:
    doc_id: str
    source: str
    text: str


@dataclass
class Chunk:
    chunk_id: str
    text: str
    source: str
    doc_id: str
    chunk_index: int
    metadata: dict = field(default_factory=dict)


_PUNCT = str.maketrans({c: " " for c in string.punctuation})


def tokenize(text: str) -> list[str]:
    return text.lower().translate(_PUNCT).split()


def load_corpus() -> list[Document]:
    docs: list[Document] = []
    for p in sorted(RECIPES_DIR.glob("*.md")):
        docs.append(Document(doc_id=p.stem, source=p.name, text=p.read_text(encoding="utf-8")))
    return docs


def chunk_recursive(
    text: str,
    chunk_size: int = 500,
    overlap: int = 80,
    separators: list[str] | None = None,
) -> list[str]:
    if separators is None:
        separators = ["\n\n", "\n", ". ", " ", ""]

    def split_with_separator(s: str, seps: list[str]) -> list[str]:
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
        raise RuntimeError("JINA_API_KEY is not set.")
    response = requests.post(
        JINA_EMBED_URL,
        headers={"Authorization": f"Bearer {os.environ['JINA_API_KEY']}"},
        json={"model": JINA_EMBED_MODEL, "task": task, "input": texts},
        timeout=120,
    )
    response.raise_for_status()
    return [row["embedding"] for row in response.json()["data"]]


def embed_passages(texts: list[str], batch_size: int = 32) -> list[list[float]]:
    out = []
    for i in range(0, len(texts), batch_size):
        out.extend(_jina_embed(texts[i:i + batch_size], task="retrieval.passage"))
    return out


def embed_query(query: str) -> list[float]:
    return _jina_embed([query], task="retrieval.query")[0]


def get_or_create_collection(path: str, name: str):
    client = chromadb.PersistentClient(path=path)
    return client.get_or_create_collection(name=name, metadata={"hnsw:space": "cosine"})


def ingest_chunks(collection, chunks: list[Chunk], embeddings: list[list[float]]) -> int:
    if collection.count() > 0:
        return 0
    if not chunks:
        return 0
    ids = [c.chunk_id for c in chunks]
    documents = [c.text for c in chunks]
    metadatas = []
    for c in chunks:
        meta = {"source": c.source, "doc_id": c.doc_id, "chunk_index": c.chunk_index}
        meta.update(c.metadata)
        metadatas.append(meta)
    collection.add(ids=ids, documents=documents, embeddings=embeddings, metadatas=metadatas)
    return len(ids)


def build_bm25_index(collection) -> dict:
    data = collection.get()
    ids = data["ids"]
    documents = data["documents"]
    metadatas = data.get("metadatas") or [{} for _ in ids]
    tokenized = [tokenize(doc) for doc in documents]
    return {
        "ids": ids,
        "documents": documents,
        "metadatas": metadatas,
        "bm25": BM25Okapi(tokenized) if tokenized else None,
    }


def search_dense(collection, query: str, top_k: int = DEFAULT_TOP_K) -> list[tuple[str, float]]:
    qvec = embed_query(query)
    result = collection.query(query_embeddings=[qvec], n_results=top_k)
    ids = result["ids"][0]
    distances = result["distances"][0]
    return [(cid, 1.0 - float(d)) for cid, d in zip(ids, distances)]


def search_bm25(bm25_index: dict, query: str, top_k: int = DEFAULT_TOP_K) -> list[tuple[str, float]]:
    if bm25_index["bm25"] is None:
        return []
    tokens = tokenize(query)
    scores = bm25_index["bm25"].get_scores(tokens)
    pairs = list(zip(bm25_index["ids"], scores))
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


# Cross-encoder — pointwise local rerank (lesson 6 pattern, lazy loaded).
_LOCAL_RERANKER = None


def _load_local_reranker():
    global _LOCAL_RERANKER
    if _LOCAL_RERANKER is None:
        from sentence_transformers import CrossEncoder  # noqa: PLC0415
        _LOCAL_RERANKER = CrossEncoder(LOCAL_RERANKER_MODEL)
    return _LOCAL_RERANKER


def cross_encoder_rerank(
    query: str,
    candidates: list[tuple[str, str]],
    top_k: int = DEFAULT_TOP_K,
) -> list[tuple[str, float]]:
    """Pointwise: scores each (query, doc) pair alone. Cannot compare across docs."""
    if not candidates:
        return []
    model = _load_local_reranker()
    pairs = [[query, text] for (_id, text) in candidates]
    scores = model.predict(pairs)
    ranked = sorted(zip(candidates, scores), key=lambda pair: pair[1], reverse=True)[:top_k]
    return [(c[0], float(s)) for (c, s) in ranked]
