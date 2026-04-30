"""Lesson 8 — retrieval primitives, parameterized by collection.

Extends lesson-07's helpers so the same machinery powers four side-by-side
chunking strategies (naive, contextual, parent, late). Each strategy gets
its own Chroma collection at its own path; this module gives chunking_v2.py
the building blocks: embed/index/search/BM25, all keyed on (path, name).

Public surface:
    Document, Chunk dataclasses
    load_corpus, chunk_recursive, tokenize
    embed_passages, embed_query, embed_passages_late_chunking
    get_or_create_collection, ingest_chunks
    build_bm25_index, search_dense, search_bm25
    reciprocal_rank_fusion
"""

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
TECHNIQUES_DIR = HERE / "data" / "techniques"

JINA_EMBED_URL = "https://api.jina.ai/v1/embeddings"
JINA_EMBED_MODEL = "jina-embeddings-v3"

DEFAULT_TOP_K = 5
DEFAULT_RRF_K = 20


@dataclass
class Document:
    doc_id: str          # e.g. "maillard-reaction"
    source: str          # e.g. "maillard-reaction.md"
    corpus: str          # "recipes" or "techniques"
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
    """Load recipes + techniques as a unified document list."""
    docs: list[Document] = []
    for d, label in [(RECIPES_DIR, "recipes"), (TECHNIQUES_DIR, "techniques")]:
        for p in sorted(Path(d).glob("*.md")):
            docs.append(Document(
                doc_id=p.stem,
                source=p.name,
                corpus=label,
                text=p.read_text(encoding="utf-8"),
            ))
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


def _jina_embed(
    texts: list[str],
    task: str,
    late_chunking: bool = False,
) -> list[list[float]]:
    if not os.environ.get("JINA_API_KEY"):
        raise RuntimeError(
            "JINA_API_KEY is not set. Put it in this folder's .env "
            "(or fall back to lesson-04/agent-1/.env)."
        )
    payload: dict = {"model": JINA_EMBED_MODEL, "task": task, "input": texts}
    if late_chunking:
        payload["late_chunking"] = True
    response = requests.post(
        JINA_EMBED_URL,
        headers={
            "Authorization": f"Bearer {os.environ['JINA_API_KEY']}",
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=120,
    )
    response.raise_for_status()
    return [row["embedding"] for row in response.json()["data"]]


def embed_passages(texts: list[str]) -> list[list[float]]:
    return _jina_embed(texts, task="retrieval.passage")


def embed_query(query: str) -> list[float]:
    return _jina_embed([query], task="retrieval.query")[0]


def embed_passages_late_chunking(chunks: list[str]) -> list[list[float]]:
    """Late chunking: pass pre-split chunks; Jina concatenates internally,
    embeds the whole doc with full long-context attention, then mean-pools
    per chunk. Each returned vector "knows about" the whole document.

    Caller is responsible for keeping the order: returned[i] is the embedding
    of chunks[i], computed in the context of all the others.
    """
    return _jina_embed(chunks, task="retrieval.passage", late_chunking=True)


def get_or_create_collection(path: str, name: str):
    client = chromadb.PersistentClient(path=path)
    return client.get_or_create_collection(
        name=name,
        metadata={"hnsw:space": "cosine"},
    )


def ingest_chunks(collection, chunks: list[Chunk], embeddings: list[list[float]]) -> int:
    """Idempotent: bail if the collection already has data."""
    if collection.count() > 0:
        return 0
    if not chunks:
        return 0
    ids = [c.chunk_id for c in chunks]
    documents = [c.text for c in chunks]
    metadatas = []
    for c in chunks:
        meta = {
            "source": c.source,
            "doc_id": c.doc_id,
            "chunk_index": c.chunk_index,
        }
        meta.update(c.metadata)
        metadatas.append(meta)
    collection.add(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
    )
    return len(ids)


def build_bm25_index(collection) -> dict:
    """Build a BM25 index over a Chroma collection's stored documents.

    The contextual strategy stores `[CONTEXT] [CHUNK]` as the document so the
    BM25 index naturally picks up the prepended topic words too.
    """
    data = collection.get()
    ids = data["ids"]
    documents = data["documents"]
    tokenized = [tokenize(doc) for doc in documents]
    return {
        "ids": ids,
        "documents": documents,
        "bm25": BM25Okapi(tokenized) if tokenized else None,
    }


def search_dense(
    collection, query: str, top_k: int = DEFAULT_TOP_K,
) -> list[tuple[str, float]]:
    qvec = embed_query(query)
    result = collection.query(query_embeddings=[qvec], n_results=top_k)
    ids = result["ids"][0]
    distances = result["distances"][0]
    return [(cid, 1.0 - float(d)) for cid, d in zip(ids, distances)]


def search_bm25(
    bm25_index: dict, query: str, top_k: int = DEFAULT_TOP_K,
) -> list[tuple[str, float]]:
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
