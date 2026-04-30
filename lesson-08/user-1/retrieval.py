"""Retrieval primitives for lesson 8 user-1.

Same dense / BM25 / RRF / hybrid + Jina rerank stack as lesson 6/7. Two key
differences from lesson 7:

  - Two parallel collections live under different Chroma paths so baseline and
    contextual indexes coexist on disk: chroma_data_baseline/, chroma_data_contextual/.
  - The "document text" indexed for the contextual collection is
    `[prepended_context]\\n\\n[ticket_text]` — the same primitives below work
    transparently because they consume `documents` lists. Your contextual.py
    is responsible for producing those prepended documents; this file just
    indexes / queries whatever you store.
"""

from __future__ import annotations

import json
import os
import string
import time
from dataclasses import dataclass
from pathlib import Path

import chromadb
import requests
from rank_bm25 import BM25Okapi

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent / ".env")
    load_dotenv(Path(__file__).parent.parent.parent / "lesson-04" / "agent-1" / ".env")
except ImportError:
    pass


HERE = Path(__file__).parent
DATA_PATH = HERE / "data" / "tickets.json"

JINA_EMBED_URL = "https://api.jina.ai/v1/embeddings"
JINA_EMBED_MODEL = "jina-embeddings-v3"
JINA_RERANK_URL = "https://api.jina.ai/v1/rerank"
JINA_RERANK_MODEL = "jina-reranker-v2-base-multilingual"

RRF_K = 20
HYBRID_OVERFETCH = 3
RERANK_CANDIDATES = 15
TOP_K = 5

BASELINE_PATH = str(HERE / "chroma_data_baseline")
BASELINE_COLLECTION = "support_tickets_baseline"
CONTEXTUAL_PATH = str(HERE / "chroma_data_contextual")
CONTEXTUAL_COLLECTION = "support_tickets_contextual"


@dataclass
class Chunk:
    id: str
    text: str
    metadata: dict
    score: float = 0.0

    def short(self) -> str:
        m = self.metadata
        return (
            f"{self.id}  [{m.get('category')}/{m.get('tier')}/{m.get('status')}]  "
            f"score={self.score:.3f}\n  {m.get('title','')}"
        )


# ------------------------------------------------------------------
# Corpus
# ------------------------------------------------------------------

def load_tickets(path=DATA_PATH) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        tickets = json.load(f)
    for t in tickets:
        t["text"] = f"{t['title']}\n{t['body']}"
    return tickets


def ticket_metadata(t: dict, extra: dict | None = None) -> dict:
    """Chroma metadata MUST be scalar (str / int / float / bool / None)."""
    base = {
        "title": t["title"],
        "category": t["category"],
        "tier": t["tier"],
        "status": t["status"],
        "date": int(t["date"].replace("-", "")),
        "date_str": t["date"],
        "error_code": t.get("error_code") or "",
        "sku": t.get("sku") or "",
    }
    if extra:
        base.update(extra)
    return base


# ------------------------------------------------------------------
# Embeddings — Jina v3 asymmetric
# ------------------------------------------------------------------

def _jina_embed(texts, task):
    if not os.environ.get("JINA_API_KEY"):
        raise RuntimeError(
            "JINA_API_KEY is not set. Put it in ./env (symlinked to "
            "lesson-04/agent-1/.env)."
        )
    response = requests.post(
        JINA_EMBED_URL,
        headers={"Authorization": f"Bearer {os.environ['JINA_API_KEY']}"},
        json={"model": JINA_EMBED_MODEL, "task": task, "input": texts},
        timeout=60,
    )
    response.raise_for_status()
    return [item["embedding"] for item in response.json()["data"]]


def embed_passages(texts, batch_size=32):
    out = []
    for i in range(0, len(texts), batch_size):
        out.extend(_jina_embed(texts[i:i + batch_size], task="retrieval.passage"))
    return out


def embed_query(query):
    return _jina_embed([query], task="retrieval.query")[0]


# ------------------------------------------------------------------
# Chroma
# ------------------------------------------------------------------

def get_or_create_collection(path: str, name: str):
    client = chromadb.PersistentClient(path=path)
    return client.get_or_create_collection(
        name=name,
        metadata={"hnsw:space": "cosine"},
    )


def ingest(collection, ids: list[str], documents: list[str], metadatas: list[dict]) -> int:
    """Idempotent: bail if collection already populated.

    `documents` here is whatever text we want to embed — for baseline that's
    raw ticket text, for contextual that's `[CONTEXT]\\n\\n[TICKET]`.
    """
    if collection.count() > 0:
        return 0
    if not ids:
        return 0
    vectors = embed_passages(documents)
    collection.add(ids=ids, embeddings=vectors, documents=documents, metadatas=metadatas)
    return len(ids)


# ------------------------------------------------------------------
# BM25 — index over the same `documents` we ingested into Chroma
# ------------------------------------------------------------------

_PUNCT = str.maketrans({c: " " for c in string.punctuation})


def tokenize(text: str) -> list[str]:
    return text.lower().translate(_PUNCT).split()


class BM25Index:
    """BM25 over an aligned (ids, documents) pair — same documents Chroma has."""

    def __init__(self, ids: list[str], documents: list[str]):
        self.ids = ids
        self.documents = documents
        self.tokenized = [tokenize(doc) for doc in documents]
        self.bm25 = BM25Okapi(self.tokenized)

    def search(self, query: str, k: int = TOP_K) -> list[tuple[str, float]]:
        tokens = tokenize(query)
        scores = self.bm25.get_scores(tokens)
        ranked = sorted(zip(self.ids, scores), key=lambda p: p[1], reverse=True)
        return [(tid, float(s)) for tid, s in ranked[:k]]


def build_bm25_from_collection(collection) -> BM25Index:
    """Build BM25 directly from what's in the Chroma collection.

    This guarantees BM25 indexes the same text Chroma stores — for the
    contextual collection that's the `[CONTEXT] [TICKET]` document, so the
    keyword index naturally picks up the prepended context words too.
    """
    data = collection.get()
    return BM25Index(ids=data["ids"], documents=data["documents"])


# ------------------------------------------------------------------
# Search primitives
# ------------------------------------------------------------------

def search_dense(collection, query: str, k: int = TOP_K) -> list[tuple[str, float]]:
    qvec = embed_query(query)
    result = collection.query(query_embeddings=[qvec], n_results=k)
    hits = []
    for i in range(len(result["ids"][0])):
        distance = float(result["distances"][0][i])
        hits.append((result["ids"][0][i], 1.0 - distance))
    return hits


def search_bm25(index: BM25Index, query: str, k: int = TOP_K) -> list[tuple[str, float]]:
    return index.search(query, k=k)


def reciprocal_rank_fusion(
    ranked_lists: list[list[tuple[str, float]]],
    k: int = RRF_K,
    top_k: int = TOP_K,
) -> list[tuple[str, float]]:
    fused: dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, (doc_id, _s) in enumerate(ranked, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (k + rank)
    ordered = sorted(fused.items(), key=lambda p: p[1], reverse=True)
    return [(doc_id, score) for doc_id, score in ordered[:top_k]]


def search_hybrid(
    collection,
    bm25_index: BM25Index,
    query: str,
    k: int = TOP_K,
) -> list[tuple[str, float]]:
    overfetch = k * HYBRID_OVERFETCH
    dense_hits = search_dense(collection, query, k=overfetch)
    bm25_hits = search_bm25(bm25_index, query, k=overfetch)
    return reciprocal_rank_fusion([dense_hits, bm25_hits], k=RRF_K, top_k=k)


# ------------------------------------------------------------------
# Rerank — Jina cross-encoder, second stage
# ------------------------------------------------------------------

def jina_rerank(query: str, candidates: list[tuple[str, str]], top_k: int = TOP_K) -> list[tuple[str, float]]:
    if not os.environ.get("JINA_API_KEY"):
        raise RuntimeError("JINA_API_KEY is not set.")
    documents = [text for (_id, text) in candidates]
    response = requests.post(
        JINA_RERANK_URL,
        headers={"Authorization": f"Bearer {os.environ['JINA_API_KEY']}"},
        json={
            "model": JINA_RERANK_MODEL,
            "query": query,
            "documents": documents,
            "top_n": top_k,
        },
        timeout=60,
    )
    response.raise_for_status()
    out = []
    for r in response.json()["results"]:
        idx = r["index"]
        out.append((candidates[idx][0], float(r["relevance_score"])))
    return out[:top_k]


def search_hybrid_rerank(
    collection,
    bm25_index: BM25Index,
    query: str,
    k: int = TOP_K,
    n_candidates: int = RERANK_CANDIDATES,
) -> list[tuple[str, float]]:
    """Two-stage: hybrid over-fetch n_candidates → Jina rerank → top k.

    Uses the documents from the Chroma collection as the rerank input so the
    contextual pipeline naturally feeds [CONTEXT] [TICKET] to the reranker.
    """
    hybrid = search_hybrid(collection, bm25_index, query, k=n_candidates)
    if not hybrid:
        return []
    data = collection.get(ids=[doc_id for (doc_id, _) in hybrid])
    text_by_id = {d_id: doc for d_id, doc in zip(data["ids"], data["documents"])}
    candidates = [(doc_id, text_by_id.get(doc_id, "")) for (doc_id, _) in hybrid]
    return jina_rerank(query, candidates, top_k=k)


# ------------------------------------------------------------------
# Baseline pipeline — lesson-6 style, no contextual
# ------------------------------------------------------------------

def index_baseline(tickets: list[dict]):
    """Index raw ticket text — no LLM-generated context. The reference baseline."""
    collection = get_or_create_collection(BASELINE_PATH, BASELINE_COLLECTION)
    ids = [t["id"] for t in tickets]
    documents = [t["text"] for t in tickets]
    metadatas = [ticket_metadata(t) for t in tickets]
    ingest(collection, ids, documents, metadatas)
    return collection


# ------------------------------------------------------------------
# Hydration helpers
# ------------------------------------------------------------------

def build_id_index(tickets: list[dict]) -> dict[str, dict]:
    return {t["id"]: t for t in tickets}


def hits_to_chunks(hits: list[tuple[str, float]], id_index: dict[str, dict]) -> list[Chunk]:
    out = []
    for (doc_id, score) in hits:
        t = id_index[doc_id]
        out.append(Chunk(id=doc_id, text=t["text"], metadata=ticket_metadata(t), score=score))
    return out


def time_call(fn, *args, **kwargs):
    t0 = time.perf_counter()
    result = fn(*args, **kwargs)
    return result, (time.perf_counter() - t0) * 1000.0
