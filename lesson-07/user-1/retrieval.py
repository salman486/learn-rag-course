"""Retrieval primitives — copied/adapted from lesson-06/agent-1.

What's new vs lesson 6:
  - Tickets carry richer metadata (category/tier/status/date in addition to
    error_code/sku). All scalar — Chroma will not accept lists.
  - search_dense and search_hybrid accept an optional `where` clause that the
    self-query layer will fill in.
  - Chunk dataclass + helpers so the calling code passes objects, not raw ids.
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
    load_dotenv(Path(__file__).parent.parent.parent / "lesson-06" / "agent-1" / ".env")
except ImportError:
    pass


DATA_PATH = Path(__file__).parent / "data" / "tickets.json"
CHROMA_PATH = str(Path(__file__).parent / "chroma_data")
COLLECTION_NAME = "support_tickets_v2"

JINA_EMBED_URL = "https://api.jina.ai/v1/embeddings"
JINA_EMBED_MODEL = "jina-embeddings-v3"

JINA_RERANK_URL = "https://api.jina.ai/v1/rerank"
JINA_RERANK_MODEL = "jina-reranker-v2-base-multilingual"

RRF_K = 20
HYBRID_OVERFETCH = 3
RERANK_CANDIDATES = 15
TOP_K = 5


@dataclass
class Chunk:
    id: str
    text: str
    metadata: dict
    score: float = 0.0

    def short(self) -> str:
        m = self.metadata
        return (
            f"{self.id}  [{m.get('category')}/{m.get('tier')}/{m.get('status')}/{m.get('date_str') or m.get('date')}]  "
            f"score={self.score:.3f}\n  {m.get('title','')}"
        )


# ------------------------------------------------------------------
# Corpus
# ------------------------------------------------------------------

def load_tickets(path=DATA_PATH):
    with open(path, "r", encoding="utf-8") as f:
        tickets = json.load(f)
    for t in tickets:
        t["text"] = f"{t['title']}\n{t['body']}"
    return tickets


def ticket_metadata(t: dict) -> dict:
    """Chroma metadata MUST be scalar (str / int / float / bool / None).

    Note on date: stored as int YYYYMMDD (e.g. 20260325), NOT as string.
    Chroma requires $gte/$lte operands to be numeric — string dates would
    not be filterable as ranges. The integer YYYYMMDD format preserves
    chronological ordering under integer comparison.
    """
    return {
        "title": t["title"],
        "category": t["category"],
        "tier": t["tier"],
        "status": t["status"],
        "date": int(t["date"].replace("-", "")),
        "date_str": t["date"],
        "error_code": t.get("error_code") or "",
        "sku": t.get("sku") or "",
    }


# ------------------------------------------------------------------
# Embeddings — Jina v3 asymmetric
# ------------------------------------------------------------------

def _jina_embed(texts, task):
    if not os.environ.get("JINA_API_KEY"):
        raise RuntimeError(
            "JINA_API_KEY is not set. Put it in ./env or fall back to "
            "../../lesson-06/agent-1/.env (we look there too)."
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

def get_or_create_collection(path=CHROMA_PATH, name=COLLECTION_NAME):
    client = chromadb.PersistentClient(path=path)
    return client.get_or_create_collection(
        name=name,
        metadata={"hnsw:space": "cosine"},
    )


def ingest_dense(collection, tickets):
    if collection.count() > 0:
        return 0
    ids = [t["id"] for t in tickets]
    documents = [t["text"] for t in tickets]
    metadatas = [ticket_metadata(t) for t in tickets]
    vectors = embed_passages(documents)
    collection.add(ids=ids, embeddings=vectors, documents=documents, metadatas=metadatas)
    return len(ids)


def search_dense(collection, query, k=TOP_K, where=None):
    qvec = embed_query(query)
    kwargs = {"query_embeddings": [qvec], "n_results": k}
    if where:
        kwargs["where"] = where
    result = collection.query(**kwargs)
    hits = []
    for i in range(len(result["ids"][0])):
        distance = float(result["distances"][0][i])
        hits.append((result["ids"][0][i], 1.0 - distance))
    return hits


# ------------------------------------------------------------------
# BM25
# ------------------------------------------------------------------

_PUNCT = str.maketrans({c: " " for c in string.punctuation})


def tokenize(text):
    return text.lower().translate(_PUNCT).split()


class BM25Index:
    def __init__(self, tickets):
        self.tickets = tickets
        self.ids = [t["id"] for t in tickets]
        self.tokenized = [tokenize(t["text"]) for t in tickets]
        self.bm25 = BM25Okapi(self.tokenized)

    def search(self, query, k=TOP_K, allowed_ids=None):
        tokens = tokenize(query)
        scores = self.bm25.get_scores(tokens)
        ranked = sorted(zip(self.ids, scores), key=lambda p: p[1], reverse=True)
        if allowed_ids is not None:
            allowed = set(allowed_ids)
            ranked = [r for r in ranked if r[0] in allowed]
        return [(tid, float(s)) for tid, s in ranked[:k]]


def search_bm25(index, query, k=TOP_K, allowed_ids=None):
    return index.search(query, k=k, allowed_ids=allowed_ids)


# ------------------------------------------------------------------
# RRF
# ------------------------------------------------------------------

def reciprocal_rank_fusion(ranked_lists, k=RRF_K, top_k=TOP_K):
    fused = {}
    for ranked in ranked_lists:
        for rank, (doc_id, _s) in enumerate(ranked, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (k + rank)
    ordered = sorted(fused.items(), key=lambda p: p[1], reverse=True)
    return [(doc_id, score) for doc_id, score in ordered[:top_k]]


def search_hybrid(collection, bm25_index, query, k=TOP_K, where=None):
    """Hybrid with optional metadata pre-filter.

    The filter is applied to BOTH retrievers:
      - Dense: pushed into Chroma's `where` (HNSW post-filter).
      - BM25: enumerate ids matching the filter via Chroma's get(), then
        restrict the BM25 result list to that allow-set.
    """
    overfetch = k * HYBRID_OVERFETCH
    allowed_ids = None
    if where:
        # Pull just the ids matching the filter — cheap, no embeddings touched.
        got = collection.get(where=where, include=[])
        allowed_ids = got["ids"]
        if not allowed_ids:
            return []
    dense_hits = search_dense(collection, query, k=overfetch, where=where)
    bm25_hits = search_bm25(bm25_index, query, k=overfetch, allowed_ids=allowed_ids)
    return reciprocal_rank_fusion([dense_hits, bm25_hits], k=RRF_K, top_k=k)


# ------------------------------------------------------------------
# Rerank
# ------------------------------------------------------------------

def jina_rerank(query, candidates, top_k=TOP_K):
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


def search_hybrid_rerank(collection, bm25_index, id2text, query, k=TOP_K, where=None):
    hybrid = search_hybrid(collection, bm25_index, query, k=RERANK_CANDIDATES, where=where)
    if not hybrid:
        return []
    candidates = [(doc_id, id2text[doc_id]) for (doc_id, _s) in hybrid]
    return jina_rerank(query, candidates, top_k=k)


# ------------------------------------------------------------------
# Hydration helpers
# ------------------------------------------------------------------

def build_id_index(tickets):
    return {t["id"]: t for t in tickets}


def hits_to_chunks(hits, id_index) -> list[Chunk]:
    out = []
    for (doc_id, score) in hits:
        t = id_index[doc_id]
        out.append(Chunk(id=doc_id, text=t["text"], metadata=ticket_metadata(t), score=score))
    return out


def time_call(fn, *args, **kwargs):
    t0 = time.perf_counter()
    result = fn(*args, **kwargs)
    return result, (time.perf_counter() - t0) * 1000.0
