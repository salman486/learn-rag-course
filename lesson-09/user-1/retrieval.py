"""Retrieval primitives for the support-ticket RAG (lesson 9 user-1).

Adapted from lesson 8 user-1: same dense / BM25 / RRF / hybrid stack. Two
changes for this lesson:

  - Jina rerank is REPLACED by a local cross-encoder (ms-marco-MiniLM-L-6-v2),
    so the second stage runs offline and we don't burn a remote-API call per
    query during the eval loop.
  - A new `listwise_rerank()` function wraps a Groq listwise call so the
    pipeline can OPTIONALLY stack an LLM rerank on top of the cross-encoder.
    Same RankGPT-style sliding window as lesson-09/agent-1.

Single Chroma collection — we are not comparing baseline vs contextual chunks
in this lesson; we're comparing baseline-rerank vs LLM-rerank on the same
corpus.
"""

from __future__ import annotations

import json
import os
import re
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

LOCAL_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
LISTWISE_LLM_MODEL = "llama-3.1-8b-instant"

RRF_K = 20
HYBRID_OVERFETCH = 3
RERANK_CANDIDATES = 15
TOP_K = 5

CHROMA_PATH = str(HERE / "chroma_data")
CHROMA_COLLECTION = "support_tickets"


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

def get_or_create_collection(path: str = CHROMA_PATH, name: str = CHROMA_COLLECTION):
    client = chromadb.PersistentClient(path=path)
    return client.get_or_create_collection(
        name=name,
        metadata={"hnsw:space": "cosine"},
    )


def ingest(collection, ids: list[str], documents: list[str], metadatas: list[dict]) -> int:
    """Idempotent: bail if collection already populated."""
    if collection.count() > 0:
        return 0
    if not ids:
        return 0
    vectors = embed_passages(documents)
    collection.add(ids=ids, embeddings=vectors, documents=documents, metadatas=metadatas)
    return len(ids)


def index_tickets(tickets: list[dict] | None = None):
    """Build (or re-open) the support-ticket Chroma collection."""
    if tickets is None:
        tickets = load_tickets()
    collection = get_or_create_collection()
    ids = [t["id"] for t in tickets]
    documents = [t["text"] for t in tickets]
    metadatas = [ticket_metadata(t) for t in tickets]
    ingest(collection, ids, documents, metadatas)
    return collection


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
# Cross-encoder rerank — pointwise local rerank
# ------------------------------------------------------------------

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
    top_k: int = TOP_K,
) -> list[tuple[str, float]]:
    """Pointwise: scores each (query, doc) pair alone. Cannot compare across docs."""
    if not candidates:
        return []
    model = _load_local_reranker()
    pairs = [[query, text] for (_id, text) in candidates]
    scores = model.predict(pairs)
    ranked = sorted(zip(candidates, scores), key=lambda p: p[1], reverse=True)[:top_k]
    return [(c[0], float(s)) for (c, s) in ranked]


# ------------------------------------------------------------------
# Listwise LLM rerank — RankGPT-style sliding window over Groq
# ------------------------------------------------------------------

DOC_TRUNCATE_CHARS = 300

LISTWISE_PROMPT = """You are a helpful assistant that ranks documents based on their relevance to a query.

Query: {query}

I will provide you with {n} documents, each indicated by a numerical identifier [].
Rank the documents based on their relevance to the query.

{docs_block}

Output the ranking from MOST relevant to LEAST relevant. The output format should be a comma-separated list of identifiers, like: [3] > [1] > [2] > [4]
Only output the ranking. Do not include explanations, scores, or any other text."""


def _groq_chat(prompt: str, temperature: float = 0.0) -> str:
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY not set")
    last_err: Exception | None = None
    for attempt in range(5):
        try:
            response = requests.post(
                GROQ_URL,
                headers={"Authorization": f"Bearer {api_key}"},
                json={
                    "model": LISTWISE_LLM_MODEL,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": temperature,
                },
                timeout=60,
            )
            if response.status_code == 429:
                retry_after = response.headers.get("retry-after")
                wait = float(retry_after) if retry_after else (5.0 * (attempt + 1))
                time.sleep(min(wait + 1.0, 30.0))
                continue
            response.raise_for_status()
            return response.json()["choices"][0]["message"]["content"].strip()
        except Exception as exc:
            last_err = exc
            time.sleep(2.0 + attempt)
    raise RuntimeError(f"Groq listwise rerank failed: {last_err}")


def _build_listwise_prompt(query: str, window: list[tuple[str, str]]) -> str:
    lines = []
    for i, (_id, text) in enumerate(window, start=1):
        truncated = text[:DOC_TRUNCATE_CHARS].replace("\n", " ").strip()
        lines.append(f"[{i}] {truncated}")
    return LISTWISE_PROMPT.format(query=query, n=len(window), docs_block="\n".join(lines))


_RANK_TOKEN = re.compile(r"\[(\d+)\]")


def _parse_permutation(response: str, n: int) -> list[int]:
    raw = [int(m.group(1)) for m in _RANK_TOKEN.finditer(response)]
    seen: set[int] = set()
    order: list[int] = []
    for r in raw:
        if 1 <= r <= n and r not in seen:
            seen.add(r)
            order.append(r)
    missing = [i for i in range(1, n + 1) if i not in seen]
    order.extend(missing)
    return order


def _rerank_window(query: str, candidates: list[tuple[str, str]]) -> list[tuple[str, str]]:
    if len(candidates) <= 1:
        return candidates
    prompt = _build_listwise_prompt(query, candidates)
    response = _groq_chat(prompt, temperature=0.0)
    perm = _parse_permutation(response, n=len(candidates))
    return [candidates[i - 1] for i in perm]


def listwise_rerank(
    query: str,
    candidates: list[tuple[str, str]],
    window_size: int = 10,
    stride: int = 5,
    top_k: int = TOP_K,
) -> list[tuple[str, str]]:
    """Sliding-window listwise rerank, end-to-front. Permutation only.

    Returns the top_k as (id, text) pairs. Mirrors lesson-09/agent-1 mechanics.
    """
    if not candidates:
        return []
    n = len(candidates)
    if n <= window_size:
        return _rerank_window(query, candidates)[:top_k]

    ranked = list(candidates)
    end = n
    while end > 0:
        start = max(0, end - window_size)
        window = ranked[start:end]
        reordered = _rerank_window(query, window)
        ranked[start:end] = reordered
        if start == 0:
            break
        end = max(window_size, end - stride)
        if end <= window_size:
            end = window_size
            window = ranked[0:end]
            reordered = _rerank_window(query, window)
            ranked[0:end] = reordered
            break
    return ranked[:top_k]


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


def hydrate_texts(collection, ids: list[str]) -> list[tuple[str, str]]:
    """(id, document_text) pairs for the requested ids, preserving input order."""
    if not ids:
        return []
    data = collection.get(ids=ids)
    text_by_id = {cid: doc for cid, doc in zip(data["ids"], data["documents"])}
    return [(cid, text_by_id[cid]) for cid in ids if cid in text_by_id]
