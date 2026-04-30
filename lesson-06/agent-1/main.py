import json
import os
import string
import sys
import time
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


DATA_PATH = Path(__file__).parent / "data" / "tickets.json"
CHROMA_PATH = str(Path(__file__).parent / "chroma_data")
COLLECTION_NAME = "support_tickets"

JINA_EMBED_URL = "https://api.jina.ai/v1/embeddings"
JINA_EMBED_MODEL = "jina-embeddings-v3"

JINA_RERANK_URL = "https://api.jina.ai/v1/rerank"
JINA_RERANK_MODEL = "jina-reranker-v2-base-multilingual"

LOCAL_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

RRF_K = 20               # small-corpus tuning; default in papers is 60
HYBRID_OVERFETCH = 3     # over-fetch 3x from each retriever before fusion
RERANK_CANDIDATES = 15   # hybrid top-N passed to the reranker
TOP_K = 5


# ------------------------------------------------------------------
# Corpus loading
# ------------------------------------------------------------------

def load_tickets(path=DATA_PATH):
    with open(path, "r", encoding="utf-8") as f:
        tickets = json.load(f)
    for t in tickets:
        t["text"] = f"{t['title']}\n{t['body']}"
    return tickets


# ------------------------------------------------------------------
# Embeddings — Jina v3, asymmetric (passage vs query)
# ------------------------------------------------------------------

def _jina_embed(texts, task):
    if not os.environ.get("JINA_API_KEY"):
        raise RuntimeError(
            "JINA_API_KEY is not set. Put it in your shell or a .env file in this folder "
            "(or in ../../lesson-04/agent-1/.env — we fall back to that)."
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
# Dense retriever — Chroma + Jina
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
    metadatas = [{"title": t["title"], "error_code": t["error_code"], "sku": t["sku"]} for t in tickets]
    vectors = embed_passages(documents)

    collection.add(ids=ids, embeddings=vectors, documents=documents, metadatas=metadatas)
    return len(ids)


def search_dense(collection, query, k=TOP_K):
    qvec = embed_query(query)
    result = collection.query(query_embeddings=[qvec], n_results=k)
    hits = []
    for i in range(len(result["ids"][0])):
        distance = float(result["distances"][0][i])
        hits.append((result["ids"][0][i], 1.0 - distance))  # cosine similarity
    return hits


# ------------------------------------------------------------------
# BM25 retriever — rank_bm25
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

    def search(self, query, k=TOP_K):
        tokens = tokenize(query)
        scores = self.bm25.get_scores(tokens)
        ranked = sorted(
            zip(self.ids, scores),
            key=lambda pair: pair[1],
            reverse=True,
        )[:k]
        return [(tid, float(s)) for tid, s in ranked]


def search_bm25(index, query, k=TOP_K):
    return index.search(query, k=k)


# ------------------------------------------------------------------
# Reciprocal Rank Fusion
# ------------------------------------------------------------------

def reciprocal_rank_fusion(ranked_lists, k=RRF_K, top_k=TOP_K):
    fused_scores = {}
    for ranked in ranked_lists:
        for rank, (doc_id, _score) in enumerate(ranked, start=1):
            fused_scores[doc_id] = fused_scores.get(doc_id, 0.0) + 1.0 / (k + rank)

    ordered = sorted(fused_scores.items(), key=lambda pair: pair[1], reverse=True)
    return [(doc_id, score) for doc_id, score in ordered[:top_k]]


def search_hybrid(collection, bm25_index, query, k=TOP_K):
    # Over-fetch from each retriever so low-rank-but-relevant docs survive fusion.
    overfetch = k * HYBRID_OVERFETCH
    dense_hits = search_dense(collection, query, k=overfetch)
    bm25_hits = search_bm25(bm25_index, query, k=overfetch)
    return reciprocal_rank_fusion([dense_hits, bm25_hits], k=RRF_K, top_k=k)


# ------------------------------------------------------------------
# Rerankers — two flavors, same shape
# ------------------------------------------------------------------

def _id_to_text(tickets):
    return {t["id"]: t["text"] for t in tickets}


def jina_rerank(query, candidates, top_k=TOP_K):
    """Jina reranker v2 — hosted cross-encoder over HTTP.

    candidates: list of (doc_id, doc_text).
    Returns list of (doc_id, relevance_score) ordered by score desc.
    """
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
    return out


_LOCAL_RERANKER = None


def _load_local_reranker():
    """Lazy-load so dense-only and API-only runs don't pay the startup cost."""
    global _LOCAL_RERANKER
    if _LOCAL_RERANKER is None:
        from sentence_transformers import CrossEncoder  # noqa: PLC0415
        _LOCAL_RERANKER = CrossEncoder(LOCAL_RERANKER_MODEL)
    return _LOCAL_RERANKER


def local_rerank(query, candidates, top_k=TOP_K):
    """Local cross-encoder — ms-marco-MiniLM-L-6-v2 via sentence-transformers.

    First call downloads ~90 MB from HuggingFace. Set SKIP_LOCAL_RERANKER=1 to
    fall back gracefully if the download is blocked.
    """
    model = _load_local_reranker()
    pairs = [[query, text] for (_id, text) in candidates]
    scores = model.predict(pairs)  # raw logits, not calibrated to 0-1
    ranked = sorted(
        zip(candidates, scores),
        key=lambda pair: pair[1],
        reverse=True,
    )[:top_k]
    return [(c[0], float(s)) for (c, s) in ranked]


def search_hybrid_rerank_api(collection, bm25_index, id2text, query, k=TOP_K):
    # Hybrid gives a wide net; reranker refines the top.
    hybrid = search_hybrid(collection, bm25_index, query, k=RERANK_CANDIDATES)
    candidates = [(doc_id, id2text[doc_id]) for (doc_id, _s) in hybrid]
    return jina_rerank(query, candidates, top_k=k)


def search_hybrid_rerank_local(collection, bm25_index, id2text, query, k=TOP_K):
    hybrid = search_hybrid(collection, bm25_index, query, k=RERANK_CANDIDATES)
    candidates = [(doc_id, id2text[doc_id]) for (doc_id, _s) in hybrid]
    return local_rerank(query, candidates, top_k=k)


# ------------------------------------------------------------------
# Pretty printing — four-column side-by-side
# ------------------------------------------------------------------

def _format_column(title, hits, latency_ms, score_fmt, rows=TOP_K):
    header = f"{title}  [{latency_ms:.0f} ms]"
    lines = [header]
    for i, (doc_id, score) in enumerate(hits, start=1):
        lines.append(f"{i}. {doc_id} ({score_fmt.format(score)})")
    while len(lines) < rows + 1:
        lines.append("")
    return lines


def print_four_columns(query, dense, hybrid, api, local):
    """dense/hybrid/api/local are tuples of (hits, latency_ms)."""
    print(f"\nQuery: \"{query}\"")
    print("=" * 100)

    cols = [
        _format_column("Dense",          dense[0],  dense[1],  "{:.3f}"),
        _format_column("Hybrid (RRF)",   hybrid[0], hybrid[1], "{:.4f}"),
        _format_column("Hybrid+Rerank API",   api[0],    api[1],    "{:.3f}"),
        _format_column("Hybrid+Rerank Local", local[0],  local[1],  "{:+.2f}"),
    ]

    widths = [24, 24, 26, 26]
    for row in zip(*cols):
        print("".join(f"{cell:<{w}}" for cell, w in zip(row, widths)))


def _time_call(fn, *args, **kwargs):
    t0 = time.perf_counter()
    result = fn(*args, **kwargs)
    ms = (time.perf_counter() - t0) * 1000.0
    return result, ms


# ------------------------------------------------------------------
# Three engineered queries
# ------------------------------------------------------------------

QUERIES = [
    # Query A — reranker WINS. Paraphrased query where the right answer is
    # ticket-21 ("editor freezes on large attachments but never drops the
    # user") and the decoy is ticket-03 ("editor returns user to home on
    # large attachments" — i.e. a CRASH, not a freeze). Hybrid over-weights
    # the surface overlap with ticket-03 and ranks it at 1. The cross-encoder
    # reads the query and doc TOGETHER, picks up on "freeze but not crash",
    # and promotes ticket-21 to rank 1.
    "users see freeze but not crash when opening attachments",

    # Query B — reranker NEUTRAL. Strong lexical + semantic match on
    # ticket-11 (the ATLAS-7700 two-minute cold-power-on). Hybrid nails rank
    # 1 on its own. Reranker pays latency for no accuracy gain.
    "ATLAS-7700 unit takes two minutes to reach ready state on cold power-on",

    # Query C — GIGO. Nothing in the corpus is about Kubernetes autoscaling.
    # All 15 hybrid candidates are off-topic. Reranker scores all cluster
    # below 0.05 — a calibrated threshold would filter every result.
    "kubernetes pod autoscaler oscillating during traffic spikes",
]


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------

def main():
    try:
        tickets = load_tickets()
        id2text = _id_to_text(tickets)
        print(f"[load] {len(tickets)} tickets loaded from {DATA_PATH.name}")

        collection = get_or_create_collection()
        added = ingest_dense(collection, tickets)
        if added:
            print(f"[ingest] embedded {added} tickets into Chroma")
        else:
            print(f"[ingest] reusing existing Chroma collection ({collection.count()} docs)")

        bm25_index = BM25Index(tickets)
        print(f"[bm25] built in-memory index over {len(bm25_index.ids)} tickets")

        skip_local = os.environ.get("SKIP_LOCAL_RERANKER") == "1"
        if skip_local:
            print("[local] SKIP_LOCAL_RERANKER=1 set — local reranker column will be empty")
        else:
            print(f"[local] pre-loading {LOCAL_RERANKER_MODEL} (first run ~90 MB download)")
            try:
                _load_local_reranker()
            except Exception as e:
                print(f"[local] load failed ({e}) — skipping local reranker. "
                      f"Set SKIP_LOCAL_RERANKER=1 to silence this warning.")
                skip_local = True

        # Warm the index so latency numbers reflect steady state, not first-call
        # overhead (Chroma HNSW warm-up, Jina keep-alive, etc).
        print("[warm] priming the dense index and API keep-alive...")
        search_dense(collection, "warm up ignore me", k=TOP_K)

        for query in QUERIES:
            dense = _time_call(search_dense, collection, query, k=TOP_K)
            hybrid = _time_call(search_hybrid, collection, bm25_index, query, k=TOP_K)
            api = _time_call(search_hybrid_rerank_api, collection, bm25_index, id2text, query, k=TOP_K)
            if skip_local:
                local = ([], 0.0)
            else:
                local = _time_call(search_hybrid_rerank_local, collection, bm25_index, id2text, query, k=TOP_K)
            print_four_columns(query, dense, hybrid, api, local)

        print()
    except RuntimeError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)
    except requests.HTTPError as e:
        print(f"ERROR: Jina API request failed: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
