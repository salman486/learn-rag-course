import json
import os
import string
import sys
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

JINA_URL = "https://api.jina.ai/v1/embeddings"
JINA_MODEL = "jina-embeddings-v3"

RRF_K = 20  # small-corpus tuning; default in papers is 60
TOP_K = 5


# ------------------------------------------------------------------
# Corpus loading
# ------------------------------------------------------------------

def load_tickets(path=DATA_PATH):
    with open(path, "r", encoding="utf-8") as f:
        tickets = json.load(f)
    for t in tickets:
        # Keep the indexed text purely natural — title + body.
        # Error codes and SKUs live only where the writer actually mentioned
        # them in the body. This is realistic AND it's what makes the
        # dense-vs-BM25 split visible: rare tokens only appear once or twice.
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
        JINA_URL,
        headers={"Authorization": f"Bearer {os.environ['JINA_API_KEY']}"},
        json={"model": JINA_MODEL, "task": task, "input": texts},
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
        hits.append({
            "id": result["ids"][0][i],
            "score": 1.0 - distance,  # cosine similarity
        })
    return hits


# ------------------------------------------------------------------
# BM25 retriever — rank_bm25
# ------------------------------------------------------------------

_PUNCT = str.maketrans({c: " " for c in string.punctuation})


def tokenize(text):
    # Simple whitespace + lowercase + strip punctuation.
    # Production systems reach for stemmers (Porter, Snowball) or subword
    # tokenizers; we keep it plain so the teaching surface stays small.
    return text.lower().translate(_PUNCT).split()


class BM25Index:
    def __init__(self, tickets):
        self.tickets = tickets
        self.ids = [t["id"] for t in tickets]
        self.tokenized = [tokenize(t["text"]) for t in tickets]
        self.bm25 = BM25Okapi(self.tokenized)  # defaults: k1=1.5, b=0.75

    def search(self, query, k=TOP_K):
        tokens = tokenize(query)
        scores = self.bm25.get_scores(tokens)
        ranked = sorted(
            zip(self.ids, scores),
            key=lambda pair: pair[1],
            reverse=True,
        )[:k]
        return [{"id": tid, "score": float(s)} for tid, s in ranked]


def search_bm25(index, query, k=TOP_K):
    return index.search(query, k=k)


# ------------------------------------------------------------------
# Reciprocal Rank Fusion — the heart of hybrid
# ------------------------------------------------------------------

def reciprocal_rank_fusion(ranked_lists, k=RRF_K, top_k=TOP_K):
    """Fuse multiple ranked lists into one.

    For each document, sum 1 / (k + rank) across every list it appears in.
    Only ranks matter — the original scores are discarded, so we can mix
    a dense cosine similarity (0..1) with a BM25 score (unbounded) without
    any calibration.
    """
    fused_scores = {}
    for ranked in ranked_lists:
        for rank, hit in enumerate(ranked, start=1):
            doc_id = hit["id"]
            fused_scores[doc_id] = fused_scores.get(doc_id, 0.0) + 1.0 / (k + rank)

    ordered = sorted(fused_scores.items(), key=lambda pair: pair[1], reverse=True)
    return [{"id": doc_id, "score": score} for doc_id, score in ordered[:top_k]]


def search_hybrid(collection, bm25_index, query, k=TOP_K):
    dense_hits = search_dense(collection, query, k=k)
    bm25_hits = search_bm25(bm25_index, query, k=k)
    return reciprocal_rank_fusion([dense_hits, bm25_hits], k=RRF_K, top_k=k)


# ------------------------------------------------------------------
# Pretty printing — three columns per query
# ------------------------------------------------------------------

def format_column(title, hits, score_fmt):
    lines = [title]
    for i, hit in enumerate(hits, start=1):
        lines.append(f"{i}. {hit['id']} ({score_fmt.format(hit['score'])})")
    while len(lines) < TOP_K + 1:
        lines.append("")
    return lines


def print_three_columns(query, dense_hits, bm25_hits, hybrid_hits):
    print(f"\nQuery: \"{query}\"")
    print("=" * 78)

    dense_col = format_column("Dense top-5:", dense_hits, "{:.3f}")
    bm25_col = format_column("BM25 top-5:", bm25_hits, "{:.2f}")
    hybrid_col = format_column("Hybrid (RRF) top-5:", hybrid_hits, "{:.4f}")

    width = 25
    for d, b, h in zip(dense_col, bm25_col, hybrid_col):
        print(f"{d:<{width}}{b:<{width}}{h:<{width}}")


# ------------------------------------------------------------------
# Main — the three demo queries
# ------------------------------------------------------------------

DEMO_QUERIES = [
    # Exact-code: BM25 should surface the ERR_4021 tickets; dense often misses
    # because the error-code token gets chopped into subword pieces.
    "ERR_4021 keeps crashing",

    # Paraphrased intent: semantic meaning wins. BM25 chases surface words
    # like "start" into the wrong tickets.
    "my app won't start after update",

    # Mixed: SKU needs BM25, "cold boot" needs dense. Neither alone puts the
    # right ticket at rank 1 — RRF lifts it.
    "ATLAS-7700 freezing on cold boot",
]


def main():
    try:
        tickets = load_tickets()
        print(f"[load] {len(tickets)} tickets loaded from {DATA_PATH.name}")

        collection = get_or_create_collection()
        added = ingest_dense(collection, tickets)
        if added:
            print(f"[ingest] embedded {added} tickets into Chroma")
        else:
            print(f"[ingest] reusing existing Chroma collection ({collection.count()} docs)")

        bm25_index = BM25Index(tickets)
        print(f"[bm25] built in-memory index over {len(bm25_index.ids)} tickets")

        for query in DEMO_QUERIES:
            dense_hits = search_dense(collection, query, k=TOP_K)
            bm25_hits = search_bm25(bm25_index, query, k=TOP_K)
            hybrid_hits = search_hybrid(collection, bm25_index, query, k=TOP_K)
            print_three_columns(query, dense_hits, bm25_hits, hybrid_hits)

        print()
    except RuntimeError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)
    except requests.HTTPError as e:
        print(f"ERROR: Jina API request failed: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
