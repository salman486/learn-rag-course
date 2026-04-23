# Lesson 1 · Embeddings — Teaching Machines to Compare Meaning

This lesson is where RAG begins. You learned to turn text into a **fixed-size vector of numbers** that encodes meaning — coordinates on a giant **meaning-map** where "a heist in space" lands near Ocean's Eleven and The Martian, far from a penguin documentary. Every future lesson (vector stores, chunking, retrieval, hybrid search) builds on this one primitive: `text -> vector -> compare`.

## What you learned

- **Embeddings are fingerprints, not summaries** — text becomes a fixed-size vector (1024 floats for Jina v3). You cannot read it back; it is only useful when compared to other embeddings from the same model.
- **Cosine similarity** — `dot(a, b) / (norm(a) * norm(b))`. Measures the angle between two vectors in `[-1, 1]`: `1` = same meaning, `0` = unrelated, `-1` = opposite. Dividing by the norms cancels length and leaves pure direction.
- **Matryoshka Representation Learning** — the model is trained so the first `k` dims of a 1024-dim vector are themselves a complete `k`-dim embedding. Ask the API for `dimensions=512` and storage halves with near-identical top-k quality. Graceful degradation, not a cliff.
- **Provider-agnostic API shape** — Jina v3 over raw `requests.post` and OpenAI via SDK use the same concept (text in, vector out). Embedding providers are commodities; swap by changing URL/headers, not architecture.
- **Tokenization and pooling** — under the hood, text is split into tokens, each token gets a hidden vector, and all token vectors are **pooled** (mean / attention-weighted) into one fixed-size embedding. Long inputs dilute meaning — this is why **chunking** exists.
- **Batching is non-negotiable** — one HTTP request with N texts is ~10-100x faster than N requests. `for chunk in chunks: embed(chunk)` is the #1 beginner mistake.
- **Storage shape** — `N chunks x D dims x 4 bytes` (float32). 100K chunks at 1024 dims = 400 MB. At 512 dims = 200 MB. Dimension choice is an operational decision.
- **Retrieval flow** — Jina only does `text -> vector`. **Your side** stores vectors, runs cosine similarity, returns the top-k. The API is stateless; you own the index.
- **Metadata carries the product** — source citations, filtering (tenant, language, date), access control, freshness, deduplication, updates, parent-doc retrieval. Embed once, filter many times.
- **Parametric memory** — embedding models encode world knowledge from training. `"The Martian"` (the name alone) retrieves the plot about Mars survival because the model has seen both together thousands of times. Internal IDs like `DOC-4521` have no such associations — never embed them.
- **Matrix math under retrieval** — `scores = corpus @ query` is one batched operation equivalent to thousands of dot products. Vector DBs (FAISS, HNSW, IVF) add sub-linear shortcuts on top, but the underlying math is the same.

## Artifacts in this lesson

- `agent-1/` — demo project: movie-plot semantic search with Jina v3, showing 1024-dim vs 512-dim Matryoshka ranking.
  - Tour: [localhost:5391/tour/cf18c636-cb00-4ba8-a9df-117e29016343](http://localhost:5391/tour/cf18c636-cb00-4ba8-a9df-117e29016343)
  - Concepts demonstrated: embeddings, cosine similarity, Matryoshka truncation, provider-agnostic shape, batching.
- `user-1/` — your challenge: **find-my-snack** (10 snacks, user types a craving, return top-3 semantic matches).
  - See `user-1/REVIEW.md` for feedback (passed with notes on module-as-library discipline and vectorized retrieval).
- `lesson.md` — full authoritative tour transcript (9 steps).
- `learnings.md` — 22+ Q&A entries covering tokenization, pooling, matrix math, storage math, metadata design, parametric memory, vector DB indexes, plus your own 3-dim experiment log and the end-of-lesson quiz.

## Key code patterns to remember

```python
# 1. Embedding call (Jina v3 — swap URL/headers for OpenAI, Cohere, Voyage, etc.)
def embed(texts, dimensions=512):
    response = requests.post(
        "https://api.jina.ai/v1/embeddings",
        headers={"Authorization": f"Bearer {os.environ['JINA_API_KEY']}"},
        json={"model": "jina-embeddings-v3", "input": texts, "dimensions": dimensions},
        timeout=30,
    )
    response.raise_for_status()
    return np.array([item["embedding"] for item in response.json()["data"]])

# 2. Retrieval — vectorized cosine over pre-normalized vectors (one matrix-vector multiply)
def find_top_k(query, corpus, top_k=5):
    vecs = embed([query] + corpus)          # one batched call
    scores = vecs[1:] @ vecs[0]             # N dot products in one op
    top = np.argsort(scores)[::-1][:top_k]
    return [(corpus[i], float(scores[i])) for i in top]
```

## Watch out for

- **Same model + same dimensions across the entire index.** Vectors from different models (or different dim settings) live in different coordinate systems — comparing them is meaningless. Pick once.
- **Matryoshka needs a Matryoshka-trained model.** Jina v3, OpenAI text-embedding-3, Voyage 4, Cohere v4, Gemini, Nomic v1.5 all support it. Not every model does — truncating a non-MRL embedding destroys meaning.
- **Cosine scores are not comparable across dim settings.** `0.72` at 1024 dims and `0.79` at 128 dims don't mean "better match" — smaller spaces inflate all scores. Compare rankings, not absolute numbers.
- **Never index IDs, SKUs, or opaque names.** They have zero training-data associations. Embed the content; store the ID as metadata.
- **Anchor words in chunks can hurt retrieval.** Your "Ocean's Eleven — A smooth-talking ex-con..." scored *lower* than the name-stripped version when querying "The Martian". Strong topic anchors pull embeddings toward their own cluster.
- **Always batch.** `for chunk in chunks: embed(chunk)` is the canonical anti-pattern.
- **Module top-level is for definitions, not side effects.** Running argparse or I/O at import time breaks tests, REPLs, and downstream imports. Wrap in `if __name__ == "__main__":` — flagged in `user-1/REVIEW.md`.
- **Long inputs dilute meaning.** Mean pooling averages all token vectors; with 6000 tokens each contributes 0.016%. Chunk before embedding.
- **Jina is stateless.** They don't store your embeddings — you do. Swapping providers requires re-embedding your entire corpus.

## What's next

- **Lesson 2 — Vector Stores (Chroma):** move from in-memory numpy arrays to a persistent vector DB with collections, metadata filtering, top-k retrieval, and HNSW-backed sub-linear search.
- **Lesson 3 — Chunking:** fixed-size vs recursive vs semantic (cosine-shift) chunking, overlap, and chunk metadata — the layer that keeps embeddings sharp. Revisit tokenization/pooling here (flagged as still needs reinforcement).
- **Arc destination:** a customer-support KB assistant that retrieves cited, filtered, hybrid-ranked answers over a real documentation corpus by end of lesson 5.
