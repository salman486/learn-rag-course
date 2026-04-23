# Lesson 2 · Your First Vector Store — Chroma and Persistent Retrieval

Lesson 1 gave you a vector. This one gives you a **place to put millions of them**. You moved from an in-memory `numpy` array (fine for 10 snacks) to a persistent, disk-backed vector store with collections, metadata filters, and an HNSW index underneath. Every future lesson (chunking, RAG loops, hybrid retrieval) assumes this foundation: `embed once → store → query by vector + structured filters → get top-k back`.

## What you learned

- **Why a vector DB vs. an in-memory list** — an array works until restarts lose it, until you need filters, until top-k over N=10,000 stops fitting in RAM. A vector DB gives you persistence, metadata-aware queries, and sub-linear ANN search as one primitive.
- **Chroma basics** — `PersistentClient(path=...)` is disk-backed (a SQLite file + HNSW graph on disk), `get_or_create_collection(name, metadata=...)` is idempotent, `collection.add(ids, documents, embeddings, metadatas)` takes parallel lists where position `i` pairs them all up, and `collection.query(query_embeddings=[...], n_results=k, where={...})` returns a `list-of-lists` shape (one inner list per query vector you passed).
- **BYOE — Bring Your Own Embeddings** — Chroma will embed for you if you don't pass vectors, but in every project you do, because you already control the embedding call (Jina in this track) and want to keep that step swappable.
- **Idempotent ingestion** — the `if collection.count() > 0: return` guard turns `ingest(...)` into a safe `main()` prelude. Re-run the script; it loads the existing collection and skips re-embedding. No `--reset` flag, no duplicate rows.
- **Metadata is scalars only** — Chroma's where-filter engine only understands strings, numbers, and booleans. Lists have to be joined (`",".join(tags)` + `$contains`) or exploded into per-value boolean columns. Same filter engine as the lesson 1 metadata concept, now with actual operators.
- **Filter operators** — `$eq`, `$ne`, `$in`, `$nin`, `$gt`/`$gte`/`$lt`/`$lte` on values; `$and`, `$or` on branches; `$contains` on strings. `where={"category": "mammal", "habitat": "air"}` is implicitly `$and`; `where={"$or": [...]}` when you need it.
- **Orthogonal metadata axes** — design `category` / `habitat` / `audience` / `product_tier` as independent axes; never bake combinations into single fields like `"enterprise_billing_article"`. Orthogonal axes combine freely into any slice; conflated fields lock you out of slices you didn't anticipate.
- **Top-k + distance metrics** — Chroma returns `distances` (lower = closer), not similarity. For cosine space, `similarity = 1 - distance`. Always flip at the presentation layer.
- **HNSW space is locked at creation** — you pass `metadata={"hnsw:space": "cosine"}` to `get_or_create_collection`. The graph topology (which vector connects to which) is determined by that metric at insert time. Changing metrics later = rebuild from scratch (new collection, re-ingest every vector).
- **Semantic anchors** — the retrieval-quality lever that lives in your chunks, not your model. Specific named entities, dates, numbers, and proper nouns pull an embedding into a distinct region with few doppelgangers. Generic placeholders land in crowded, bland regions where retrieval is a coin flip.
- **Persistence model** — one `./notes_data` directory holds one SQLite file + one HNSW graph per collection. Move the directory, move your index. Delete it, you lose everything — including the graph that took hours to build.

## Artifacts in this lesson

- `agent-1/` — demo project: 30 Wikipedia-style animal paragraphs ingested into a persistent Chroma collection with `{category, habitat}` metadata. Same query run unfiltered, then filtered to `habitat="air"`, then to `category="mammal" AND habitat="air"` (flying mammals) — shows the retrieval shift as filters narrow.
  - Tour: [localhost:5391/tour/eab300ab-57b3-4145-b81e-105ff53f67e8](http://localhost:5391/tour/eab300ab-57b3-4145-b81e-105ff53f67e8)
  - Concepts demonstrated: PersistentClient, get_or_create_collection, BYOE add, orthogonal metadata, filtered top-k, cross-habitat chaos.
- `user-1/` — your challenge: **personal-notes-search** (15 notes, each with a list of tags — you make the "scalars only" design decision, persist to Chroma, query by meaning, optionally filter by tag).
  - Verify pass caught one spec miss (`get_or_create_collection` must be module-level, not inlined in `main()` — tests import it by name). Both versions preserved in `main.py` under `=== Clean Version ===` and `=== My Solution ===`. Pytest tests (`test_notes.py`) pass with `JINA_API_KEY` set.
- `lesson.md` — full authoritative tour transcript (10 steps).
- `learnings.md` — 3 deep Q&A entries (semantic anchors, cross-habitat chaos / orthogonal metadata, HNSW space locked at creation) plus the end-of-lesson quiz.

## Key code patterns to remember

```python
# 1. Create-or-load a persistent collection (idempotent at the directory level).
import chromadb

client = chromadb.PersistentClient(path="./notes_data")
collection = client.get_or_create_collection(
    "notes",
    metadata={"hnsw:space": "cosine"},   # locked once; rebuild to change.
)

# 2. Idempotent ingestion — embed externally, add in one batch, guard on count().
def ingest(collection, notes):
    if collection.count() > 0:
        return                                     # load-and-skip on restart
    vectors = embed_texts([text for text, _tags in notes])   # ONE batched call
    collection.add(
        ids=[f"note-{i}" for i in range(len(notes))],
        documents=[text for text, _ in notes],
        embeddings=vectors.tolist(),
        metadatas=[{"tags": ",".join(tags)} for _, tags in notes],
    )

# 3. Query with optional metadata filter; unwrap the list-of-lists shape.
def search(collection, query, tag=None, top_k=3):
    query_vec = embed_texts([query])[0].tolist()
    kwargs = {"query_embeddings": [query_vec], "n_results": top_k}
    if tag:
        kwargs["where"] = {"tags": {"$contains": tag}}
    raw = collection.query(**kwargs)
    return list(zip(
        raw["documents"][0],
        [m["tags"].split(",") for m in raw["metadatas"][0]],
        raw["distances"][0],
    ))

# 4. Flip distance → similarity at the presentation layer.
similarity = 1 - distance
```

## Watch out for

- **Metadata values must be scalars.** A list will raise at `add()` time. Comma-join strings (filterable with `$contains`) or explode into per-value boolean columns. Pick deliberately — substring false-positives (`"ml"` matching `"ml-ops"`) and unbounded schema growth are the two failure modes.
- **HNSW metric is immutable.** You cannot change `"hnsw:space"` on an existing collection. Rebuilding a 10-million-doc index takes hours and downtime. Make it explicit at creation time so the choice is intentional and documented.
- **Chroma returns a list-of-lists.** `raw["documents"]` is `[[...]]` — one inner list per query vector. If you pass one query, always index `[0]`. This bit you during user-1 runtime debugging.
- **Chroma returns distance, not similarity.** `distance=0.12` is a good match; `distance=0.88` is a poor one. Flip to `similarity = 1 - distance` before showing anything to a human.
- **Tests import by name — their import list is the API contract.** `test_notes.py` starts with `from main import (NOTES, embed_texts, get_or_create_collection, ingest_notes, search_notes)` — every one of those names must exist at module scope with those exact signatures, or every test fails at collection time. Stub the names from the test file before writing code. (Same failure mode as lesson 1's `(index, score)` vs `(text, score)` miss, different surface.)
- **Don't conflate metadata axes.** `"type": "enterprise_billing_article"` locks you out of slicing by category, audience, or doc_type independently. Orthogonal axes (`category` × `audience` × `doc_type` × `product_tier`) combine freely; conflated fields don't.
- **Idempotent ingest is a safety feature, not an optimization.** Without the `count() > 0` guard, every run re-embeds + re-adds, doubling rows each time. Chroma does not dedupe on `ids` at `add()` — it raises. Do the check.
- **Persistence is the `./notes_data` directory.** Delete that directory → lose the collection and the HNSW graph. Move it to another machine → the collection works there. The SQLite file + the graph together are the index.
- **Never re-use a persistence path across projects.** `./chroma_data` used by two different scripts with different metadata schemas → silent schema confusion on re-ingest. Name the path after the collection set (`./notes_data`, `./animals_data`).
- **Copy-paste hygiene matters when starting from a tour scaffold.** `user-1` kept a dead `ingest_animals` function referencing fields (`a["category"]`) that don't exist on notes. First pass on any scaffold: delete everything that isn't yours.

## What's next

- **Lesson 3 — Chunking:** the piece you skipped between "embedding" and "vector store" — turning real documents (PDFs, markdown pages, long articles) into retrievable units. Fixed-size char splits, recursive character splitting with overlap, and semantic chunking via cosine-shift detection between adjacent sentences. Revisits why long inputs dilute meaning (pooling over too many tokens). Also revisits anchor words: chunk quality determines retrieval quality more than embedding model choice.
- **Lesson 4 — Retrieval + Generation:** the full RAG loop — chunk, embed, store, retrieve top-k, stuff into a Claude prompt with citations, handle "I don't know" when retrieval is weak, measure recall@k on a tiny eval set.
- **Lesson 5 — Hybrid retrieval:** BM25 (lexical) + dense vectors + Reciprocal Rank Fusion. Where dense embeddings miss exact tokens — error codes, SKUs, acronyms — BM25 catches them, and RRF combines the two ranked lists into one.
- **Arc destination:** a customer-support KB assistant that retrieves cited, filtered, hybrid-ranked answers over a real documentation corpus by end of lesson 5.
