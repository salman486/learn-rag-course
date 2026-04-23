# Lesson 2 · Your First Vector Store — Chroma and Persistent Retrieval

## Tour: Your First Vector Store — Chroma and Persistent Retrieval

### Intro

Welcome back. In lesson 1 we took eight movie plots, embedded them, and ranked them by cosine similarity — all living in a Python list. That worked for eight rows. It would not work for eight million.

In this lesson we graduate to a real **vector database**. Think of the jump from lesson 1 to lesson 2 as the jump from a spreadsheet to a database: a spreadsheet is fine until you have a hundred thousand rows and need fast lookups, access control, and data that survives a restart.

The library we will use is **Chroma** (*chroma* — Greek for "color", the prefix scientists use for something that stains or marks; here it is the name of the open-source vector DB that "marks" your embeddings for later retrieval). Internally Chroma uses an algorithm called **HNSW** — Hierarchical Navigable Small World — which organizes vectors into a graph so that finding the nearest neighbors of a query vector takes roughly O(log N) instead of the O(N) you did by hand in lesson 1.

Here is what you will build in this file:

1. A list of 30 short animal paragraphs, each tagged with a **category** (mammal / bird / reptile / insect / fish) and a **habitat** (land / water / air) — so we have something to filter on.
2. A Jina embedding call (same as lesson 1) to turn those paragraphs into 512-dimensional vectors.
3. A **persistent** Chroma collection saved to `./chroma_data/` — meaning the embeddings get written to disk and loaded back on the next run.
4. Four semantic queries: one with no filter, three with increasingly rich metadata filters.

The punchline comes at the end: run the script, then run it again. The first run embeds 30 animals and builds the index. The second run loads everything from disk and skips the Jina call entirely. That — *embed once, query forever* — is the whole reason vector DBs exist.

---

### 1. The imports (`agent-1/main.py` lines 1–5)

Three libraries, one new.

- **os / sys** — standard library, for reading environment variables (our Jina key) and exiting cleanly.
- **chromadb** — the new one. This is the official Python client for Chroma, the vector database. You install it from PyPI with `pip install chromadb`. It ships with everything you need bundled — the SQLite driver, the HNSW C++ index, and the Python bindings — so there is no separate server to run for local development. (In production you can point it at a remote Chroma server instead, but the same Python API works for both.)
- **numpy** — carried over from lesson 1. We still hand back embeddings as numpy arrays because they are easy to pass around.
- **requests** — also from lesson 1. We are going to call the Jina embedding API directly instead of letting Chroma embed for us. More on that in step 3.

**Gloss:** the word *client* here has its ordinary networking meaning — a piece of code in your app that talks to a database. In Chroma's case the "database" is a directory on disk that only your process reads, so the client and the database run in the same Python process. No network hop, no Postgres-style server.

---

### 2. The corpus: 30 animals, tagged (`agent-1/main.py` lines 7–77)

This is our dataset. Thirty paragraphs, each one a single sentence about an animal. Each one is also tagged with two **metadata** fields — `category` (mammal / bird / reptile / insect / fish) and `habitat` (land / water / air).

Why thirty? In lesson 1 we had eight movie plots, which is enough to feel how cosine similarity ranks things. Thirty is big enough to show that **metadata filtering actually matters** — with six animals per category and a roughly even split across habitats, every filter in this lesson will drop 20+ results and the top-3 will be visibly different.

**Gloss — "metadata":** literally "data about data". In a vector DB, metadata is the structured information (strings, numbers, booleans) you attach *alongside* each vector. The vector captures meaning; the metadata captures facts — `category = mammal`, `published_at = 2025-11-03`, `author_id = 42`. You cannot filter by meaning ("give me all the cheerful paragraphs"), but you can filter precisely by metadata before the similarity search even happens.

Notice the deliberate design of the corpus:

- **6 per category × 5 categories = 30.** Balanced so no category dominates.
- **Interesting facts.** "Vampire bat, only mammal that feeds on blood" is a much better semantic anchor than "bat, a mammal with wings". When we query "an animal that can fly", the richer descriptions give the embedder something to grab onto.
- **A little cross-habitat chaos on purpose.** The vampire bat and flying fox are mammals *and* air-habitat creatures, so they show up in queries filtered to `habitat = air` next to the birds. That is the teachable moment — filters respect your labels, not your prejudices about what counts as a "flying animal".

In a real system this list would be loaded from a database or a set of Markdown files. We inline it here so the whole lesson fits in one screen of code.

---

### 3. `embed_texts()`: bringing your own embeddings (`agent-1/main.py` lines 80–92)

This is almost identical to lesson 1's `embed()` function — we POST a list of texts to Jina's API, it returns 512-dimensional vectors, we wrap them in numpy. Two things are worth pausing on.

**First, the dimensions.** We are still using `dimensions=512`, not the full 1024. That is lesson 1's Matryoshka lesson carrying forward — smaller vectors are half the storage, half the RAM, half the compute per query, and for a 30-item corpus the ranking quality is indistinguishable. In lesson 5 when we scale up to tens of thousands of documents the savings compound: 1024-dim at float32 is 4 KB per vector, 512-dim is 2 KB. At 100k docs that is the difference between 400 MB and 200 MB of index in RAM.

**Second, and more important — why are we calling Jina ourselves?** Chroma has built-in "embedding functions" — you can configure the collection with `embedding_function=OpenAIEmbeddingFunction(...)` and then just call `collection.add(documents=[...])`, no vectors. Chroma will do the API call for you.

We are deliberately *not* doing that. We are using what the vector DB community calls the **bring-your-own-embeddings** (BYOE) pattern — we compute vectors externally, then hand them to Chroma as pre-computed arrays. Three reasons this matters in production:

1. **Control.** You decide the provider, the model version, the dimensions, the batching strategy, the retry policy. If Jina ships a new model you test it in your pipeline, not by upgrading the vector DB.
2. **Separation of concerns.** Your embedding pipeline (text → vector) is one service. Your retrieval layer (vector → top-k) is another. They can scale and fail independently.
3. **Portability.** If you ever switch from Chroma to Pinecone or Qdrant, your embedding code does not change. Only the `collection.add()` call does.

For a one-file lesson this looks like more code than necessary. For a production RAG system it is the shape almost every mature team ends up with.

---

### 4. The Chroma client and collection (`agent-1/main.py` lines 131–135)

Two lines (ish), a lot of ideas. Let us unpack both.

**Line 131: `chromadb.PersistentClient(path="./chroma_data")`.**

A *client* is the object that talks to Chroma's storage. Chroma offers three client flavors:

- `Client()` — in-memory only. Everything dies when the Python process exits. Fine for unit tests.
- `PersistentClient(path=...)` — what we are using. Same API as `Client()`, but everything you `add` gets written to the directory at `path`, and everything in that directory is loaded back the next time you instantiate. Survives restarts, survives reboots, survives machine migrations (copy the directory, you copied the DB).
- `HttpClient(host=..., port=...)` — for connecting to a Chroma server running somewhere else (Docker container, cloud deployment). Same API again; only the transport differs.

**Gloss — "persistent":** from the Latin *persistere*, "to stand firm / continue to exist". In programming it is the word for *data that outlives the process that wrote it* — the opposite of in-memory. When you hear "persistence layer" in a backend interview, this is what it means.

If you look at the `./chroma_data` directory after a run, you will find two things:

- `chroma.sqlite3` — a SQLite database holding collection names, document IDs, document text, and metadata rows.
- a UUID-named subdirectory holding `data_level0.bin`, `length.bin`, `link_lists.bin`, `header.bin` — this is the **HNSW graph serialized to disk**. That is the part that makes queries fast.

**Lines 132-135: `get_or_create_collection("animals", metadata={"hnsw:space": "cosine"})`.**

A **collection** is Chroma's word for "a table of vectors + documents + metadata, all with the same schema and distance metric". One project typically has one collection per kind of data — one for customer-support articles, one for product descriptions, one for transcripts.

`get_or_create_collection` is the idempotent variant — if a collection named `"animals"` already exists in this DB, return it; otherwise create a new one. This is what lets the script be run twice in a row without error.

The `metadata={"hnsw:space": "cosine"}` tells Chroma to configure the HNSW index for **cosine distance**. This is actually the default, but being explicit is good practice — the distance metric is baked into the index at creation time and cannot be changed later without rebuilding.

Three options exist:

- `cosine` — angle between vectors. Scale-invariant. The safe default for text embeddings.
- `l2` — Euclidean distance (straight-line distance in the geometry you learned in school). Magnitude matters.
- `ip` — inner product. Fast, but only meaningful if your vectors are already unit-normalized.

Rule of thumb: if your embedder returns normalized vectors (most modern ones do, including Jina v3), all three metrics rank identically — only the numeric distances differ. If unsure, use cosine and stop worrying.

---

### 5. Ingestion: embed once, add once, skip forever (`agent-1/main.py` lines 95–140)

This is the heart of the script. There are two pieces: `ingest_animals()` at the top (the function), and the `if collection.count() == 0` check in `main()` (the caller). Read them together.

**The count() check (lines 137-140).**

Before we do anything expensive, we ask Chroma "how many documents are in this collection right now?". If zero, this is a fresh run — we need to embed and add. If non-zero, the previous run already wrote the data to disk; there is nothing to do.

`collection.count()` is effectively a SQL `COUNT(*)` against the SQLite backing store — instant, no vectors touched. This is the **idempotent ingestion** pattern: a script that can be re-run safely, doing work only when work is needed. Every production RAG pipeline has a version of this check, usually keyed on document hashes or `updated_at` timestamps so you re-ingest only the things that changed.

**Inside `ingest_animals()` (lines 95-103).**

One Jina call embeds all 30 paragraphs in a single batch (faster and cheaper than 30 separate calls — the rate-limit lesson from lesson 1). Then one `collection.add()` call writes everything to the collection.

Look at the shape of that `add()` call. Four keyword arguments, all lists of the same length:

- **ids** — unique string identifiers per document. `["m1", "m2", "m3", ...]` in our case. These are what Chroma returns in query results so you can map back to your source data. If you try to add the same ID twice you get an error. In production, a common pattern is to use the source row's UUID or a content hash.
- **documents** — the original text. Chroma stores this so you can display it after a query without a second DB lookup.
- **embeddings** — the pre-computed vectors. Because we called Jina ourselves, we pass them explicitly. *(If we had used a Chroma-managed embedding function, we would omit this argument and Chroma would embed the documents for us.)* Note the `.tolist()` — Chroma wants plain Python lists, not numpy arrays, for serialization reasons.
- **metadatas** — list of dicts, one per document. Keys are the filter fields (`category`, `habitat`), values must be scalars (string, int, float, bool — no nested dicts, no lists).

Think of it as a row-oriented write done in columnar form: the four arrays together describe 30 rows. All must be the same length, in the same order. If you pass `ids=["a", "b"]` and `documents=["text1"]`, Chroma rejects the call before writing anything.

**Why this matters.** In lesson 1 you embedded the movie plots *and* the query in the same API call, every run. Here you embed the documents once, at ingestion time, and the query separately at query time. Ingestion is slow and rare (seconds, once per document lifetime). Queries are fast and frequent (milliseconds, millions of times). Splitting them is the whole economic argument for a vector DB.

---

### 6. `query_with_filter()` and the distance-vs-similarity gotcha (`agent-1/main.py` lines 106–123)

Two functions here, deliberately small.

**`query_with_filter()` (lines 106-112).**

1. Embed the query string with the *same* Jina model and dimensions we used for the documents. This is non-negotiable — vectors are only comparable if they come from the same embedding space. Mixing a 512-dim Jina vector with a 1024-dim OpenAI vector is meaningless.
2. Call `collection.query(query_embeddings=[...], n_results=top_k, where=...)`. Chroma walks the HNSW graph, returns the `n_results` nearest neighbors, optionally filtered by the `where` dict.

`n_results` is the **top-k** parameter you have heard about. K is almost always small — 3 to 10 for most RAG systems, because you eventually stuff those results into an LLM context window and tokens cost money.

**`print_results()` (lines 115-123).**

This is where we stare at Chroma's return shape, because it surprises almost everyone.

`collection.query()` returns a dict with four parallel keys: `ids`, `documents`, `distances`, `metadatas`. Each is a *list of lists*. The outer list has one entry per query (you can batch multiple queries in one call). The inner list has `n_results` entries. Because we always pass a single query, we index `[0]` everywhere to unwrap the outer layer.

Now the gotcha. Notice the variable name: *distance*, not *similarity*.

**Chroma returns distances. Lower is more similar. Zero is identical.**

In lesson 1 we computed cosine *similarity*: 1.0 = identical, 0.0 = unrelated, -1.0 = opposite. Chroma flips it. For cosine space:

    distance = 1 - similarity

So a distance of 0.25 means similarity 0.75 (close match). A distance of 0.95 means similarity 0.05 (basically unrelated).

Why does Chroma flip it? Because HNSW is a **nearest-neighbor** algorithm — it is designed to minimize something. "Find the three smallest numbers" is the natural shape of the data structure. Every major vector DB (Pinecone, Qdrant, Weaviate, Milvus) does the same thing for the same reason.

When you read output later and see `distance=0.255`, translate in your head: "cosine similarity of about 0.745 — a good match". The intuition from lesson 1 still applies; just remember to flip the sign.

---

### 7. The `where` dict: metadata filtering is the production superpower (`agent-1/main.py` lines 148–161)

Look at the four query calls in `main()`. The interesting thing is what goes into the `where=` argument. Four flavors, increasing in power.

**Flavor 1 — simple equality (line 148).** `where={"category": "mammal"}`

Chroma shorthand: a plain key-value pair means "category equals mammal". Under the hood Chroma treats this as `{"category": {"$eq": "mammal"}}`. The short form is fine for the common case.

**Flavor 2 — single field, same pattern (line 152).** `where={"habitat": "air"}`

Same idea. Restricts the search to documents whose `habitat` metadata is exactly `"air"`. Everything else is filtered out *before* the similarity ranking.

**Flavor 3 — the `$in` operator (inside line 160).** `{"category": {"$in": ["mammal", "fish"]}}`

"Match any of these values." Equivalent to SQL's `WHERE category IN ('mammal', 'fish')`.

**Flavor 4 — compound with `$and` (line 160).** `where={"$and": [{"category": {"$in": ["mammal", "fish"]}}, {"habitat": "water"}]}`

"Must satisfy both clauses." The top-level key is a logical operator; the value is a list of sub-conditions, each itself a where-dict. You can nest `$and` inside `$or`, combine with `$not`, go several levels deep.

**Gloss — the `$` prefix.** This dollar-prefix syntax for operators comes from MongoDB, which popularized the style for JSON-shaped query languages in the late 2000s. Elastic, Qdrant, Weaviate, and Chroma all adopted it because developers already knew the shape. If it looks familiar from a Node.js job, that is why.

**The full operator vocabulary in Chroma as of April 2026:**

- Comparison: `$eq`, `$ne`, `$gt`, `$gte`, `$lt`, `$lte` — work on strings, numbers, booleans.
- Set: `$in`, `$nin` — "is / is not one of these values".
- Logical: `$and`, `$or`, `$not` — compose subclauses.
- String: `$contains`, `$not_contains` — substring match on document text (not metadata).

**Why metadata filters are the whole reason RAG becomes a real product.**

A pure semantic search returns "the most similar thing I have ever seen". That is cool for demos. A filtered semantic search returns "the most similar thing that this user is allowed to see, in their language, for the product tier they pay for, published after their account was created." That is a product.

Every production RAG system you will build ends up with a `where` dict that looks something like:

    where={
        "$and": [
            {"tenant_id": user.tenant_id},
            {"language": user.language},
            {"visibility": {"$in": ["public", "internal"]}},
            {"updated_at": {"$gte": six_months_ago}},
        ]
    }

Without that, every tenant sees every tenant's data, every user sees outdated articles, and your lawyer calls. *With* it, RAG becomes a normal product feature — the same access controls you are already used to writing for SQL, applied before the vector search narrows things down the rest of the way.

---

### 8. Running the four queries: what the output is telling you (`agent-1/main.py` lines 142–162)

Read the four query blocks top to bottom. Each one is designed to teach a different facet of filtered vector search.

**Q1: `"the fastest predator"` — no filter.**

Across all 30 animals, the embedder picks out the ones whose descriptions emphasize speed and predation. Expected top 3:

1. **Cheetah** (mammal/land) — "fastest land animal... 70 mph"
2. **Peregrine falcon** (bird/air) — "fastest diving bird... 240 mph"
3. **Great white shark** (fish/water) — "massive ocean predator"

Three different categories, three different habitats, all ranked together because vector similarity does not care about your metadata — it only cares about semantic closeness.

**Q2: `"the fastest predator"` WHERE category=mammal.**

Same query string, but now the `category=mammal` filter eliminates the falcon and the shark *before* HNSW starts ranking. Expected top 3: cheetah, grizzly bear, bottlenose dolphin. Cheetah stays #1 (it was the top mammal anyway). The quality of #2 and #3 visibly degrades — we are forcing the search into a smaller pool, so the next-best matches are weaker. **This is what filters do: they trade breadth for precision.**

Try changing the filter to `"category": "bird"` and rerun — the peregrine falcon should take #1. The inline comment at line 147 calls this out as an experiment.

**Q3: `"an animal that can fly"` WHERE habitat=air.**

This is the fun one, because of the vampire bat and the flying fox — two *mammals* tagged with `habitat=air`. A naive reader expects this query to return only birds. Instead it returns a mix: probably a dragonfly or hummingbird at #1, then one of our airborne mammals somewhere in the top 3.

The lesson: **metadata filters enforce the categories *you* defined, not the ones your intuition would pick**. If you tag bats as airborne, they show up in airborne queries. If you split `category` into `mammal`, `bird`, etc. but `habitat` into `air`, `land`, `water` — you have two independent axes, and the query can slice along either. Good metadata design is about picking orthogonal axes that match the real access patterns your users will have.

**Q4: `"largest animal"` WHERE (mammal OR fish) AND habitat=water.**

The compound filter. We are asking for the biggest water creature that is either a mammal or a fish. Expected #1: the **blue whale** ("largest animal ever to have lived, weighs 200 tons"). Expected #2: the **whale shark** ("largest fish alive"). Expected #3: some other large aquatic mammal or fish.

Notice what the filter excluded: the saltwater crocodile is in `habitat=water` and is described as "largest living reptile", which would have been a plausible semantic match. But it is a reptile, so the filter dropped it. That is the filter doing its job — the user asked for mammals-or-fish, and they got mammals-or-fish, even when a reptile would have ranked higher on semantic similarity alone.

**The general pattern to remember:** Chroma applies `where` filters *first*, then runs the HNSW nearest-neighbor search inside the filtered subset. This is efficient — if your filter drops 99% of the corpus, HNSW only searches 1%. It is also why filters sometimes surface weaker matches than you would expect: the filter is narrow, and the best match *within* that narrow pool is just not as close as the best match globally would have been.

---

### 9. The persistence punchline (`agent-1/main.py` line 140)

This one line is the whole reason we are using a vector DB instead of a Python list.

Run the script once. Terminal output starts with:

    Fresh collection — embedding + adding 30 animals...

Behind the scenes: Jina API call (~500ms round-trip for 30 short texts), Chroma serializes 30 vectors into `data_level0.bin`, inserts 30 rows into SQLite, builds the HNSW graph, writes everything to disk. Total first run: a few seconds.

Now run the *exact same script* again. Terminal output starts with:

    Loaded existing collection with 30 documents — skipping ingestion.

Behind the scenes: `PersistentClient` reads `chroma.sqlite3` and loads the HNSW graph from the binary files (memory-mapped, so it is essentially instant). `collection.count()` returns 30. We skip the Jina call entirely. The four queries still make *one small* Jina call each (to embed the *query* string, not the documents), but the 30 document embeddings are already sitting in RAM. Total second run: under a second, most of which is network latency to Jina for the query embeddings.

**This is the whole architectural shape of production RAG:**

- **Ingestion pipeline** (once per document): read source → chunk → embed → write to vector DB. Slow, expensive, runs in the background, triggered when documents change.
- **Query path** (once per user request): embed query → search vector DB → return top-k. Fast, cheap, runs in the hot path of your API, must be millisecond-scale.

A pure-Python setup like lesson 1 collapses these two paths into one: you re-embed everything on every request. That is fine for 8 rows. At 8,000 it is annoying. At 8,000,000 it is bankrupt.

With Chroma (or Pinecone, or Qdrant — the pattern is universal), the expensive work happens once, offline, and the hot path stays fast forever. Every production RAG system you will ever touch is built on this asymmetry: **ingestion is batch; retrieval is real-time**.

Delete the `chroma_data/` directory to prove it to yourself — you will be back to a fresh-run state, and the next invocation will pay the ingestion cost again.

---

### 10. Key takeaways + what comes next (`agent-1/main.py` lines 165–167)

You just built your first real vector store. Six ideas to carry into every future RAG project:

1. **Vector DBs replace the in-memory list once you have more than a few thousand vectors.** The scaling break-even is surprisingly low. Anything beyond a toy becomes a Chroma (or equivalent) the moment you care about persistence, concurrency, or sub-100ms latency.

2. **Chroma's trio: `PersistentClient` → `Collection` → `add` / `query`.** That is the whole surface area you need to remember. Everything else (embedding functions, hybrid search, multi-tenancy) builds on top of these three primitives.

3. **Metadata filtering is THE production RAG superpower.** Semantic similarity alone is a demo. Access control, tenant isolation, language matching, date ranges, product tier — all of that rides on `where=` dicts applied before the vector search narrows things down.

4. **Distance vs. similarity — remember the flip.** Chroma returns `distance`, not `similarity`. For cosine space, `distance = 1 - similarity`. Lower is better. Zero is identical. Every nearest-neighbor DB flips it for the same reason: the data structure is built to minimize, not maximize.

5. **HNSW makes search sub-linear** (`~O(log N)` in practice). You do not need to understand the graph construction to use it. You do need to know that Chroma is not doing 30 cosine dot products on every query the way lesson 1 did — it is traversing a graph that was built at ingestion time specifically to skip most of the comparisons.

6. **Bring-your-own-embeddings (BYOE) > auto-embedding.** Use Chroma's built-in embedding functions for quick prototypes. For anything real, embed externally and pass pre-computed vectors. You get control, separation of concerns, and portability across vector DBs for free.

**Above all: embed once, query forever.** Ingestion is slow and rare. Retrieval is fast and frequent. Every production architecture you will design on top of RAG hangs on that asymmetry.

---

**Next up — Lesson 3: Chunking real documents.**

We used 30 hand-typed one-sentence paragraphs here. In the real world your source material is PDFs, Notion pages, GitHub issues, Zendesk tickets — long documents, most of them far longer than a single embedding can faithfully represent. Lesson 3 covers the chunking problem: how to split long text into embedding-sized pieces without losing context, how to balance chunk size against retrieval precision, and what the 2026-state-of-the-art looks like (hint: it is not "1000 characters with 200 overlap" anymore).

After that we will stop looking at animals and start looking at the actual dataset for our final project — a customer-support knowledge base — which is what every piece of this track has been preparing you for.
