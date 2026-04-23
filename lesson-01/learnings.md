# Lesson 1 · Learnings

This file captures everything asked and answered during Lesson 1 — your live Q&A, plus the end-of-lesson quiz to lock concepts in.

## QA

### Q: Why did The Martian rank #4 even though the query was "a heist in space"?

The query has two meaningful words — `heist` and `space` — and each pulls the phrase's pin on the meaning-map toward its own cluster. The final landing spot is a compromise.

**Why `heist` dominated in this corpus:**

- Ocean's Eleven (literal heist), Fast & Furious (crew pulling off hijackings), Inception (dream-heist) → **3 movies live in the heist region**
- The Martian → **1 movie lives in the space region**

The heist cluster is crowded with candidates; the space cluster is nearly empty. That imbalance is why space-without-heist loses to three heist-without-space movies.

**Analogy — restaurant with 10 spicy dishes and 1 sweet dish:**

You ask for "something spicy and sweet." The waiter leans toward spicy options because "spicy" has more anchor points on the menu. "Sweet" is part of your request but rings quieter. Same mechanic with embeddings.

**Rule of thumb:** in a short query, one strong word can dominate the ranking. A longer query (e.g. `"an astronaut stranded on Mars who has to pull off an impossible escape"`) spreads the signal across many concepts — The Martian would jump to #1 because now 4+ words all point to the space/survival region.

**Try it:**

```python
QUERY = "a heist in space"          # Ocean's Eleven wins — heist has more friends
QUERY = "an astronaut exploring space"  # The Martian should take #1
```

---

### Q: So ranking depends on the query AND the corpus distribution?

Yes — and a third lever: the **embedding model** itself.

| Lever | What it controls | How you tune it |
|---|---|---|
| **Query** | Where your question lands on the meaning-map | Rewrite the query — more words, better phrasing (later lessons: HyDE, multi-query) |
| **Corpus** | What candidates exist near the query's pin, and how they're distributed | Better chunking, better coverage, deduplication (lesson 3) |
| **Model** | How the map is drawn in the first place | Pick a stronger or domain-specialized embedding model |

Same query + same corpus + different model = different ranking. Jina v3 might place "Fast & Furious" closer to "heist" than OpenAI's `text-embedding-3-small` does, because they were trained on different data and learned slightly different meaning-maps.

In production RAG, you tune all three. When retrieval is weak, **diagnosis matters** — which lever is failing you? That's the debugging mindset we'll build across the track.

---

### Q: Why does input length matter? Does the model tokenize before embedding?

Yes, there's tokenization + pooling under the hood. Here's the step-by-step of what happens inside an embedding model:

**Step 1 — Tokenization.** Input text gets split into tokens (~3/4 of a word each in English).

| Input | Tokens |
|---|---|
| `"hello"` | 1 |
| `"a heist in space"` | 4–5 |
| `"unbelievable"` | 2–3 (`un`, `believ`, `able`) |
| One movie plot (1 sentence) | ~40 |
| A 10-page manual | ~6,000 |

**Step 2 — The model reads each token.** An embedding model is a transformer (smaller cousin of GPT). It runs the token sequence through dozens of neural network layers and produces **one hidden vector per token**. So a 4-token query produces 4 hidden vectors. A 40-token plot produces 40. A 6,000-token manual produces 6,000.

**Step 3 — Pooling (the critical compression step).** To collapse all those per-token vectors into ONE fixed-size embedding (e.g. 1024 numbers), the model pools them — usually by averaging:

```
final_embedding = mean(all token hidden vectors)
```

**Why length now matters obviously:**

- Averaging 4 token vectors → each token contributes **25%** → words stay loud
- Averaging 6,000 token vectors → each contributes **0.016%** → individual meanings drown out

**Cocktail analogy:** a shaker with a fixed capacity. Mix 2 ingredients (gin + tonic) → you taste both. Mix 50 ingredients → brown mush, no flavor survives. Each drop dilutes every earlier drop. Embeddings via mean pooling do exactly this with token meanings.

**Token limits per model (April 2026):**

| Model | Max tokens per input |
|---|---|
| Jina v3 | 8,192 |
| OpenAI text-embedding-3 | 8,191 |
| BGE-M3 | 8,192 |
| Older BERT-style | 512 |

Even within the limit, quality degrades as you approach it because of dilution — this is **why chunking exists** (lesson 3).

**Other pooling strategies worth knowing (bonus):**
- Mean pooling — most common, what's described above
- `[CLS]` token pooling — BERT-style, use first special token's vector
- Attention pooling — learned weighted average
- Late interaction (ColBERT) — keep all per-token vectors, no pooling; heavier but more precise

Jina v3 uses learned pooling — smarter than plain mean, same basic idea.

---

### Q: So the embedding is the chunk's "summary" — compressed from each token's vector?

Almost — one refinement matters: **embedding = fingerprint, not summary.**

| Concept | What it is | Can you read it back? |
|---|---|---|
| Summary | Shorter version of the text, still readable English | Yes |
| Embedding | A list of numbers (e.g. 1024 floats) encoding meaning | No — lossy and one-directional |

Given `"Return your order within 30 days..."`:
- **Summary**: `"Returns policy: 30-day window."` (still English)
- **Embedding**: `[0.12, -0.34, 0.87, ..., 1020 more numbers]` (you cannot reconstruct the text from this)

What the embedding **does** preserve: semantic distance to other embeddings. Two chunks about returns → similar numbers. A chunk about horror movies → very different numbers. That's all retrieval needs.

**Right mental model:** embeddings are like **hashes for meaning** — a numeric fingerprint that captures "what this text is about," not a readable digest.

---

### Q: Chunk-size sweet spot — why can't chunks be tiny?

| Chunk size | Problem |
|---|---|
| Too small (5 words, mid-sentence) | LLM gets the chunk as context but has no idea what it refers to. `"the refund window is 30 days"` — refund for what? Chunk lacks self-contained meaning. |
| Just right (1 paragraph, ~200–500 tokens) | Embedding stays sharp; LLM gets enough context to understand the chunk standalone. |
| Too big (whole article) | Embedding goes blurry (dilution from mean pooling); retrieval matches the article for anything remotely related; LLM wastes tokens on irrelevant parts. |

**Production starting point: 200–500 tokens with some overlap.** Lesson 3 covers strategies to find the right size for your data.

---

### Q: How is a chunk stored? What does retrieval actually return?

Each chunk becomes a **row** with three things stored together:

| id | text (original, readable) | embedding (1024 numbers) | metadata |
|----|----|----|----|
| 1 | "To return an item, ship it back within 30 days..." | `[0.12, -0.34, 0.87, ...]` | `{doc: "billing.md", page: 3}` |
| 2 | "Refunds are processed within 5 business days..." | `[0.08, -0.31, 0.90, ...]` | `{doc: "billing.md", page: 4}` |

**At search time:**

```
query text  →  query vector  →  similarity search over stored vectors
                                              ↓
                                 top-k closest row IDs
                                              ↓
                        fetch those rows' TEXT and METADATA
                                              ↓
                          give text to the LLM as context
```

The vector's only job is to be a **fingerprint for finding**. Once retrieval has found the right rows, the **text** is what gets passed to the LLM. The vector is never shown to the user, and usually never seen again after the initial search.

**Book-index analogy:** a textbook's index says `embeddings ........... pg 47, 89, 203`. The index entry doesn't contain the content about embeddings — it points at the page where that content lives. An embedding is the same idea: a compact "index entry" for meaning. When a query matches, you don't get the embedding back — you get the *page* (the original chunk text) it points to.

**Chunks are the original text, unchanged.** No compression, no summarization, no rewriting. A chunk is just a slice of the source document. Each slice gets its own row: text + embedding + metadata.

---

### Q: Why is metadata needed?

Because raw chunk text alone isn't enough to build a real product. Metadata is what turns a "search box" into a production RAG system.

**1. Source citations.** When the LLM answers, you want to say "According to the Billing Policy (page 3)..." Users don't trust uncited answers.

**2. Filtering at query time.** A KB with thousands of articles — you search only within the user's category, language, product tier, or date range. `{category: "billing"}`, `{language: "en"}`, `{date: ">2025-01-01"}`. Faster, more accurate, less noise.

**3. Access control.** Free-tier users shouldn't see enterprise-only docs. Non-admins shouldn't see internal runbooks. `{audience: "internal"}`, `{team: "finance"}` — filter out unauthorized chunks before they reach the LLM.

**4. Freshness / recency.** Policy changed in January but old chunks are still indexed. `{last_updated: "2026-03-15"}` lets you prefer newer chunks or filter out stale ones.

**5. Updating / deleting.** When an article is edited, you need to find all its chunks and re-embed them. Without `{source_doc: "billing-policy.md"}` they're disconnected strings in a vector DB — unfindable.

**6. Deduplication.** If the same paragraph lives in 5 articles, without metadata your top-5 retrieved chunks might all be near-identical — wasteful and dumb-looking. `{source_doc, hash}` lets you dedupe.

**7. Debugging.** When retrieval returns the wrong chunk, metadata tells you where it came from so you can fix it. "Oh, this came from `legacy-faq-2022.md` which we thought was deleted."

**8. Parent-document retrieval (advanced).** Sometimes the best match is a single sentence, but the LLM needs the whole section to answer well. `{parent_doc_id, section_id, position}` lets you match precisely but expand to richer context before passing to the LLM.

**Real production chunk:**

```python
{
  "text": "To return an item, ship it back within 30 days of delivery...",
  "embedding": [0.12, -0.34, ...],  # 1024 nums
  "metadata": {
    "source_doc": "billing-policy.md",
    "doc_id": "bp-2026-04",
    "section": "Returns",
    "page": 3,
    "chunk_index": 7,
    "category": "billing",
    "language": "en",
    "audience": "all-users",
    "last_updated": "2026-03-15",
    "product_tier": ["free", "pro", "enterprise"],
  }
}
```

**Rule of thumb:** embed once, filter many times. You embed text once and do millions of retrievals across its lifetime. Good metadata is cheap upfront and invaluable forever after.

---

### Q: Why doesn't the embedding API do the chunking itself?

Because **chunking is a retrieval-system concern, not an embedding concern.** The embedding API does one job: turn text into a vector. Chunking is a separate upstream decision that depends on your use case, your documents, and your downstream pipeline.

**Why the API can't make the decision well:**

1. **Different apps need different chunking.** Customer support KB → small chunks (~200 tokens) for precise answers. Legal contract review → large chunks (~1500 tokens) to preserve context. Code search → function-sized chunks. Research papers → section-aware chunks. An API with no use-case knowledge would be mediocre at all of them.

2. **You need metadata the API doesn't have.** Source doc, page, section, author, date — if the API silently chunked and returned just vectors, all that metadata would be stripped.

3. **Chunking interacts with decisions the API knows nothing about.** Overlap between chunks? Parent-document retrieval? Deduplication? Re-ranking? These are system design choices that depend on what happens AFTER retrieval.

4. **Source format matters.** PDFs chunk differently than markdown differently than Confluence exports. By the time text reaches the embedding API, format signal is lost — you need to chunk while you still have structural context.

**Separation of concerns in a RAG pipeline:**

```
[ Raw documents ]
       ↓
[ Loader ]          (parse PDF, markdown, HTML...)
       ↓
[ Chunker ]         (size, strategy, overlap, metadata)
       ↓
[ Embedding API ]   ← just vectors in/out
       ↓
[ Vector DB ]       (store + search)
       ↓
[ Retriever + LLM ] (fetch top-k, pass to model)
```

Each layer does one thing. You can swap embedding providers (OpenAI ↔ Jina ↔ BGE) without touching chunking logic. You can improve chunking without redesigning anything downstream.

**Platforms that DO chunk for you (2026):** OpenAI Assistants API (File Search), Anthropic Files + Retrieval, Pinecone Assistant, LlamaCloud. These are **platform-level products**, not embedding APIs. Tradeoff: less control, faster to ship. Good for prototypes; usually not great for production RAG where quality tuning matters — which is exactly why this track goes through the lower-level path.

---

### Q: How does Jina know the embedding belongs to us? One API key per type of embedding?

**Big misconception to kill first: Jina does NOT store your embeddings.** The embedding API is **stateless** — no memory of you between requests.

What actually happens:

```
You send:     text + API key
Jina does:    runs text through the model
Jina returns: [0.12, -0.34, ...] back to YOU
Jina forgets: request done, nothing stored
```

YOU store the embeddings — in YOUR vector DB (Chroma, pgvector, Pinecone, whatever). Jina is just a compute service: "give me text, I give you a vector, goodbye."

**What the API key is actually for:**

1. **Authentication** — "is this a real customer?"
2. **Billing** — counting tokens for your quota
3. **Rate limiting** — 100 RPM free tier, 500 RPM paid

The key is tied to your **account**, not to any "type" of embedding. One key covers:
- Any input (plots, docs, code, PDFs)
- Any model (v3 text, clip-v2 images, reranker)
- Any project (work, personal, demo)
- Any dimension (1024, 512, 256)

**When people create multiple keys (optional, operational reasons):**
- Separate billing tracking per project
- Easier revocation if one leaks on GitHub
- Environment separation (prod / staging / dev)
- Per-service scoping

**Ownership split:**

| YOUR SIDE | JINA SIDE |
|---|---|
| Raw documents | The embedding model |
| Chunks (text) | Your API key + billing |
| Embeddings (vectors stored) | (nothing persistent) |
| Metadata | |
| Vector DB | |
| Search logic | |

You own the embeddings. Jina owns the model. Swap providers any time — no migration needed on their side; just update your code to call a different URL.

---

### Q: So we store Jina's response with each chunk, then do the similarity search ourselves?

Yes — with one vocab fix: Jina never "gives us searched vectors." Jina only does **text in → vector out**. All searching happens on YOUR side.

**The full three-step flow:**

**Step 1 — Indexing (done once, upfront):**

```
For each chunk in your docs:
  text "Return your order within 30 days..." → send to Jina
  Jina returns: [0.12, -0.34, ...]
  You store: { text, vector, metadata } in your DB
```

If you have 10,000 chunks, 10,000 embedding calls (or batched, e.g. 100 per request).

**Step 2 — Query time (every user question):**

```
User asks: "how long do I have to return?"
You send this query text → Jina
Jina returns: [0.08, -0.31, ...]    ← the query vector
```

Jina's role ends the moment you get this vector.

**Step 3 — Searching (entirely your side, no Jina):**

```
Take the query vector [0.08, -0.31, ...]
Compare it to EVERY stored chunk vector in your DB
Compute cosine similarity for each
Pick top-k closest (say top-5)
Return those chunks' TEXT and METADATA
```

This runs on your machine or in your vector DB (Chroma, pgvector, etc). Jina is never involved. The math (cosine similarity, sorting) is local CPU work.

**Summary of roles:**

| Jina | Your side |
|---|---|
| text → vector (twice: per chunk at index time, per query at search time) | Store vectors, compare query to stored ones, return chunks |

**Why this architecture matters:**

1. Jina doesn't log your users' queries — each call is independent.
2. Search is fast — no network hop per comparison; comparing one vector to 10,000 stored vectors is milliseconds locally.
3. You can swap vector DBs without touching Jina.
4. You can swap embedding models — BUT you must re-embed every chunk, because different models produce incompatible vectors. That's a migration cost.

---

### Q: Explain cosine_sim(a, b) — the math from zero

```python
def cosine_sim(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
```

**Part 1 — What a vector is.** A list of numbers. `[3, 2]` is a vector. `[0.12, -0.34, 0.87, ...]` is an embedding vector. A vector with 2 numbers can be drawn as an **arrow** on paper: start at the origin `(0,0)`, go right by the first number, up by the second number, draw arrow to that point.

Arrows have two properties:
- **Direction** — which way it points
- **Length** — how far it reaches

`[3, 2]` and `[6, 4]` point the same direction but the second is twice as long. For embeddings, **only direction encodes meaning** — length is noise.

**Part 2 — Higher dimensions.** 2-number vectors live on paper (2D). 3-number vectors live in a room (3D). 1024-number vectors live in 1024D space — impossible to picture, but the math is identical.

**Part 3 — Dot product.** Pair-wise multiply, then sum:

```
a · b  =  (a1 × b1) + (a2 × b2) + (a3 × b3)
```

Three cases that build intuition:

| Vectors | Dot product | Why |
|---|---|---|
| `[3,0]` and `[2,0]` (same direction) | `6` | big positive |
| `[3,0]` and `[0,3]` (perpendicular) | `0` | zero |
| `[3,0]` and `[-2,0]` (opposite direction) | `-6` | negative |

Pattern: **dot product gets bigger when arrows point the same way, smaller/negative when they point different ways.** It IS a similarity signal.

**The problem with dot product alone:** its value is contaminated by arrow length. `[1,0] · [100,0] = 100` but `[1,0] · [1,0] = 1` — same direction, wildly different numbers. We need to strip out length.

**Part 4 — Norm (length).** Pythagoras, generalized.

```
norm([3, 4]) = √(3² + 4²) = √25 = 5
```

Square every element, sum them, take the square root. Works for any number of dimensions — for 1024 numbers, still the same idea.

**Part 5 — Putting it together.**

```
cosine_sim(a, b)  =  (a · b) / (norm(a) × norm(b))
```

"Take the dot product, then **divide out the lengths**. What's left is pure direction."

The lengths cancel: `[1,0] · [100,0] = 100`, divide by `(1 × 100) = 100` → `cosine_sim = 1`. Same direction, clean answer.

**Reference values:**

| Vectors | cosine_sim | Meaning |
|---|---|---|
| `[1, 0]` and `[1, 0]` | **1** | same direction |
| `[1, 0]` and `[0, 1]` | **0** | perpendicular / unrelated |
| `[1, 0]` and `[-1, 0]` | **-1** | opposite direction |

Always between -1 and +1. For embeddings: +1 = same meaning, 0 = unrelated, -1 = opposite meaning.

**Why it matters for RAG:** the entire retrieval step is cosine_sim applied to the query vector vs every stored chunk vector, sorted top-k. The rest of RAG (chunking, reranking, prompt construction) sits around this one formula.

---

### Q: Can you take a dot product if two vectors have different dimensions?

**No.** Dot product requires equal-length vectors.

**Why — the recipe doesn't work:**

```
[1, 2, 3] · [4, 5]  =  (1×4) + (2×5) + (3× ???)
                                         ↑
                               nothing to pair with
```

numpy crashes:

```python
>>> np.dot([1, 2, 3], [4, 5])
ValueError: shapes (3,) and (2,) not aligned
```

**Practical consequence for RAG:**

- Can't mix providers — OpenAI 1536-dim vs Jina 1024-dim are incompatible.
- Can't mix dimension choices within one model — all chunks in your index must be the same length as your query vector.
- Pick your model + dimensions **once**, use for everything.
- Changing model (or dimensions) → re-embed your entire corpus.

**Subtle related fact:** same length ≠ comparable. Even two 1024-dim vectors are only comparable if they came from the SAME model. Different models use different coordinate systems — cosine similarity between them would be meaningless noise.

**Rule:** same length AND same model = comparable.

---

### Q: In school I learned a "row × column" product. What was that?

That's **matrix multiplication** — closely related to dot product.

**Matrix = a grid of numbers** (rows across, columns down):

```
     col1  col2  col3
row1 [ 1,   2,   3 ]
row2 [ 4,   5,   6 ]
```

This is a 2×3 matrix.

**Matrix multiplication rule** — to multiply A × B:
1. Take row `i` of A
2. Take column `j` of B
3. Dot-product them
4. Put the result in cell `(i, j)` of the output

Tiny example:

```
A = [1, 2, 3]       B = [7, 10]
    [4, 5, 6]           [8, 11]
                        [9, 12]

C[0][0] = row 0 of A · col 0 of B = (1×7)+(2×8)+(3×9) = 50
C[0][1] = row 0 of A · col 1 of B = (1×10)+(2×11)+(3×12) = 68
...
C = [ 50,  68 ]
    [122, 167 ]
```

**Big insight:** every cell in the result matrix is a dot product. Matrix multiplication = a grid of dot products computed all at once.

**Why this matters for RAG:**

Naive similarity search:
```python
for chunk_vec in all_chunks:  # loop 10,000 times
    sim = cosine_sim(query, chunk_vec)
```

Matrix-math version (100–1000× faster):
```python
sims = all_chunks @ query     # ONE matrix-vector multiply
```

The `@` operator is matrix multiplication in numpy. Numpy hands the work to optimized C/GPU code that does all 10,000 dot products in parallel.

**What vector DBs do:** FAISS, HNSW, IVF indexes use tree/graph structures so you don't even compare to every chunk (sub-linear search). But they still rely on dot products / matrix math under the hood — just fewer of them. Lesson 2 introduces this layer.

**Connection:**

- **Dot product** = one operation on two equal-length vectors → one number
- **Matrix multiplication** = many dot products in a grid → a matrix of numbers
- Same principle (pair-wise multiply + sum). Matrix mult just organizes the bookkeeping.

---

### Q: What do vector DBs (FAISS, HNSW, IVF) actually do? Kid-level.

**The problem:** a box with 1 million cards, each with a short sentence. Someone asks "find the 5 closest in meaning to THIS sentence." Slow way: pick up every card, compare, score. 1 million comparisons. Forever.

**The clever idea — organize first:** sort the 1M cards into ~100 piles by topic (animals, space, cooking, etc.) BEFORE anyone asks. When a question comes in:
1. Figure out which 2 piles it belongs to → "animals" + "cooking"
2. Only compare the question to cards in those 2 piles (~20,000 cards)
3. Skip the other 98 piles (980,000 cards never touched)

**1,000,000 → 20,000 comparisons. 50× faster.** Same (or nearly same) result.

**Vector DBs do exactly this,** but with clever structures built from the embeddings themselves:

- **FAISS** (Meta) — a toolkit of many organizing tricks
- **HNSW** (Hierarchical Navigable Small World) — like a hiking trail map with big landmarks at top, small paths at bottom; you zoom in gradually
- **IVF** (Inverted File) — literal "sort into piles"

You don't need to memorize the names — just know vector DBs have smart shortcuts under the hood.

**What "sub-linear search" means:**

| Comparisons | Linear | Sub-linear |
|---|---|---|
| 1,000 cards | 1,000 | ~100 |
| 1,000,000 cards | 1,000,000 | ~1,000 |
| 1,000,000,000 cards | 1,000,000,000 | ~10,000 |

Linear = work grows in a straight line with collection size. Sub-linear = work grows MUCH slower than collection size. Collection gets 1000× bigger → work only gets 10× bigger. That's the magic.

**The catch — approximate results:** these shortcuts occasionally miss a slightly-relevant card that got sorted into a different pile. Good vector DBs are 95–99% as accurate as "compare to everything" but thousands of times faster. Worth it for RAG.

**Important:** the indexes don't replace the dot-product math — they just reduce how many times it runs. Cosine similarity, inner-dim rule, matrix mult — all still happening. Fewer times, smarter location.

**Lesson 2 preview:** Chroma wraps HNSW internally. You'll add chunks, query, and notice how fast it is even without optimizing. The pile-sorting happens for you — you just call `collection.query(...)`.

---

### Q: Why does the script call embed() once with query + plots together instead of twice?

That's **batching** — one of the most important production patterns in RAG.

```python
vecs_1024 = embed([QUERY] + MOVIE_PLOTS, dimensions=1024)
vecs_1024[0]      # query's vector
vecs_1024[1:]     # plots' vectors
```

One HTTP request with 9 strings → one response with 9 vectors.

**Why batch — four reasons:**

1. **Fewer network round trips.** Each HTTP call has ~50–200ms of overhead. 1 batched call = 1 overhead. 9 solo calls = 9 overheads.
2. **Lower total latency.** One batched call takes roughly as long as one small call. 9 items in 300ms vs 9 × 100ms = 900ms.
3. **Cheaper.** Per-request costs and rate limits (100 RPM free tier) add up fast if you call per-item.
4. **GPU efficiency server-side.** Embedding models run on GPUs that process 100 inputs barely slower than 1. Providers pass savings to you via speed/pricing.

**Production nuance — two phases in time:**

| Phase | When | What you embed |
|---|---|---|
| Indexing (offline) | Once, upfront | All chunks, in big batches |
| Query time (per request) | Every user question | JUST the query (1 text) |

At query time you DON'T re-embed chunks — they're already sitting in your vector DB from Phase 1.

**This lesson combines both phases** because there's no persistent DB yet. Re-running `main.py` re-embeds everything. Lesson 2 (Chroma) introduces the split — embed plots once and store, embed queries per-search.

**Batch-size limits (April 2026):**

| Provider | Max inputs/request |
|---|---|
| Jina | Up to 2048 texts |
| OpenAI | Up to 2048 inputs |
| Voyage | Up to 128 inputs |

Plus a total-token ceiling (~1M tokens/request). Most SDKs auto-split if you hand them a huge list.

**Rule:** always batch when you can. `for chunk in chunks: embed(chunk)` is the #1 beginner mistake — 100× slower and pricier than a single batched call.

---

### Q: When we truncate 1024 → 512, are those the first 512 numbers of the full vector?

**Yes**, but they get **renormalized** before the API returns them.

**Why renormalization happens:**

Full vectors are trained to have length 1 (unit vectors). When you drop half the numbers, length changes:

```
full_vector = [0.1, 0.2, 0.3, 0.927]        length = 1.0 ✓

truncated (raw) = [0.1, 0.2]                 length ≈ 0.224 ✗

renormalized = [0.447, 0.894]                length = 1.0 ✓
```

The **ratio is preserved** (`1:2` in both cases). Direction unchanged — just rescaled.

Our `cosine_sim` divides by norms anyway, so the renormalization doesn't affect our scores. It matters more for vector DBs that assume unit-length input so they can skip the division.

**The real Matryoshka magic isn't the arithmetic — it's the training.** A regular model: truncating half the dims destroys meaning. A Matryoshka-trained model: the first 512 dims were deliberately trained to be a standalone high-quality embedding. Like Russian dolls — each smaller doll is complete, not just a broken piece. In 2026, all major models are Matryoshka-trained (Jina v3, OpenAI text-3, Voyage 4, Cohere v4, Gemini, Nomic v1.5).

---

### Q: Why do rankings shift slightly between 1024 and 512? Is it because direction changed?

**No — direction doesn't change from truncation+renormalization.** The shifts come from **information loss**.

The 512-dim vector lives in a smaller space with less room to distinguish things. Dropping the last 512 numbers discards fine-grained info that was encoded there.

**Zoom analogy:** Google Maps at two zoom levels.
- **High zoom (1024-dim):** every street, every building visible. Two nearby cafés clearly distinct.
- **Low zoom (512-dim):** city outline and districts only. Two nearby cafés now appear at the "same spot."

The low-zoom view is still accurate — you find "downtown vs suburb" just fine. But fine-grained "which café" distinctions get lost.

**What you saw in your actual output:**

```
1024-dim:                       512-dim:
1–4. Ocean's 11, F&F,           1–4. SAME top 4
     Inception, The Martian     
5. Her             (0.453)      5. Penguins        (0.465) ← swap
6. Penguins        (0.448)      6. Her             (0.460) ← swap
7–8. Hereditary, The Notebook   7–8. SAME
```

Top 4 (relevant results) = **identical.** Tail (position 5–6) = reshuffled. The reshuffle is meaningless — Her and Penguins are both equally unrelated to "a heist in space"; tiny distinctions between them live in the lost dimensions.

**Matryoshka's promise: quality degrades gracefully.** Top-k stays stable; tail gets fuzzier.

**Different scores (0.604 → 0.620):** cosine scores in 1024-dim space aren't directly comparable to scores in 512-dim space. Different vector spaces, different scales. Focus on rankings, not absolute numbers.

---

### Q: So smaller space = less information = less accuracy?

**Yes — but the accuracy hit depends on the task:**

| Task | Accuracy hit at 512 dims |
|---|---|
| Top-5 retrieval (most RAG) | <1% — basically free |
| Top-1 exact match | 1–3% |
| Tail ranking stability | Larger — tail reshuffles |
| Near-duplicate detection | Significant — keep full dims |

Matryoshka is called **graceful degradation** — you don't fall off a cliff. You trade tiny fine-grained accuracy for 2× faster search and 2× less storage. For customer-support KB retrieval (this track's end goal), truncating to 512 is effectively free quality-wise and a big operational win. Most production RAG systems do this.

**One-liner:** smaller space → less information → less accuracy, but Matryoshka makes that loss *much* smaller than the info loss would suggest, because the early dimensions were trained to carry the most weight.

---

### Q: Explain the storage calculation: 100,000 × 1024 × 4 bytes ≈ 400 MB

**Each number in the formula:**

- **100,000** — number of chunks in a hypothetical customer-support KB (~10K articles × 10 paragraphs each)
- **1024** — dimensions per embedding (Jina v3 default)
- **4 bytes** — memory per number. Embeddings stored as **float32** = 32-bit floats = 32 ÷ 8 = 4 bytes per number

**Step by step:**

```
Step 1 — bytes per chunk:
  1024 numbers × 4 bytes = 4,096 bytes (~4 KB) per chunk

Step 2 — bytes for whole collection:
  100,000 chunks × 4,096 bytes = 409,600,000 bytes

Step 3 — convert to MB (1 MB ≈ 1,000,000 bytes):
  409,600,000 ÷ 1,000,000 = 409.6 MB ≈ 400 MB
```

**Number formats you'll see:**

| Format | Bytes/number | Precision | Used for |
|---|---|---|---|
| float64 | 8 | very precise | scientific computing |
| **float32** | **4** | **standard** | **most ML, embeddings** |
| float16 | 2 | reduced | compressed storage |
| int8 | 1 | heavily quantized | aggressive compression |
| binary | 0.125 (1 bit) | yes/no per dim | extreme compression |

**Matryoshka storage savings (same 100K chunks):**

- 1024 dims × float32 = **400 MB**
- 512 dims × float32 = **200 MB** (2× savings, ≈ same retrieval quality)
- 512 dims × float16 = **100 MB** (4× savings, still great quality for retrieval)

**Scaling context:**

| KB size | Chunks | Storage (1024 × float32) | At 512 × float32 |
|---|---|---|---|
| Startup docs | 1K | 4 MB | 2 MB |
| Mid-size company | 100K | 400 MB | 200 MB |
| Stack Overflow-scale | 10M | 40 GB | 20 GB |
| Wikipedia | 50M | 200 GB | 100 GB |

Small corpora fit on your laptop. Wikipedia-scale needs specialized infra (Qdrant, Milvus with disk-backed indexes) because you can't hold everything in RAM. That's why dimensions matter — every byte per vector multiplies across millions of rows.

---

### Q: How "deep" are embeddings? Can they match a movie NAME to its PLOT description?

**Yes — for things the model saw often during training.** This is called **parametric memory** or **world knowledge**.

Training corpora have billions of tokens from the web, Wikipedia, books. The model saw thousands of sentences like:
- "The Martian is a 2015 film about an astronaut stranded on Mars."
- "Watched The Martian last night — great survival story on the red planet."

Over training, the model learned that "The Martian" keeps showing up next to words like "astronaut," "Mars," "survival," "Ridley Scott." Its embedding lands in **the same region of the meaning-map** as descriptions of astronaut-survival — even though the phrase contains none of those words itself.

**When name → plot retrieval works vs fails:**

| Case | Works? | Why |
|---|---|---|
| Famous movie ("The Martian", "Inception") | ✅ Reliably | Well-represented in training |
| Obscure indie film | ❌ Usually no | Too few mentions |
| Generic title ("Her", "It", "Up") | ⚠️ Ambiguous | Model confused by dual meanings (pronoun vs movie) |
| New release post-training | ❌ No | Model never saw it |
| Internal product/SKU names ("DOC-4521") | ❌ No | No training signal |
| Made-up words | ❌ No | Random spot on the map |

**Big implication for RAG:** your internal IDs and product names are meaningless to the model. You MUST embed the actual content (description, policy, article body) — because text is what the model understands. Names/IDs are brittle; content is robust.

**Depth depends on training data:**
- General models (Jina v3, OpenAI 3-small) → broad shallow knowledge of everything
- Domain models (legal-BERT, BioBERT) → deep specialized knowledge, weaker on general topics
- Fine-tuning lets you bake your domain's knowledge into embeddings (expensive but powerful)

---

### Experiment log: Query "The Martian" across 1024 / 512 / 128 dims

Ran the script with:
- QUERY = `"The Martian"` (just the name, no description)
- Added a 9th entry: Ocean's Eleven plot **without** the "Ocean's Eleven" prefix
- Tested three dimension sizes

**Top rankings:**

```
1024 dims:  Martian → Penguins → Her → noname_11 → Ocean's 11 → Hereditary → Notebook → F&F → Inception
 512 dims:  Martian → Penguins → Her → noname_11 → Ocean's 11 → Hereditary → Notebook → F&F → Inception  (identical)
 128 dims:  Martian → Penguins → noname_11 → Her → Hereditary → Notebook → Ocean's 11 → F&F → Inception  (shuffle)
```

**Takeaways confirmed:**

**1. Parametric memory is real.**
Query "The Martian" → Martian plot at #1 with 0.724, wide 0.166 gap to runner-up. The query and plot share zero words. Pure world knowledge in action.

**2. Anchor words can HURT retrieval when query is about a different topic.**
- With name prefix: `"Ocean's Eleven — A smooth-talking ex-con..."` scored **0.461**
- Without name: `"A smooth-talking ex-con..."` scored **0.478** — HIGHER

The name "Ocean's Eleven" pulls the chunk's embedding toward Vegas/casino/heist neighborhood — further from "The Martian" than a generic crew-planning plot would be. **Lesson for production:** including strong topic anchors in a chunk can hurt retrieval when queries don't match those anchors.

**3. Genre ≠ semantic cluster.**
March of the Penguins ranked #2 (above Inception, a sci-fi heist). Why? "The Martian" sits near "survival in hostile environment" on the meaning-map. Antarctica = same cluster. Inception = urban/dream/corporate = different cluster entirely. The model thinks about "what is this *about*," not about genre categories.

**4. Matryoshka degrades gracefully.**
1024 ↔ 512 dims → **identical ordering** across all 9 results. Perfect. At 128 dims, meaningful shuffle happened (Ocean's 11 dropped 5→7, noname_11 rose 4→3) but top-2 stayed rock-solid. Graceful degradation in action.

**5. Scores drift with dimension count.**
- Martian plot: `0.724 → 0.733 → 0.791` as dims shrink 1024→512→128
- NOT because match got better — fewer dimensions means random pairs look more similar (less room to differ), so all scores drift up.
- **Rule:** cosine scores are only comparable WITHIN a dimension setting. Never compare across dims.

---

### Q: Does the same token have different vectors based on the sentence?

**YES — this is the defining breakthrough of transformers.**

**The example:** the token `bank`
- "I deposited money at the **bank**" → vector lands near money/deposit/account/finance
- "I sat on the river **bank**" → vector lands near river/water/shore/grass

Same 4 letters. Completely different hidden vector in each sentence.

**Before transformers (pre-2017):** static word embeddings (Word2Vec, GloVe) assigned ONE fixed vector per word regardless of context. "bank" = same vector everywhere. Could not distinguish finance bank from river bank.

**With transformers:** vectors are **contextual** — each token's hidden vector is shaped by its neighbors in the sentence.

**The mechanism — self-attention:** in each transformer layer, every token "looks at" every other token and asks "which of you should influence my meaning?" It weights attention toward relevant neighbors and absorbs their semantic signals. After 12–24 layers of this, each token's vector is a distilled summary of its meaning **in that specific sentence**.

**In Sentence A:** `bank` attends heavily to `money`, `deposited` → absorbs financial semantics.
**In Sentence B:** `bank` attends heavily to `river`, `sat` → absorbs nature semantics.

**Named breakthrough:** Vaswani et al. 2017 — *"Attention Is All You Need"* — the founding transformer paper. Every modern LLM (GPT, Claude, Gemini, Llama) and embedding model uses this. Embedding models are smaller cousins of LLMs using the same attention trick.

**Implication:** when people say "the embedding for 'king' minus 'man' plus 'woman' equals 'queen'" — that's the OLD static embeddings. Modern contextual models don't cleanly support that because each token's vector depends on context.

---

### Q: Does averaging vectors preserve "a bit of each"?

**YES — it's a real property of vector math.** Pooling (averaging) is how we combine per-token vectors into one sentence vector.

**Color-mixing analogy (RGB):**
- Red `[255, 0, 0]` + Green `[0, 255, 0]` averaged = `[127.5, 127.5, 0]` = muddy yellow — a bit of red, a bit of green.
- Add Blue → all three averaged = `[85, 85, 85]` = gray. Every color contributed 33% — "bit of each" but muted.

Each dimension averages independently. Dimension 0 (red channel) averages the red components. Dimension 1 (green) averages the greens. Same principle in 1024 dims — each dim averages its own "feature" across all tokens.

**Why it preserves meaning:** the embedding model is trained so similar tokens have similar directions. When you average:
- **Similar tokens reinforce** — their shared direction stays strong in the average
- **Different tokens partially cancel** — their conflicting directions weaken in the average

Example — sentence *"The cat chased the mouse"*:
- `cat`, `mouse` → animal-themed vectors point similar directions → reinforce
- `the`, `chased` → grammatical/generic → contribute small amounts in various directions → partially cancel
- Final vector: strong animal signal, weaker hints of "action" and "article"

**Result:** the averaged vector captures the sentence's **dominant themes**. Exactly what we want for semantic search.

**Why long sentences dilute:** short sentence = few tokens = each contributes meaningfully. Long sentence = 1000+ tokens = each contributes 0.1% = themes smear and average toward a generic vector. Blurry landscape thumbnail again.

**Distributed representation (the deeper principle):** each dimension isn't tied to a word — it encodes some learned feature (something like "formal tone," "about food," "past tense"). Individual dimensions often have no clean human-interpretable name. Meaning is spread across many dimensions; averaging works because each dimension combines its own feature independently.

**Nuance — pure averaging is dumb:** mean pooling weights every token equally. "The" gets the same weight as "elephant." Smarter models use **attention pooling** — a learned weighted average where semantically-heavy tokens like "elephant" get higher weight (~0.15) and filler like "the" gets tiny weight (~0.01). Jina v3 uses learned pooling; OpenAI uses attention pooling. Same "bit of each" principle, just with smart weights.

---

### Q: What do "heist," "Ocean's Eleven," and "The Martian" refer to?

- **"a heist in space"** — not a real movie, just the made-up demo query. "Heist" = a carefully planned robbery (of a bank, casino vault, etc). "In space" = set in outer space.
- **Ocean's Eleven** — 2001 Hollywood heist movie. A crew of 11 specialists robs three Las Vegas casino vaults at once. Set in Vegas, not space.
- **The Martian** — 2015 movie (Matt Damon). An astronaut is stranded on Mars and has to survive alone until rescue. Set entirely in space/on Mars. No heist.

The query `"a heist in space"` is deliberately impossible — no plot in the corpus is *both* a heist AND in space. Keyword search returns zero matches. But embeddings rank Ocean's Eleven (heist, not space) and The Martian (space, not heist) high because the query's meaning-map pin lands between the two clusters.



## Quizzes

Try to answer each from memory before peeking. Answers at the bottom.

---

**Q1 — Embeddings 101.** Your teammate hands you a 1024-dim embedding vector and says "this is The Martian's plot." You feed it directly into `json.dumps()` to send to a customer. They reply: "I can't read any of this, what is it?" What do you tell them, in one sentence?

**Q2 — Cosine scores.** You run a query against your knowledge base and get these top-3 scores: `[0.02, 0.01, -0.03]`. What does this tell you about your query and your corpus?

**Q3 — Matryoshka tradeoff.** You're deploying a RAG system with 10 million chunks. You're torn between `dimensions=1024` and `dimensions=256`. What are the three tradeoffs you're weighing, and what's a reasonable default to try first?

**Q4 — Batching.** You write `for chunk in chunks: vec = embed(chunk)`. The indexing job takes 45 minutes. Your lead asks you to make it faster without changing providers or models. What do you change, and roughly how much faster should it get?

**Q5 — Parametric memory vs content.** A PM says "let's index our article IDs (DOC-1234, DOC-5678, etc.) so users can search by ID and find related articles." Why is this a bad idea, and what should you index instead?

---

### Answers

**A1:** An embedding is a numeric fingerprint, not readable text. It's only useful for comparing to OTHER embeddings — you can't reconstruct the original text from it, and humans can't read it. Send the original chunk text + metadata if they want to see the content.

**A2:** Your query has no semantic match in the corpus. All scores are near zero or negative — meaning the query lands in a part of the meaning-map that nothing in your corpus is near. Two likely causes: (1) the info isn't in your corpus at all, or (2) the query uses vocabulary so different from the corpus that embeddings can't bridge it (consider chunking strategy or query rewriting later).

**A3:** Three tradeoffs: (1) **storage & search speed** — 1024 dims is 4× more bytes and 4× slower to search than 256; (2) **retrieval quality** — 1024 preserves more fine-grained distinctions, 256 might shuffle tail rankings on similar chunks; (3) **cost at scale** — 10M chunks × 1024 dims × 4 bytes = ~40GB RAM/disk; at 256 dims it's ~10GB. Reasonable default: **start at 512 dims** (middle ground, usually indistinguishable from 1024 for top-k retrieval, 2× storage savings over 1024).

**A4:** Replace the per-item loop with a single batched call: `vecs = embed(chunks, dimensions=...)` sending 100–1000 items per API call. You'll go from 1 API round-trip per chunk to 1 round-trip per batch. For thousands of chunks, roughly **10–100× faster** — network overhead dominated the old version, and now it's amortized across the batch. Gotcha: watch out for per-request input limits (~2048 items or ~1M tokens for most providers).

**A5:** Article IDs like "DOC-1234" were never in the embedding model's training data — they have no learned associations with anything. An embedding of "DOC-1234" lands in a random spot on the meaning-map. Queries won't cluster with related IDs, and semantic search breaks entirely. **Index the article content instead** (title, body, key sentences), optionally with the ID stored as *metadata* so you can still filter or cite by ID after retrieval. Names/IDs are brittle; content is robust.
