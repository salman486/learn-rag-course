# Lesson 6 — Reranking — the cross-encoder layer

Lesson 5 got hybrid retrieval to an MRR of 1.0 on easy queries. Today we deal with the queries where hybrid still loses — paraphrased questions, near-duplicate docs, adversarial wording.

The fix is a **second stage**: let the fast retriever cast a wide net of candidates, then hand the top 15 or so to a slow-but-accurate model that reads each `(query, doc)` together. That second model is called a **reranker**, and under the hood it's almost always a **cross-encoder**.

This tour walks through:

- Why bi-encoders (lessons 1–5) lose information that cross-encoders can recover.
- The two-stage architecture: wide-recall retriever → precise reranker → LLM.
- Two flavors of reranker — hosted API (Jina) and local cross-encoder (ms-marco-MiniLM).
- Three engineered queries that show when reranking wins, when it's neutral, and when it can't save you (GIGO).
- The 2026 reranker landscape and why calibrated scores matter.

The corpus is 30 support tickets — the 20 from lesson 5 plus 10 new **adversarial** ones (near-duplicates with the same surface keywords but different root causes). That's what makes the reranker's value visible.

**Gloss**
- wide net → a big loose catch. Technical: retrieve many rough candidates.
- second stage → the next step in a pipeline. Technical: a second model that refines the first model's output.
- adversarial → designed to fool. Technical: examples crafted to mislead a model in a specific way.

## 1. 30 tickets — 20 from lesson 5 + 10 near-duplicates

_Code anchor: `lesson-06/agent-1/main.py` L20_

This line points at the 30-ticket corpus. Read it like a small customer-support database.

The first 20 tickets are **exactly the same** as lesson 5 — you already know them. The new 10 tickets (ticket-21 through ticket-30) are engineered to stress-test a retriever. Each of them is a **near-duplicate** of an existing ticket: same domain, heavy keyword overlap, completely different root cause.

Take the pair that our first query will target:

- **ticket-03** — editor drops the user to the home screen when they open a large attachment. Contains a memory-allocation failure. A **crash**.
- **ticket-21** — editor freezes for 30–90 seconds on a large attachment but **never** kicks the user out. CPU-bound text extraction, memory stays flat. Not a crash, a **hang**.

A query that says "users see freeze but not crash when opening attachments" should resolve to ticket-21. But BM25 and the bi-encoder both see massive surface overlap — "editor, large, attachments" — between the two tickets. A bi-encoder has to decide which one is closer in meaning without ever letting the query and the doc influence each other's representation. It often picks wrong.

The cross-encoder, which you'll meet in a few steps, can read the query and the doc jointly. Its attention layers can learn that the phrase "but not crash" should DEMOTE ticket-03, even though every other word matches.

That's the whole game today — a reranker resolves ties that the first-stage retriever can't.

**Gloss**
- near-duplicate → two things that look alike but aren't. Technical: two documents with heavy keyword overlap that describe different root causes.
- bad twin / decoy → the wrong sibling in a look-alike pair. Technical: an adversarial document that surface-level retrieval over-ranks.
- root cause → the real underlying reason. Technical: the actual mechanism producing the bug, not just the symptom.
- resolve ties → pick the correct one when two things look equal. Technical: disambiguate candidates that have similar retrieval scores.

## 2. Bi-encoder: embed query and doc separately, compare with cosine

_Code anchor: `lesson-06/agent-1/main.py` L106–112_

A quick recap before we introduce the new idea. Through lessons 1–5 you used **bi-encoders**.

The mental model is two islands with a bridge in between. The query sits on one island. Every document sits on the other island. To compute a "how close are they?" number, you ship both ends to the bridge (the cosine similarity) and measure.

Mechanically:

```text
vec_q   = embed(query)      # one pass through the model
vec_d_i = embed(doc_i)      # one pass per doc, done ONCE at ingest time
score   = cosine(vec_q, vec_d_i)
```

Two key properties fall out of this design:

1. **You can pre-compute `vec_d_i` for the whole corpus.** That's why Chroma works — embed everything once, store it, do cheap vector math at query time. HNSW then turns "find me the nearest vectors" into a sub-linear lookup.
2. **The query never sees the doc tokens and the doc never sees the query tokens.** Each side is encoded in isolation. The embedding has to summarize "everything anyone might ever ask about me" into one vector before the actual question arrives. That's a lossy compression, and it's the ceiling of bi-encoder quality.

Bi-encoders are FAST, SCALABLE, and LOSSY. For a million-doc corpus that's the only option as a first stage — nothing else has the recall-per-millisecond.

But on paraphrased queries, or when two docs are near-duplicates (like ticket-03 and ticket-21), the compression loss shows up as wrong rankings.

**Gloss**
- bridge → a connecting path. Technical: cosine similarity — the scalar that compares two vectors.
- ceiling → the maximum limit. Technical: the upper bound on quality you can achieve with this architecture.
- lossy compression → squeezing something into a smaller form and losing detail. Technical: reducing a text to a fixed-size vector loses information that only matters for specific queries.
- recall-per-millisecond → how many correct answers you surface per unit of time. Technical: retrieval quality normalized by latency budget.

## 3. Cross-encoder: query and doc through the model TOGETHER, one scalar score

_Code anchor: `lesson-06/agent-1/main.py` L228_

This is the heart of the lesson.

A **cross-encoder** is a transformer that takes the query and ONE candidate document and puts them through the network **together**, as a single packed input. There's no separate "query vector" and "doc vector" — there's one joint representation, and one scalar relevance score at the end.

```text
bi-encoder:       vec_q = f(query)          vec_d = f(doc)       score = cosine(vec_q, vec_d)
cross-encoder:    score = g(query, doc)     # [CLS] query [SEP] doc [SEP] — one forward pass
```

The line above this comment — `model.predict(pairs)` — runs that forward pass. Each row in `pairs` is a `[query, doc]` pair. The model returns one number per pair.

**Why this matters: cross-attention.** Inside the transformer, every token can attend to every other token. In a bi-encoder, the query's tokens only attend to other query tokens (and same for the doc). In a cross-encoder, a query token can attend to a doc token and vice versa. The model can learn things like:

> When the query says "but not crash" and the doc says "memory allocation failure" — those contradict. Down-weight this pair.
>
> When the query says "but not crash" and the doc says "memory usage stays flat" — those align. Up-weight this pair.

That "read them together" ability is what saves ticket-21 on Query A.

Concrete food analogy — query = "bake lasagna", doc = "preheat to 375 then assemble noodles and cheese". A bi-encoder sees two similar cooking vectors but no direct word match with "bake". A cross-encoder's attention can learn "preheat to 375" IS baking, "assemble noodles and cheese" IS the recipe, therefore this IS the answer — because it reads both strings at the same time and can form that link.

Output shape: one scalar per pair. That's it. Not two vectors, not a distance — a relevance score.

**Gloss**
- heart of the lesson → the most important part. Technical: the core mechanical distinction the lesson is built around.
- forward pass → one run through a neural network. Technical: one execution of the model from input to output, no weight updates.
- attend to → pay attention to, consider. Technical: the attention operation — a weighted lookup between sets of tokens in a transformer.
- align / contradict → point the same direction / opposite directions. Technical: the signal the cross-encoder attention can pick up when query and doc tokens support or deny each other.

## 4. Why cross-encoders can't be pre-indexed

_Code anchor: `lesson-06/agent-1/main.py` L216_

There's a tax on that "read together" power: **you can't pre-index a cross-encoder's output.**

With a bi-encoder you compute every `vec_d_i` ONCE at ingest time. At query time you only have to embed the new query and do nearest-neighbor search. The corpus vectors sit in Chroma forever.

With a cross-encoder the score depends on BOTH the query and the doc. You can't compute `g(query, doc_i)` until you see the query. There's nothing to store.

Napkin math for why that matters. Imagine a corpus of 1,000,000 documents and a cross-encoder that takes 100 ms per pair on a GPU:

```text
1,000,000 docs × 100 ms per forward pass
= 100,000,000 ms
= 100,000 seconds
≈ 27.8 hours per query
```

Nobody waits 28 hours for a search result. So cross-encoders are **never** used as a first stage in production. They are always a second stage: you take a **small candidate set** (15, 50, maybe 100) from the fast retriever, and only run the cross-encoder on those.

That's also the one knob on the line above — the `CrossEncoder(LOCAL_RERANKER_MODEL)` constructor loads the model, and then `.predict(pairs)` runs it over your N candidates in a batch. N is the cost multiplier. Halve N, halve the cost.

The overall shape of the cost is `O(N × forward_pass)`, NOT `O(corpus_size)`. A corpus can grow from 1k to 1M docs and the reranker's per-query cost does not change. The first-stage retriever's cost grows with the corpus (that's what HNSW / inverted indexes manage), and the reranker sits BEHIND the retriever eating a fixed-size candidate list.

**Gloss**
- tax → a cost you pay. Technical: a latency penalty you accept in exchange for a capability.
- napkin math → rough back-of-envelope calculation. Technical: order-of-magnitude estimate, not a tight bound.
- knob → something you can turn. Technical: a tunable hyper-parameter.
- sits BEHIND → comes after in the pipeline. Technical: the second stage that only runs on the output of the first stage.

## 5. Two-stage: hybrid (wide) → reranker (narrow)

_Code anchor: `lesson-06/agent-1/main.py` L237–241_

Here's the whole two-stage pattern in three lines. Read them top to bottom.

```python
hybrid = search_hybrid(collection, bm25_index, query, k=RERANK_CANDIDATES)  # 15 docs
candidates = [(doc_id, id2text[doc_id]) for (doc_id, _s) in hybrid]
return jina_rerank(query, candidates, top_k=k)                              # 5 docs
```

Visually:

```text
                     stage 1 (wide, fast)          stage 2 (narrow, precise)
  query  ──►  BM25 + dense + RRF  ──►  top 15  ──►  cross-encoder  ──►  top 5  ──►  LLM
                        30 docs                         15 pairs             answer
                         (O(N))                      (O(candidates))
```

The metaphor is a **funnel**. The mouth is wide — we want RECALL, i.e. make sure the right answer is SOMEWHERE in the top 15. We don't care if it's at rank 1 yet. The neck is narrow — PRECISION, i.e. put the right answer at rank 1 of our final 5.

RERANK_CANDIDATES = 15 is our funnel mouth. That number is the main dial you tune:

- **Smaller (5–10)**: cheaper, but if the first stage ranked the correct doc at position 8 and you truncate to top-5, the reranker never sees it. You can't rerank what wasn't retrieved.
- **Larger (50–100)**: more latency (every extra candidate is another cross-encoder forward pass), but you give the reranker more chances to find the right answer.

2026 default for production RAG: first-stage hybrid + second-stage reranker gives **+25–40% precision** for **+50–400 ms latency** depending on which reranker. That's the empirical number you'll see in recent papers and vendor blog posts.

**Gloss**
- funnel → a wide-top, narrow-bottom shape. Technical: a pipeline that over-retrieves for recall then filters for precision.
- dial → something you adjust. Technical: a hyper-parameter controlling a quality/latency trade-off.
- empirical → measured in practice. Technical: derived from benchmarks, not from theory.

## 6. Jina reranker API — request and response shape

_Code anchor: `lesson-06/agent-1/main.py` L189–204_

The hosted reranker call looks almost identical to the Jina embeddings call you've seen since lesson 1 — same auth, same `requests.post`, different endpoint.

**Request shape:**

```python
requests.post(
    "https://api.jina.ai/v1/rerank",
    json={
        "model": "jina-reranker-v2-base-multilingual",
        "query": query,
        "documents": [doc_text_1, doc_text_2, ...],   # 15 strings
        "top_n": 5,                                    # return only top-5
    },
)
```

**Response shape:**

```json
{
  "results": [
    { "index": 7, "relevance_score": 0.91 },
    { "index": 3, "relevance_score": 0.62 },
    ...
  ]
}
```

Two small but important details:

1. **`index` is the position in the input list, NOT your doc_id.** That's why the Python code is `candidates[idx][0]` on the line below — we map the index back to the ticket-id we passed in. Classic off-by-one trap if you forget.
2. **`relevance_score` is on a [0, 1] range but NOT calibrated.** "Calibrated" would mean `0.5` reliably means "coin-flip relevant" across different queries. Jina v2 doesn't guarantee that. The scores are usable for **ordering within a single query** (0.91 beats 0.62) but you can't set a global threshold like "answer iff score > 0.5" and trust it across queries. That limitation is the whole reason step 13 will walk through the 2026 landscape — newer rerankers like Cohere and ZeroEntropy offer calibrated scores precisely to unlock thresholding.

Cost baseline for Jina v2: ~110 ms p95, $0.30 per 1,000 queries, 100+ languages. It's the value pick — cheap, fast, multilingual, good enough for most production cases.

**Gloss**
- auth → authentication. Technical: the header that proves you're allowed to call the API.
- off-by-one trap → a bug where you index one position wrong. Technical: confusing zero-based with one-based indexing, or mixing up two parallel lists.
- calibrated → scores with stable meaning across queries. Technical: a score of 0.5 means the same probability of relevance whether you queried for cats or lasagna.
- value pick → the cheap-but-still-good option. Technical: best quality-to-cost ratio in a product category.

## 7. Local cross-encoder via sentence-transformers — MS-MARCO trained

_Code anchor: `lesson-06/agent-1/main.py` L211–217_

Same job, different delivery — this time the cross-encoder runs on YOUR machine.

`sentence-transformers` is a HuggingFace-ecosystem library. `CrossEncoder` is its wrapper for the exact class of model we care about: transformer + a scoring head that turns `[CLS] query [SEP] doc` into a single number. It handles batched forward passes, GPU placement if available, and tokenization — you hand it a list of `[query, doc]` pairs and get back a list of scores.

The model we load, `cross-encoder/ms-marco-MiniLM-L-6-v2`, has a nice lineage:

- **MS MARCO** = Microsoft MAchine Reading COmprehension. A dataset of ~8 million real search queries harvested from Bing, each labeled with which passages actually answered them. It's the de-facto training set for English-language retrievers. If you've seen "beats previous state of the art on MS MARCO dev" in a paper, this is the dataset.
- **MiniLM** = a 6-layer distilled transformer (the full BERT is 12 layers). Small enough to run on a CPU without a GPU; fast enough for real-time reranking of 15–50 candidates. Roughly 22 million parameters.
- **L-6-v2** = sixth iteration of the 6-layer variant, with the updated training recipe.

Latency on a modern laptop (no GPU): ~130 ms for 16 pairs, so about 8 ms per pair. On a small GPU (say a T4): closer to 30 ms for 16 pairs. The heavier cousin `bge-reranker-v2-m3` is slower but scores noticeably higher on multilingual benchmarks.

**Cost model: zero dollars per query**, but you pay in ops overhead:

- ~90 MB model download on first call (from `huggingface.co`).
- ~200 MB RAM resident once loaded.
- Compute cost — CPU or GPU cycles — lives in your own infrastructure bill, not on someone else's API.

Note the lazy-load pattern above this code: `_LOCAL_RERANKER = None` as a module-level cache, populated on first `_load_local_reranker()` call. That means if you only want to use the API path, you never pay the startup tax. Classic pay-per-use initialization.

**Gloss**
- delivery → how something is served to you. Technical: the deployment model — hosted API vs local binary.
- de-facto → accepted as standard even without a formal decision. Technical: the benchmark everyone compares against because everyone else does.
- distilled → a smaller model trained to mimic a bigger one. Technical: knowledge distillation — transferring behavior from a large teacher model into a compact student model.
- lineage → where something descends from. Technical: the training provenance — which parent models and datasets produced this one.
- ops overhead → day-to-day operational work. Technical: the sysadmin cost of running a model yourself: model weights storage, updates, monitoring, scaling.

## 8. Query A — hybrid picks the crash ticket, reranker flips to the freeze ticket

_Code anchor: `lesson-06/agent-1/main.py` L299_

**Query A — reranker wins cleanly.**

Query: `"users see freeze but not crash when opening attachments"`

Expected output from the run:

```text
Dense                 Hybrid (RRF)          Hybrid+Rerank API      Hybrid+Rerank Local
1. ticket-21 (0.61)   1. ticket-03 (0.09)   1. ticket-21 (0.64)    1. ticket-21 (+4.66)
2. ticket-03 (0.55)   2. ticket-21 (0.09)   2. ticket-03 (0.29)    2. ticket-28 (+2.11)
3. ticket-17 (0.45)   3. ticket-05 (0.08)   3. ticket-28 (0.29)    3. ticket-03 (-2.60)
4. ticket-28 (0.43)   4. ticket-17 (0.08)   4. ticket-05 (0.08)    4. ticket-05 (-6.04)
5. ticket-24 (0.37)   5. ticket-07 (0.08)   5. ticket-17 (0.07)    5. ticket-15 (-8.39)
```

Look at the second column — **Hybrid ranks ticket-03 at position 1**. Ticket-03 is the one about the editor DROPPING the user to the home screen on large attachments — a crash with a memory allocation failure. That's wrong. The query explicitly says "freeze but NOT crash".

Look at the third and fourth columns — **both rerankers flip it**. Ticket-21 (the actual freeze-but-not-crash ticket) moves to rank 1, and ticket-03 slides down.

Why did hybrid miss? BM25 sees "editor, large, attachments" and matches ticket-03 with very high term-frequency alignment. The bi-encoder also ranks ticket-03 competitively because its overall vector is close to the query's — it can't isolate the "NOT crash" signal without joint attention. RRF fuses those two and ticket-03 wins.

Why did the reranker win? Its cross-attention layers can read the WHOLE query and the WHOLE doc together. The token "crash" in the query attends to "memory allocation failure" in ticket-03 and "memory usage stays flat" in ticket-21. The negation "but not" flips the signal. The model was trained on 8 million MS-MARCO pairs where exactly this kind of polarity-sensitive matching is the training objective. It has seen this pattern.

One caveat worth noting: the **local reranker** (column 4) also gets ticket-21 at rank 1, but slots ticket-28 at rank 2 instead of ticket-03 — it's picking up on "freezes when the user opens Settings" from ticket-28's body. That's a different model with a different training distribution making a defensible-but-different call. Rerankers disagree with each other at the margins. Don't treat any one of them as gospel.

**Gloss**
- flip it → reverse it. Technical: swap the rank order of two items.
- polarity-sensitive → sensitive to "yes vs no" or "is vs is not". Technical: the model distinguishes affirmative from negative statements with the same surface words.
- at the margins → at the edges, in the close-call cases. Technical: on examples near a decision boundary where small signal differences swing the ranking.
- gospel → unquestionable truth. Technical: an authoritative answer you should not second-guess — something a model's output usually is NOT.

## 9. Query B — hybrid already at rank 1, reranker adds latency but no accuracy

_Code anchor: `lesson-06/agent-1/main.py` L306_

**Query B — reranker neutral.**

Query: `"ATLAS-7700 unit takes two minutes to reach ready state on cold power-on"`

Expected output:

```text
Dense                Hybrid (RRF)          Hybrid+Rerank API      Hybrid+Rerank Local
1. ticket-11 (0.76)  1. ticket-11 (0.10)   1. ticket-11 (0.93)    1. ticket-11 (+8.57)
2. ticket-27 (0.46)  2. ticket-27 (0.09)   2. ticket-27 (0.16)    2. ticket-27 (-4.90)
3. ticket-15 (0.31)  3. ticket-15 (0.09)   3. ticket-09 (0.10)    3. ticket-15 (-9.42)
4. ticket-29 (0.27)  4. ticket-29 (0.08)   4. ticket-24 (0.09)    4. ticket-09 (-9.93)
5. ticket-28 (0.25)  5. ticket-19 (0.08)   5. ticket-15 (0.08)    5. ticket-19 (-11.17)
```

Every column puts ticket-11 at rank 1. The query literally paraphrases the ticket title ("Unit takes over two minutes to reach ready state on initial power-on" + SKU). BM25 matches the rare token ATLAS-7700. The bi-encoder matches on semantic similarity. The cross-encoder agrees. Every layer votes for the same answer.

**Teaching moment**: reranking is not a free lunch. On this query you pay the reranker's latency — roughly 300–1000 ms extra on top of the ~50 ms hybrid — and get **zero accuracy improvement**. Rank 1 was already correct before you called the reranker.

This is the same principle as the hybrid-dilution failure from lesson 5 (Q6 of that chat — "sometimes adding BM25 makes dense worse on its best queries"). Adding a layer can help, can be a no-op, or can hurt. The only reliable way to know which is to **measure per query type on your own traffic**. A/B the reranker on a held-out validation set, split results by query pattern (exact-match, paraphrased, keyword-heavy, etc.), and keep the reranker only for the slices where it pays for itself.

Production systems frequently do **conditional reranking** — a cheap classifier upstream decides whether a given query is "hard enough to warrant the reranker", and easy queries skip straight from hybrid to the LLM. That gets most of the accuracy lift for a fraction of the latency.

**Gloss**
- free lunch → something valuable you get for no cost. Technical: a statistical theorem states there is no universally-best algorithm — any gain on one class of queries comes with a cost elsewhere.
- no-op → no operation, does nothing. Technical: the layer is executed but produces the same result as if it weren't there.
- A/B → compare two variants. Technical: randomized split test — send some traffic to A, some to B, measure difference.
- held-out → set aside from training. Technical: a validation split the model never saw during training.
- held-out validation set → a separate collection of query/answer pairs used to judge quality without biasing the model. Technical: standard ML evaluation practice.
- conditional reranking → only rerank when it'll help. Technical: a router that gates the reranker based on query features or predicted difficulty.

## 10. Query C — reranker can only reorder what retriever found. Scores near zero = GIGO

_Code anchor: `lesson-06/agent-1/main.py` L312_

**Query C — the GIGO demo.**

Query: `"kubernetes pod autoscaler oscillating during traffic spikes"`

There is **nothing** in the 30-ticket corpus about Kubernetes, autoscalers, or pod orchestration. But retrieval is not allowed to say "I don't know" — it always returns its top-k. So hybrid returns 15 unrelated tickets and the reranker dutifully reorders them.

Expected output:

```text
Dense                Hybrid (RRF)          Hybrid+Rerank API      Hybrid+Rerank Local
1. ticket-18 (0.32)  1. ticket-02 (0.08)   1. ticket-06 (0.043)   1. ticket-11 (-11.41)
2. ticket-26 (0.32)  2. ticket-11 (0.08)   2. ticket-22 (0.043)   2. ticket-26 (-11.42)
3. ticket-22 (0.28)  3. ticket-06 (0.08)   3. ticket-04 (0.036)   3. ticket-06 (-11.43)
4. ticket-23 (0.27)  4. ticket-09 (0.07)   4. ticket-26 (0.034)   4. ticket-09 (-11.43)
5. ticket-27 (0.26)  5. ticket-07 (0.06)   5. ticket-11 (0.06)    5. ticket-27 (-11.43)
```

Read the third column carefully. The reranker's **top score is 0.043**. Its tenth-best would probably be 0.01. In the fourth column the local cross-encoder outputs logits all clustered between -11.41 and -11.43 — that's roughly -11 on the logit scale, which is a sigmoid probability of ~0.000015. The model is screaming "none of these are good" as loudly as it can.

**GIGO** = Garbage In, Garbage Out. A reranker can only REORDER the candidate list the retriever gave it. If the right answer was never retrieved, the reranker is helpless. It cannot invent a correct document out of thin air. What it CAN do — if you use it right — is signal "confidence is near zero, you should refuse to answer this."

This is where **calibrated scores** earn their keep. With a calibrated reranker you'd set a threshold (say 0.5) and code:

```python
if top_score < 0.5:
    return "I don't have information about that in the knowledge base."
return rag_answer(top_docs, query)
```

Abstention is often better than hallucination. But Jina v2's scores aren't calibrated — a 0.04 on one query could mean "no match" and 0.04 on another could be the best-available-answer for a narrow corpus. You can't threshold reliably across queries.

That's the direct motivation for step 13, where we survey the 2026 landscape — several newer providers (Cohere 4 Pro, ZeroEntropy) offer calibrated scores specifically to make thresholding trustworthy and enable that "abstain" path.

**Gloss**
- GIGO → Garbage In, Garbage Out. Technical: a model's output quality is bounded by its input quality.
- out of thin air → from nothing. Technical: a component cannot invent information that wasn't in its inputs.
- screaming → signaling very strongly. Technical: the model's output saturates toward the lowest possible relevance score.
- earn their keep → prove their value. Technical: justify their cost / complexity by doing something the simpler option cannot.
- abstention → the choice to not answer. Technical: the system declines to produce an answer because confidence is below a threshold.
- hallucination → making something up. Technical: an LLM producing a fluent answer not grounded in retrieved context.

## 11. Latency measurement — bounded cost, importance of warm-up

_Code anchor: `lesson-06/agent-1/main.py` L281–285_

This is the `_time_call` helper the demo uses to wrap every retrieval path in `time.perf_counter()` and report wall-clock milliseconds. Measuring latency IN the same script as the accuracy comparison means the numbers are honest — same hardware, same warm cache, same network path.

Typical numbers you should expect on an Apple-silicon Mac with a decent connection:

```text
Dense                    ~ 40–80 ms     (Chroma HNSW lookup + one Jina embedding call)
Hybrid (RRF)            ~ 50–100 ms     (dense + BM25 + fusion — no new network)
Hybrid + Jina API       ~ 150–300 ms    (hybrid + one reranker API call for 15 pairs)
Hybrid + Local rerank   ~ 150–600 ms    (hybrid + local cross-encoder forward pass on CPU)
```

Three observations:

1. **The reranker adds a BOUNDED cost.** The cost is `O(N_candidates × forward_pass)`, not `O(corpus_size)`. Grow the corpus from 30 tickets to 30,000 tickets, and the reranker's contribution STAYS exactly the same — because it only ever sees 15 candidates. The first-stage retriever absorbs the corpus growth (that's what Chroma's HNSW and BM25's inverted index are engineered for). The reranker's budget is insulated from corpus scale.

2. **First-run local reranker is SLOWER than API.** On a fresh run with a cold model cache, the first local call takes 500–1500 ms just to load weights from disk into RAM. After that it steadies at 150–300 ms per 15-pair batch on CPU. Moving to a small GPU (T4 / A10) drops it to 30–60 ms and it becomes the latency winner outright.

3. **The warm-up call on line 349 is important.** Without it, the first `search_dense` call you make pays for HNSW index page-in, Chroma's internal client init, and the Jina keep-alive SSL handshake — all of which get amortized across later calls. If you DON'T warm up, your first measured latency is inflated by 200–500 ms of one-time costs and the comparison is misleading. Run one throwaway query first, then start the clock.

**Gloss**
- wall-clock → actual elapsed real-world time. Technical: `time.perf_counter()` returns monotonic elapsed seconds, including time spent waiting on I/O — not just CPU time.
- honest numbers → numbers that reflect actual production conditions. Technical: benchmarks that don't hide latency sources or use unfair setups.
- BOUNDED cost → has a hard ceiling. Technical: the cost is independent of corpus size.
- insulated from → protected against. Technical: unaffected by changes in a related variable.
- page-in → bringing data from disk into memory. Technical: the first read of a memory-mapped file pays the cost of loading pages from disk into RAM.
- amortized → spread out over many uses. Technical: a one-time cost divided across subsequent operations so the per-call cost looks smaller.
- handshake → the initial setup exchange. Technical: TLS/SSL handshake — a multi-roundtrip negotiation that establishes an encrypted connection.

## 12. 2026 reranker landscape — calibrated vs raw scores

_Code anchor: `lesson-06/agent-1/main.py` L27–30_

We used Jina v2 and ms-marco-MiniLM because they're cheap, fast, and well-documented. But the reranker market is crowded and evolving fast. Here's what's actually in play in 2026, in rough quality-first order.

| Reranker | Strength | Latency (p95) | Cost | Calibrated scores? |
|---|---|---|---|---|
| **Cohere Rerank 4 Pro** | 1627 ELO — top of the public leaderboards. 32K context window so you can rerank long passages. | ~210 ms | $2.40 / 1k queries | Yes |
| **Voyage Rerank 2.5** | Near-Cohere quality at roughly 2× the speed. Current production sweet-spot for most teams. | ~110 ms | mid | Partial |
| **Jina Reranker v2** | Value pick. 100+ languages. Extremely cheap. What we used. | ~110 ms | $0.30 / 1k | No |
| **BGE-reranker-v2-m3** | Open-source champion, Apache 2.0. Strong multilingual scores. Self-host on your own GPU. | 50–100 ms GPU / ~350 ms CPU | free + infra | No |
| **ms-marco-MiniLM-L-6-v2** | Tiny, CPU-friendly, English-only. Great for prototyping. What we used locally. | ~130 ms for 16 pairs on CPU | free + infra | No |
| **Qwen3-Reranker** (0.6B / 4B / 8B) | 2026's open-source performer. Size-tiered — pick a variant that fits your GPU budget. | depends on size | free + infra | No |
| **ZeroEntropy zerank-2** | ~40× cheaper than Cohere. Calibrated scores. Cross-lingual. Newer, less battle-tested. | ~150 ms | very low | Yes |

Which to pick:

- **Prototyping / learning** → ms-marco-MiniLM or Jina v2.
- **Production, English, maximum accuracy, cost isn't the constraint** → Cohere Rerank 4 Pro.
- **Production, mixed languages, need fast** → Voyage 2.5 or Jina v2.
- **Data sovereignty / no-vendor-lock-in / air-gapped** → self-host BGE-v2-m3 or Qwen3-Reranker.
- **Need reliable "should I even answer?" thresholding** → Cohere 4 Pro or ZeroEntropy.

**Calibrated vs raw scores — why the last column matters.** A calibrated reranker outputs a number that carries the same meaning across different queries: 0.5 means roughly "coin flip", 0.9 means "very relevant", 0.1 means "very irrelevant" — regardless of what you asked. That lets you write logic like:

```python
if top_score < threshold:
    return "I don't have a confident answer."
```

A non-calibrated reranker only gives you ordering within a single query. 0.91 beats 0.62 for this query, but you can't compare 0.62 on this query to 0.62 on a different query. Ordinal signal, not cardinal. That's fine for "rank these 15", useless for "should I answer at all".

This is the ONE capability jump that gets interesting in 2026 — calibration lets the system know when to shut up. That matters more for production RAG than another 2% MRR on easy queries.

**Gloss**
- crowded → lots of options. Technical: many competing products in the same market segment.
- sweet-spot → the best balance point. Technical: the point on a trade-off curve where two constraints are both acceptable.
- air-gapped → physically disconnected from the internet. Technical: a deployment environment with no outbound network access — used for regulated industries or national security contexts.
- battle-tested → proven in real production. Technical: a system that has served live traffic for long enough to surface rare failure modes.
- ordinal → rank-only. Technical: values you can sort but not compare absolutely across different contexts.
- cardinal → absolute / countable. Technical: values with stable meaning that can be compared across different contexts.
- shut up → stay quiet. Technical: abstain from producing an answer.

## 13. Tuning playbook: chunking → rerank → hybrid → swap embeddings

_Code anchor: `lesson-06/agent-1/main.py` L35_

This is a small line — `TOP_K = 5`. But it's a good anchor for the tuning lesson of the course.

Remember the QA insight from lesson 4? The order to fix a broken RAG pipeline is:

1. **Fix chunking first.** If your docs are chunked too big the retriever can't find specifics; too small and you lose context. Chunking is the cheapest, highest-leverage knob. Always start here.
2. **Add a reranker.** Once chunks are reasonable, the second-largest win in the modern RAG stack is a cross-encoder reranker. This is today's lesson.
3. **Add hybrid retrieval.** BM25 + dense via RRF (lesson 5). Cheap to add, solves the "exact identifier" class of failure (error codes, SKUs, UUIDs, rare proper nouns).
4. **THEN consider swapping the embedding model.** This is the most expensive change — you have to re-embed the whole corpus, re-tune chunk sizes, re-evaluate retrieval. Do it last, and only with an evaluation harness that can actually tell you if the new model is better.

The industry used to put step 4 first — "just use text-embedding-3-large instead of ada-002" — because every embeddings vendor wanted you to. 2024–2025 evaluation data made it clear that for most production RAG systems, chunking + reranking is a bigger lever than a better embedding model, and much cheaper to adopt.

So the full playbook your RAG system should now have:

```text
user_query
  → [1] tokenize + chunk retrieval from well-chunked corpus
  → [2] hybrid search (BM25 + dense + RRF)  ──────── (lesson 5)
  → [3] cross-encoder rerank top-15 → top-5  ─────── (TODAY)
  → [4] LLM with top-5 in context           ──────── (lesson 4)
  → answer + citations
```

Every lesson has been adding a layer. This one adds the last layer most production systems bother with. Lesson 7 (not included in the planned 6) would typically be evaluation — how you actually KNOW your changes helped, using BEIR / MTEB / your own LLM-as-a-judge setup.

**Gloss**
- playbook → the recommended sequence of actions. Technical: a prioritized list of interventions ordered by cost/benefit.
- highest-leverage → biggest effect for the least work. Technical: the intervention with the largest expected quality lift per unit effort.
- knob → a parameter you can tune. Technical: a configurable setting.
- the industry used to → past common practice. Technical: the mainstream approach before newer evaluation data changed the default.
- lever → a small action with a large effect. Technical: a change that produces outsized impact on the output metric.
- evaluation harness → tooling that measures model quality automatically. Technical: a fixed test set + metrics pipeline for comparing retrieval systems.

## 14. Summary & key takeaways

_Code anchor: `lesson-06/agent-1/main.py` L1_

## Summary — what to take away

**Bi-encoder vs cross-encoder.**
Bi-encoder: `embed(query)` and `embed(doc)` separately, compare vectors with cosine. Fast, pre-indexable, lossy. Cross-encoder: `score = g(query, doc)` — query and doc go through the model together, joint attention. Accurate, NOT pre-indexable, slow.

**The pre-index trade-off.**
Because a cross-encoder's score depends on both query and doc, you can't store it ahead of time. That's why cross-encoders are always a **second stage** over a small candidate set (10–100), never a first stage over the full corpus.

**Two-stage architecture is the 2026 production default.**
Fast first stage (BM25 + dense + RRF) for recall over the full corpus. Slow second stage (cross-encoder) for precision over the top 15. Typical gain: +25–40% precision for +50–400 ms latency.

**Reranker landscape.**
- **Cohere Rerank 4 Pro** — top accuracy, calibrated, 32K context, expensive.
- **Voyage Rerank 2.5** — near-Cohere quality, faster, production sweet-spot.
- **Jina Reranker v2** — cheap, multilingual, fast. Value pick.
- **BGE-reranker-v2-m3** — strongest open-source, Apache 2.0, self-host.
- **ms-marco-MiniLM-L-6-v2** — CPU-friendly, English-only, good for prototyping.
- **Qwen3-Reranker (0.6B / 4B / 8B)** — 2026 open-source, size-tiered.
- **ZeroEntropy zerank-2** — calibrated, very cheap, cross-lingual.

**Calibrated vs raw scores.**
Calibrated = score has stable meaning across queries → you can threshold → you can abstain. Raw = rank-only signal, valid within a single query but not across queries → can't threshold → system can't refuse to answer.

**Bounded cost.**
Reranker cost is O(N_candidates × forward_pass), not O(corpus_size). Corpus can grow 1000× and the reranker's per-query cost doesn't change.

**GIGO.**
A reranker can only reorder what the retriever found. If the right doc wasn't in the top-N candidates, no reranker will surface it. Fix retrieval first, reranking second.

**Tuning order (updated).**
1. Chunk well. 2. Add reranker. 3. Add hybrid. 4. Swap embeddings last.

**What you actually built.**
- Three queries that show the three possible reranker outcomes: win, neutral, GIGO.
- Two reranker implementations: hosted API (Jina) and local (cross-encoder/ms-marco-MiniLM).
- Measured latency for every path, with a warm-up so the numbers are honest.
- A 30-ticket corpus with engineered near-duplicates designed to make the cross-encoder's advantage visible.

Next natural step: build an **evaluation harness** — a held-out set of query/expected-answer pairs, a metric (MRR, nDCG, or recall@5), and a script that scores every configuration. Without that, you can't tell whether changes to chunking, retrieval, or reranking actually helped or just moved noise around.

**Gloss**
- harness → a supporting frame. Technical: a standardized evaluation pipeline that lets you compare configurations fairly.
- moved noise around → made things different without making them better. Technical: changes inside the noise floor of your metric — statistically indistinguishable from no change.
