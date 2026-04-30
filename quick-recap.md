# RAG Track — Quick Recap

A narrative walkthrough of all 10 lessons. ~3 minutes per section. Read end to end and the playbook lands as a single story — every lesson sets up a problem the next one solves.

The course in one line: **how to take raw documents and build a question-answering system that runs in production without lying, breaking, or going broke.**

---

## Lesson 1 — Embeddings: Teaching Machines to Compare Meaning

The whole field of modern retrieval rests on one trick: turn text into a list of numbers (an *embedding*) such that texts with similar meaning produce vectors that point in similar directions. "How do I bake lasagna" and "lasagna oven time" land close on a 1024-dimensional sphere; "best Roman emperors" lands far away. We measure closeness with **cosine similarity** — the angle between two vectors.

The mechanics: an embedding model takes text, splits it into subword tokens, runs them through a transformer, and *mean-pools* the token vectors into a single fixed-size representation. Different models produce different geometries — Jina v3 spreads paraphrases across 0.85–0.95, OpenAI compresses everything into a narrower band centered around 0.45–0.55. **The score scale is model-specific.** That single fact will haunt every threshold-tuning decision in lesson 10.

A subtle property worth remembering: embeddings are *fingerprints, not summaries*. They don't compress the text — they place it in a meaningful spot in vector space. Two texts can be very different in length and still have nearly-identical embeddings if they mean the same thing.

You also learned **Matryoshka representation learning** — a trained property where the FIRST 256 dimensions of a 1024-D embedding still carry most of the signal. You can truncate cheaply for storage savings without retraining.

**Memorable line:** "An embedding isn't a summary, it's a coordinate."

**Sets up:** lesson 2 needs somewhere to STORE these vectors so we can search them.

---

## Lesson 2 — Your First Vector Store: Chroma

A list of vectors in memory is fine for 100 documents. For a million you need an index. You learned **Chroma**, a vector database with a clean Python API and a persistent on-disk store.

Three things to know:

1. **Collections and HNSW.** A Chroma collection holds N items, each with id + document + embedding + metadata. Under the hood it builds an **HNSW** (Hierarchical Navigable Small World) graph — a layered shortcut network that lets you find the k closest vectors in O(log N) instead of O(N). The price: you commit to a distance metric (cosine, L2, inner product) at collection-creation time and can't change it.
2. **The BYOE pattern — Bring Your Own Embeddings.** You compute embeddings externally (Jina API), then `.add(embeddings=[...], documents=[...])`. Chroma stores both. On query you can pass a query embedding directly — it never has to embed for you.
3. **Metadata filtering.** Each vector can carry scalar metadata (`category=billing`, `tier=enterprise`). Queries can filter (`where={"category": "billing"}`) BEFORE the vector search. This becomes critical in lesson 7 when an LLM extracts metadata filters from natural language.

The big production gotcha: **Chroma returns DISTANCE, not similarity.** For cosine, `similarity = 1.0 - distance`. Forget this and your "highest score" is actually your "least similar" — you'll see hit rates of 0% and tear your hair out.

**Memorable line:** "Idempotent doesn't mean skip work — it means reach the right state when re-run."

**Sets up:** documents are usually too long to embed whole. Lesson 3 chunks them.

---

## Lesson 3 — Chunking That Doesn't Destroy Meaning

A 50-page PDF can't be embedded as one vector — it would average out into mush. You split it into **chunks**, embed each chunk separately, and retrieve at chunk-level. The split strategy is the whole game.

You compared three approaches on Paul Graham's "Cities and Ambition":

- **Fixed-size (500 chars)** — fast, dumb, splits mid-sentence. Cheap baseline.
- **Recursive (500 chars + 80 overlap)** — splits on natural boundaries (paragraphs → sentences → words) and keeps a sliding overlap so context bleeds between chunks. The 2026 production default. **69% recall** on the Vecta benchmark.
- **Semantic (cosine drops between adjacent sentences)** — the "smart" approach. Splits where meaning genuinely shifts. Sounds great in theory; **only 54% recall in practice** because chunks become wildly variable in size — some 55 chars, some 4000. The model is bad at calibrating "where the topic ends."

The 2026 mic-drop: **recursive 69% > semantic 54% > fixed 48%.** Smart isn't always better. Default to recursive unless you have a corpus that genuinely demands semantic.

Each chunk carries metadata: `source`, `position`, `parent_doc_id`, `char_range`. The metadata is what lets retrieved chunks become **citations** in the final answer. Lesson 4 immediately needs this.

**Memorable line:** "If a chunk needs you to read another chunk to make sense, you chunked wrong."

**Sets up:** we have chunks in a vector DB. Lesson 4 plugs in an LLM to actually answer questions.

---

## Lesson 4 — Retrieval + Generation: Your First RAG Loop

The pipeline is finally end-to-end:

```
question → embed → retrieve top-5 chunks → stuff into a prompt → LLM generates answer with citations
```

You built a cooking RAG over 5 hand-written recipes. The LLM is Llama 3.3 70B on Groq. The prompt is a **sandwich**: rules at top, retrieved context in the middle, question at the bottom, abstention rule re-stated at the bottom.

Three production patterns landed here:

1. **Grounding** — the system prompt says "answer ONLY from the context below; if the context doesn't have the answer, refuse." This is what stops the LLM from hallucinating its training data.
2. **Citations from chunk metadata.** Every chunk has a source field. The prompt asks the model to cite which sources it used. Citations are non-negotiable in production — without them users can't verify claims and you can't audit failures.
3. **The first eval scorecard.** You wrote 12 hard questions with expected answers and computed `recall@5`, `precision@5`, `MRR`, `chunk_hit@5`. The eval surfaced THREE real failures the cooking RAG was hiding: a multi-recipe partial-miss, a raw-egg distractor that ranked miso ramen above Caesar salad, a paraphrased "noodle soup" that pulled lasagna to rank 1.

The eval failures are what motivate every subsequent lesson. Each lesson is a fix for a specific failure mode you SAW with your own eyes.

**Memorable line:** "Evaluation isn't a vibe, it's a scorecard."

**Sets up:** dense retrieval misses queries with rare exact terms (error codes, SKUs). Lesson 5 patches that.

---

## Lesson 5 — Hybrid Retrieval: BM25 + Dense + RRF

Embeddings are great at meaning, terrible at exact match. A query for "ERR_4021" might miss the ticket containing "ERR_4021" because the embedding model never learned that token. **BM25** — a 25-iteration improvement on TF-IDF from 1994 — handles this perfectly. It scores documents by how many of the query's exact tokens appear, weighted by rarity (IDF) and length-normalized.

You ran a 20-ticket support corpus with engineered queries:

- "ERR_4021 keeps crashing" → BM25 wins (dense misses the rare token).
- "my app won't start after update" → dense wins (BM25 ranks an unrelated dark-mode ticket by word match).
- "ATLAS-7700 freezing on cold boot" → both fail individually; **hybrid wins**.

The fusion algorithm is **Reciprocal Rank Fusion (RRF)**: for each retriever, score each doc as `1 / (k + rank)` and sum across retrievers. `k=60` is the production default; small k (k=20) makes rank differences sharp. **Zero tunable weights** — that's RRF's superpower over score-fusion methods (which require quadratic weight tuning across N retrievers).

The catch you discovered the hard way: hybrid CAN HURT on pure-prose corpora because BM25's false positives get summed into the fused ranking — the **RRF dilution failure mode**. Mitigation: **over-fetch 3× from each retriever before fusion** so good chunks don't fall off the radar. After applying that fix, your cooking RAG's recall went from 95.5% to 100%.

**Memorable line:** "RRF consumes ranks, but scores PRODUCE ranks. Tuning BM25's k1/b still matters."

**Sets up:** even hybrid sometimes returns the right chunk at rank 4 instead of rank 1. Lesson 6 reorders.

---

## Lesson 6 — Reranking: The Cross-Encoder Layer

A retriever uses two **separate** transformer passes — encode the query once, encode each doc once, compare via cosine. This is a **bi-encoder**. It's fast (you can pre-index doc embeddings) but it loses something: no attention between query and doc.

A **cross-encoder** concatenates `[CLS] query [SEP] doc [SEP]` into one input and runs the joint pair through 6 transformer layers. Now every query token can attend to every doc token. Massively more accurate, but you can't pre-index — you must score every (query, doc) pair at request time.

So the architecture splits:

```
hybrid retrieve top-30 (cheap, wide)  →  cross-encoder rerank to top-5 (accurate, narrow)
```

You used `cross-encoder/ms-marco-MiniLM-L-6-v2` — a 22M-parameter distilled BERT trained on Microsoft's MS MARCO dataset.

The deep teaching moment was **calibration**. A "calibrated" reranker's score 0.8 means "80% probability this is relevant" — comparable across queries, thresholdable, useful for abstention. An "uncalibrated" reranker's score 0.8 might mean different things on different queries — you can rank docs but you can't trust the absolute number. Calibration comes from a four-stage pipeline: pretrain → fine-tune → post-hoc Platt/temperature/isotonic scaling on a held-out set → continual recalibration. **Calibration ⊥ ranking quality.** Two orthogonal axes.

Your eval falsified the "rerank always helps" hypothesis. On the cooking corpus, hybrid+rerank's MRR DROPPED from 0.708 to 0.611. Reason: cross-encoder is **pointwise** — it scores each (query, doc) independently. It can't reason "across" candidates, can't compare them, can't handle cross-cutting comparison or negation polarity. **GIGO floor:** the reranker can only re-judge what the retriever found. **Eval falsifying a 'should-help' intervention IS the eval working correctly.**

**Memorable line:** "Smarter ≠ better grounded."

**Sets up:** the queries that broke pointwise rerank — negation, comparison, multi-recipe — need a smarter approach. Lesson 7 rewrites the QUERIES.

---

## Lesson 7 — Query Understanding: Rewriting, HyDE, Decomposition

Most RAG systems treat the user's query as gospel. Production RAG treats it as a draft. Five rewrite strategies:

1. **Passthrough** — use the raw query (baseline).
2. **HyDE (Hypothetical Document Embeddings)** — ask an LLM "what would a perfect answer to this question look like?", embed THAT, retrieve. The synthetic answer matches doc-style language better than the question does. Famous trick.
3. **Multi-query expansion** — generate 3 paraphrases of the query, retrieve from each, RRF-fuse the results. Coverage win.
4. **Decomposition** — for cross-cutting questions ("compare lasagna vs ramen prep time"), split into sub-questions, retrieve each, fan out.
5. **Self-query** — extract structured filters (`{category: billing, tier: enterprise}`) from natural language and inject them into the vector DB's `where=` clause. Massive recall lift on filter-laden queries.

Above all five sits a **router** — a cheap LLM that picks the right strategy per query based on shape ("short and vague → HyDE", "comparative → decompose", "filter-heavy → self-query").

You saw HyDE rescue the negation query that broke lesson-6's reranker — MRR went from 0.00 to 1.00 because the synthetic "no-garlic cookie recipe" doc named the right ingredients explicitly. The eval recovery was the lesson's payoff.

But you also saw the costs. Each rewrite is an LLM call. Latency adds up. The production playbook: **route, don't apply blindly.** Cheap queries skip rewriting; only the queries that look like they need it pay the LLM cost.

**Memorable line:** "Pointwise scoring fails at multiple layers — every lesson is fixing the same root problem at a different layer."

**Sets up:** rewriting fixes "what we ask"; reranking fixes "what we keep"; lesson 8 fixes "what we INDEXED in the first place."

---

## Lesson 8 — Advanced Chunking: Contextual Retrieval, Parent-Doc, Late Chunking

Lesson 3's recursive chunker has a flaw: chunks lose context. A chunk saying "this method browns the meat at 350°F" doesn't say WHAT method, because that was named in chunk 1. **Anaphora** (pronouns referring back to nouns) is a silent killer of retrieval.

Three fixes:

1. **Anthropic's Contextual Retrieval.** Run an LLM over each chunk to generate a 50–100 token "where this sits in the doc" blurb. Prepend to the chunk before embedding AND BM25 indexing. Cost: $1/M doc-tokens at scale (Anthropic's prompt caching makes the long shared prefix 90% cheaper). Anthropic claims **35–67% reduction in retrieval failure rate**. Real world: depends entirely on corpus shape.
2. **Parent-document retrieval.** Index small "child" chunks (300 chars, sharp matching) but store large "parent" chunks (1500 chars) for the LLM to read at generation time. Get the precision of small chunks AND the context of large ones.
3. **Late chunking.** Feed the WHOLE document (not pre-split chunks) into a long-context embedder. Run attention across the entire input. THEN slice and mean-pool per-chunk. Each chunk's vector inherits cross-chunk context "for free."

Your eval was honest. On the recipe corpus (5 short self-contained docs), late chunking REGRESSED 62% — cross-chunk averaging hurts when there's nothing to share. On the technique articles (anaphora-heavy), parent-doc won doc-level recall on multi-doc queries. **No chunking strategy is universal.** The choice depends on what your chunks actually look like.

The diagnostic: sample 50 chunks. Can you identify the topic of each in isolation? If yes (>90%), naive chunking is fine. If no (<60%), you need contextual retrieval. The middle 60–90% is where parent-doc shines.

**Memorable line:** "The Anthropic numbers are corpus-shape-dependent. Always re-eval on yours."

**Sets up:** rewrite, retrieve, rerank, chunk — all the levers are pulled. How do we KNOW a change helped? Lesson 9 builds the scorecard.

---

## Lesson 9 — LLM Reranking and Eval-Driven Development with RAGAS

Two big ideas in one lesson.

**Idea 1 — Listwise LLM rerank (RankGPT pattern).** Cross-encoders score (q, doc) independently. An LLM listwise reranker sees ALL candidates at once and produces a permutation. It can compare across docs — "doc 3 covers the negation case better than doc 1" — which pointwise can't. The trick: **permute IDs, never regenerate text.** The LLM returns `[3, 1, 5, 2, 4]`; you reorder using those IDs. Hallucination prevention.

The cost: **9× the cost of cross-encoder for ~5 NDCG points of average lift.** Worth it on cross-cutting queries. Not worth it on lookups. Production policy: route by query shape; free tier gets cross-encoder only, enterprise gets the full stack.

**Idea 2 — RAGAS.** A reference-free LLM-as-judge eval framework with four metrics:

- **Faithfulness** — extracts atomic claims from the answer; verifies each against retrieved chunks. **Measures grounding, NOT correctness.** A correct fact pulled from training data instead of context still drops the score.
- **Answer relevancy** — generates N hypothetical questions from the answer; mean cosine similarity to the original question. Catches off-topic answers.
- **Context precision** — MAP-style metric rewarding relevant chunks at the top of the retrieval list.
- **Context recall** — mirror of faithfulness, run on the REFERENCE answer (requires labels).

The HONEST eval result on your cooking corpus: faithfulness REGRESSED with each "upgrade." 0.805 baseline → 0.778 LLM rerank → 0.738 contextual chunking. The eval falsified the "rerank always helps" hypothesis a second time, on a second corpus, with a different metric. **Same lesson as lesson 6.** Production policy decisions shouldn't be based on benchmarks; they should be based on YOUR replay of YOUR golden set on YOUR pipeline.

The CI gate logic that emerges: **floor + tolerance.** Faithfulness < 0.85 fails the build (absolute floor). Faithfulness drops > 2% from last PASS fails the build (regression catch). Either alone is gameable. Both together create a **ratchet** that catches one-shot disasters AND slow bleed.

**Memorable line:** "Honest regression is the eval working correctly."

**Sets up:** you have the playbook. Lesson 10 makes it production-shippable.

---

## Lesson 10 — Production RAG Operations: Caching, Observability, Drift

The last lesson. Lesson 9 left you with a pipeline that answers correctly. Lesson 10 is the dashboard, warning lights, seatbelt, and inspection sticker that make it safe to actually run.

**Five production primitives:**

1. **Semantic caching** — store past `(query, answer)` pairs in a Chroma collection. New query embeds; cosine ≥ threshold returns the cached answer; cache short-circuits the entire pipeline. **Threshold tuning is the entire game.** You ran 200 queries: 0.93 hit 7.5%, 0.90 hit 14.5% with 0/20 false positives. You shipped 0.90, didn't reach the 25% target — corpus shape only allows 30% theoretical max — and documented why honestly.

2. **Structured tracing (JSONL spans)** — every pipeline stage emits a span: `pipeline.run` is the root, `cache.lookup` / `retrieve` / `generate` are children. Spans nest via a stack pushed in `__enter__`, popped in `__exit__`. The `with` block guarantees emission even on exceptions. JSONL not JSON — append-only, streaming-friendly, crash-resistant. Phoenix and LangSmith both ingest the OpenInference attribute names natively.

3. **Embedding drift detection** — track the centroid of incoming-query embeddings vs a reference window. Cosine divergence > threshold triggers an alert. The production gotcha you hit on first run: **never use corpus chunks as the reference for query-side drift.** Queries and chunks live in different regions of embedding space (query-document asymmetry). Reference and signal must be the same shape — apples to apples. Use yesterday's queries, or a hand-curated query bank.

4. **CI regression gate** — re-run the golden set on every commit; write `evals/{date}.json`; diff against the last PASS; fail the build on faithfulness drop. **Floor + tolerance, never one alone.**

5. **A/B + shadow testing** — golden set → shadow (real traffic, no user impact) → A/B (5% of users) → 100%. Each stage catches what the previous one missed. **Skip shadow at your peril** — that's where the 850°F-lasagna bugs hide.

The bonus thread: **Anthropic prompt caching.** Cache-write costs 1.25× input price for 5-min TTL or 2× for 1-hour. Cache-read is 0.10× — 90% discount. The math: caching pays off after one read on the 5-min tier, two reads on the 1-hour. Stack with semantic caching for compounded savings.

**Memorable line — the course's mic drop:** "If a cache hit means doing the work again, it isn't really a cache."

---

## The Six Threads That Run Through All Ten Lessons

If you remember nothing else, remember these:

1. **Pointwise scoring fails at multiple layers.** Bi-encoders, cross-encoders, individual LLM judgments — each has a flavor of the same limitation. Every lesson's fix is at a different layer of the same problem. Lesson 5 fixes retrieval, lesson 6 reranks, lesson 7 rewrites the query, lesson 9 listwise re-judges. Same root cause, different patches.

2. **Apples-to-apples comparison.** Cache compares queries to queries. Drift detection should too. Reranker scores aren't comparable to retrieval scores. Reference and signal must be the same shape. Mix shapes and your metrics lie to you.

3. **GIGO at every layer.** Each stage can only re-judge what reaches it. The reranker can't fix what the retriever missed. The LLM listwise can't fix what the cross-encoder buried. The CI gate can only catch what the metric measures. Cascade thinking — every layer is a filter, and the floor of the system is the floor of its weakest filter.

4. **Faithfulness ≠ correctness.** A confidently-wrong answer pulled from training data scores 0 on faithfulness even when it's true. A correctly-grounded answer to a wrong context scores 1.0 even when it's catastrophically misleading. Faithfulness measures GROUNDING, not TRUTH. Always measure both.

5. **Calibration ⊥ ranking quality.** Two orthogonal axes. A reranker can sort docs perfectly while producing scores that mean different things on different queries. Calibration relabels scores; ranking quality reorders docs. Different fixes, different measurements.

6. **Honest regression is the eval working correctly.** When your eval says the new feature made things worse, the eval is doing its job. Don't tweak the eval to confirm your priors. Read what it says, then decide whether to ship anyway with the regression documented. Eval-driven dev means trusting the eval more than your gut.

---

## What You Now Know

- How embeddings encode meaning (lesson 1)
- How vector databases scale to a million docs (lesson 2)
- How to slice documents without destroying context (lesson 3)
- How to wire retrieval and generation into a citing answer (lesson 4)
- How dense + sparse retrievers cover each other's failures (lesson 5)
- How cross-encoders narrow the candidate set (lesson 6)
- How to rewrite queries adaptively per shape (lesson 7)
- How to re-chunk with context awareness (lesson 8)
- How to grade pipelines with reference-free metrics (lesson 9)
- How to ship and operate it without breaking users (lesson 10)

**You went from zero-RAG to deployable-production-service in 10 sessions.** That's not "RAG basics." That's the working playbook.

Where to look next when you forget something:
- A specific concept → `lesson-XX/README.md`
- The original tour → `lesson-XX/lesson.md`
- The richest deep-dives → `lesson-XX/learnings.md` (the QA sections are the gold)
- The cross-lesson reference → `lesson-summary.md`
- This narrative → `quick-recap.md` (you're reading it)

---

## Closing line

> Caching, eval, observability, drift — these aren't features bolted onto a working RAG. They're what make a working RAG safe to ship. Skip them and you don't have a product, you have a demo.
