# RAG Track — Course Summary

A 10-lesson, project-driven journey from raw embeddings to a production RAG system you can actually ship. Each lesson layers one more primitive onto the stack and ends with an eval that decides whether the new layer earned its keep.

---

## How to use this file

This document is the cross-lesson reference. Use it three ways:

1. **As a refresher.** When you forget how recursive chunking differs from semantic chunking, jump to lesson 3.
2. **As a debugging companion.** When retrieval is failing in production, read the cross-lesson themes and the production checklist — they map symptom → likely layer.
3. **As an interview cheat-sheet.** Each lesson has a "key terms" section. Skim before any RAG-related conversation.

The richest source for any single lesson is its `learnings.md` (Q&A + comprehension + quizzes); the reference notes are in `README.md`; the guided code tour is in `lesson.md`.

---

## Lesson 1 — Embeddings, Cosine, and the Meaning-Map

**What it taught.** A vector is a fingerprint for meaning, not a summary. Tokenization plus mean-pooling is the mechanism by which long inputs go blurry. Cosine similarity is the math that makes retrieval work. The whole RAG mental model — query becomes a pin on a map, retrieval finds the closest pins, the LLM reads the pinned text — starts here.

**Core techniques**
- Tokenization → per-token vectors → mean-pool to one chunk vector
- Cosine similarity (dot product, normalized for direction only)
- Matryoshka truncation (1024 → 512 → 256 dims with graceful degradation)
- Batched embedding calls (one HTTP call per N inputs)
- Parametric memory — the model's learned associations from training data
- Embedding APIs are stateless: YOU store the vectors

**Memorable insight.** *"An embedding is a fingerprint, not a summary."* You cannot reconstruct text from a vector — its only job is to be close to other vectors of similar meaning. The "name → plot" experiment ("The Martian" → Martian plot at 0.724) showed parametric memory is real: the model learned associations from the web that pull related text close even when zero words overlap.

**Key terms.** embedding, cosine similarity, dot product, mean pooling, tokenization, parametric memory, Matryoshka embedding, semantic anchor, contextual vs static embedding, batching.

**Connections.** Forward: lesson 2 stores these vectors persistently in Chroma; lesson 3 splits documents into vector-able chunks; lesson 6's bi-encoder vs cross-encoder split begins here. Backward: none — this is the foundation.

---

## Lesson 2 — Chroma, Metadata, and Vector Spaces

**What it taught.** Move from in-memory vectors to a persistent vector DB. Metadata is what turns a "search box" into a real product — filters, citations, access control, deduplication, freshness all live there. The HNSW graph topology is determined by the distance metric at insert time, which is why you can't change cosine to L2 later without re-ingesting.

**Core techniques**
- Chroma `PersistentClient` with `hnsw:space: cosine`
- Orthogonal metadata axes (separate `category`, `audience`, `tier`, `language`, `last_updated`)
- Scalar-only metadata (workarounds: comma-joined string, or one boolean column per tag)
- Distance vs similarity flip (`similarity = 1 - distance` for cosine)
- HNSW graph as the metric in physical form

**Memorable insight.** *"The metric isn't a search setting separate from the index — it IS the index. Graph topology is the metric in physical form."* Built with cosine, queried with L2 → walker makes wrong decisions and returns garbage. Migration = full re-ingest.

**Key terms.** HNSW, vector space, cosine distance, L2, inner product, metadata schema, orthogonal axes, semantic anchor, scalar values, persistent client.

**Connections.** Forward: lesson 4 wires Chroma to a full RAG loop; lesson 5 adds a parallel BM25 index; lesson 8 uses Chroma's `where` filter for self-query. Backward: persists the lesson-1 vectors.

---

## Lesson 3 — Chunking That Doesn't Destroy Meaning

**What it taught.** Documents must be cut into pieces small enough to embed sharply but big enough to carry meaning. Three strategies (fixed, recursive, semantic) reveal a U-curve — too small loses context, too big dilutes the embedding via mean pooling. Recursive 512-char with 80-char overlap is the production default not because it's clever but because it's *consistent*.

**Core techniques**
- Fixed-size chunking (predictable, naive)
- Recursive chunking with separator hierarchy `["\n\n", "\n", ". ", " ", ""]`
- Semantic chunking (percentile-threshold cuts at biggest topic gaps)
- Overlap as seasoning (10–20% sweet spot; more triggers duplicate retrieval)
- Greedy merge after splitting to pack chunks toward `size`
- Chunk metadata for citation provenance (`source`, `parent_doc_id`, `char_range`, `position`)

**Memorable insight.** *"Overlap is one of the few places in RAG where the naive 'more = better' intuition breaks. Treat it like seasoning — a pinch helps, a cup ruins the dish."* Vecta's Feb 2026 benchmark: recursive 512 scored ~69% vs semantic ~54% on real long docs because semantic chunking fails at *both* ends — too many tiny fragments on drifting docs, giant dilution-prone chunks on uniform docs.

**Key terms.** recursive chunking, semantic chunking, percentile threshold, overlap, separator hierarchy, NLTK / Punkt / spaCy, citation, provenance, greedy merge, namedtuple.

**Connections.** Forward: lesson 4 ingests these chunks into Chroma; lesson 8 returns to chunking with contextual / parent-doc / late-chunking variants. Backward: pulls dilution from lesson 1, metadata from lesson 2.

---

## Lesson 4 — The First Full RAG Loop (Retrieve → Generate → Cite → Eval)

**What it taught.** Glue lessons 1–3 into a 9-line `answer()` product. Build the prompt as a *sandwich* (rules at top + reminder at bottom) to ride the U-shape of LLM attention. Force the model to abstain when context is missing. Then — most importantly — measure with a golden set, because a system you can't measure will silently regress.

**Core techniques**
- Asymmetric embedding (`task='retrieval.query'` vs `'retrieval.passage'`)
- Sandwich prompt pattern (defends against lost-in-the-middle)
- Mandatory abstention phrase ("I don't know based on the provided context")
- Citation extraction from `[N]` markers via regex
- Recall@k, precision@k, MRR, chunk_hit@k
- Production tuning order: chunking → reranker → hybrid (NEVER swap embeddings first)

**Memorable insight.** *"A RAG system that never says 'I don't know' is hallucinating by default."* The lesson's mic-drop. Companion: *"A scorecard that's always 1.0 is a broken scorecard"* — `agent-1`'s recall@5 = 1.000 motivated `user-1`'s harder eval, which immediately surfaced 3 ranking failures invisible under recall alone.

**Key terms.** grounding, abstention, hallucination, sandwich prompt, lost-in-the-middle, golden dataset, recall@k, precision@k, MRR, R-precision, MAP, nDCG, temperature, U-shape attention, asymmetric embedding.

**Connections.** Forward: lesson 5's hybrid solves the rare-token failure observed here; lesson 6 adds the reranker the playbook promises; lesson 9 replaces hand-rolled metrics with RAGAS. Backward: uses lesson 1 embeddings, lesson 2 Chroma, lesson 3 chunks.

---

## Lesson 5 — Hybrid Retrieval (BM25 + Dense + RRF)

**What it taught.** Dense finds meaning; BM25 finds exactness. They fail in *orthogonal* ways — dense dilutes rare tokens (ERR_4021, ATLAS-7700) into nothing; BM25 misses paraphrase entirely. Reciprocal Rank Fusion stitches them by ignoring scores and summing `1/(k + rank)` — sidestepping all calibration problems by trusting only the rank order. Plus the universal "four k's" naming-collision warning.

**Core techniques**
- BM25 mechanics: `tf` saturation (`k1`), length normalization (`b`), IDF
- Sparse vs dense vector storage (inverted index for BM25 — three orders of magnitude smaller)
- Reciprocal Rank Fusion: `score = Σ 1/(k + rank)` across lists
- The `k` in RRF as the *agreement dial* — bigger k flattens, rewards consensus
- Over-fetch by 3× before fusion (fixes under-fetching regressions)
- Hybrid hurts on pure-prose corpora (RRF dilution from BM25's confident-but-wrong rank-1s)

**Memorable insight.** *"Dense finds meaning. BM25 finds exactness. RRF lets you have both without picking."* Lesson 5 mic-drop. Companion gotcha from `user-1`: hybrid REGRESSED the "serves four" query (0.50 → 0.00 recall) until 3× over-fetching lifted it to 1.00. Same query type can flip directions without enough candidate pool.

**Key terms.** BM25, IDF, k1, b, sparse/dense, inverted index, RRF, fusion, top-k, calibration, over-fetch, RRF dilution, naming collision, scale-free, ensemble.

**Connections.** Forward: lesson 6's reranker filters hybrid's over-fetched candidates; lesson 7's multi-query and decomposition reuse the same RRF math. Backward: solves the rare-token failure in lesson 4's NMB-4012 / APG-165 demo.

---

## Lesson 6 — Reranking: The Cross-Encoder Layer

**What it taught.** Bi-encoders embed query and doc independently and compare vectors — fast and pre-indexable but lossy. Cross-encoders read query and doc *together* through a single transformer, scoring each pair with full joint attention — slow but precise. They live in stage 2 of a two-stage funnel (hybrid wide → cross-encoder narrow). Cost is bounded by candidate count, not corpus size. *Calibration* (does 0.7 actually mean 70% relevant?) is orthogonal to ranking quality and is what you pay 8× more for.

**Core techniques**
- Two-stage retrieval funnel: hybrid → top-15 → rerank → top-5 → LLM
- Bi-encoder vs cross-encoder architecture distinction
- BCE training, Platt / temperature / isotonic post-hoc calibration
- Pointwise scoring limit — cross-encoders cannot compare across documents
- Conditional reranking (cheap classifier gates the slow stage)
- The reranker landscape (Cohere 4 Pro, Voyage 2.5, Jina v2, BGE, Qwen3, ZeroEntropy)

**Memorable insight.** *"A failed hypothesis is data. Treat it that way."* The cooking-corpus rerank LOST: MRR 0.611 vs hybrid 0.708. Negation polarity ("baked recipe NOT garlic") fell from 0.25 → 0.00 because the cookies recipe never reached the reranker's candidate pool. *"Calibration ⊥ ranking quality"* — relabeling scores doesn't change order.

**Key terms.** bi-encoder, cross-encoder, joint attention, pointwise scoring, calibration, ECE, reliability diagram, Platt scaling, temperature scaling, BCE, MLE, hard negatives, distribution shift, GIGO, conditional reranking, listwise reranking.

**Connections.** Forward: lesson 7 fixes the upstream cause of rerank's failures; lesson 9 adds listwise LLM rerank as the structural fix for cross-cutting queries. Backward: refines the over-fetched lesson-5 hybrid output.

---

## Lesson 7 — Query Understanding (HyDE, Multi-Query, Decomposition, Self-Query)

**What it taught.** Reranking can only reorder what retrieval found. The fix for negation, vagueness, and cross-doc comparison lives upstream of retrieval — in the QUERY. Four strategies (passthrough, HyDE, multi-query, decomposition) plus an LLM router and a self-query layer that extracts metadata filters. Adaptive RAG — picking the strategy per query — beats picking one strategy for the pipeline.

**Core techniques**
- HyDE: LLM writes hypothetical answer, embed THAT for dense; original query for BM25 (dual-channel)
- Multi-query: N paraphrases, RRF-fuse N rankings (consensus)
- Decomposition: split cross-doc query into sub-questions, RRF-fuse (coverage, not consensus)
- Self-query: extract `where_filter` + `semantic_query` from natural language
- LLM router with English rules (TF-IDF + SVM is the maturity destination, not the start)
- 5-layer self-query playbook: prompt → structured output → parser → normalizer → abstention

**Memorable insight.** *"The query embedding was the bug all along."* Q4 negation went 0.25 (hybrid) → 0.00 (rerank) → **1.00 (HyDE)** — same corpus, same retriever, only the query changed. *"Bi-encoders can't handle negation because one vector can't carry it. HyDE rewrites the question as a positive description so negation never matters."*

**Key terms.** HyDE, multi-query, decomposition, self-query, adaptive RAG, dual-channel, fan-out, oracle outcome, knowledge distillation, closed vocabulary, critical path, embarrassingly parallel, prompt caching, defense-in-depth.

**Connections.** Forward: lesson 8's contextual retrieval transforms the chunk side; lesson 9's listwise rerank is the *other* fix for cross-cutting queries. Backward: explicit resolution of lesson 6's failed-hypothesis findings.

---

## Lesson 8 — Advanced Chunking (Contextual, Parent-Doc, Late)

**What it taught.** A chunk by itself often does not say what it is *about* — anaphora ("this", "the reaction") points back to nouns in earlier chunks. Three production-grade fixes: contextual retrieval (LLM blurb prepended), parent-doc retrieval (search small, return big), and late chunking (push contextualization into the embedder via long-context attention). The right answer depends on corpus shape, not on which technique sounds fanciest.

**Core techniques**
- Contextual retrieval: 50–100 token LLM blurb prepended before embed AND BM25
- Parent-doc: small children for matching, large parents for generation
- Late chunking: full-doc attention pass, then per-chunk pool — Jina v3 `late_chunking=true`
- Bidirectional vs autoregressive attention (encoders vs decoders)
- Anthropic prompt caching as the load-bearing economic engine ($640 → $1 per book)
- Homogenization risk (contextual blurbs collapse similar metadata into near-duplicates)

**Memorable insight.** *"Chunking strategy is a function of corpus shape, not a fashion choice."* The recipes corpus REGRESSED on contextual (MRR 0.556 → 0.472) and CRASHED on late chunking (0.556 → 0.208) — but the support-ticket corpus saw a 50% failure-rate reduction with contextual, almost entirely from one query (Q30) where the prepended blurb literally contained the narrowing constraints. Same technique, opposite results.

**Key terms.** anaphora, antecedent, bidirectional attention, autoregressive, causal mask, mean-pool, late chunking, parent-doc, child chunk, hydrate, prompt caching, cache-write/read, homogenization, doc_hit saturation.

**Connections.** Forward: lesson 9 evals these strategies with RAGAS. Backward: completes lesson 3's chunking story; LLM enrichment mirrors lesson 7's query-side enrichment.

---

## Lesson 9 — LLM Reranking + RAGAS Eval-Driven Development

**What it taught.** Listwise LLM rerank (RankGPT-style) hands ALL candidates to an LLM and asks for a permutation — the structural fix for cross-cutting queries that pointwise cross-encoders cannot do. RAGAS computes faithfulness / answer_relevancy / context_precision / context_recall via LLM-as-judge. The CI gate uses absolute floor + relative regression tolerance to ratchet quality upward, comparing only against the last *known-good* pass.

**Core techniques**
- Listwise rerank with sliding window, end-to-front; bubble forward via overlap
- Identifier-based prompting (`[1] > [3] > [2]` — IDs only, never re-emit text)
- Fail-open parser: extract IDs, dedupe, append missing at end (never error)
- Two-stage rerank: cross-encoder filters cheap noise, LLM permutes survivors
- RAGAS metrics with cross-family judge (avoid same-family circularity)
- CI gate: `aggregate >= floor AND aggregate >= last_pass - tolerance`
- Trend file (`evals/{date}.json`) as durable artifact

**Memorable insight.** *"Faithfulness measures grounding, not correctness. A wrong-but-grounded answer scores 1.0; a true-but-ungrounded answer (training-data leak) gets penalized. The strictness is the point."* And on the cooking corpus, BOTH "upgrades" regressed faithfulness — *"Eval falsifying a should-help intervention is the eval working correctly."*

**Key terms.** listwise reranking, RankGPT, permutation, sliding window, bubble forward, fail-open parser, RAGAS, faithfulness, answer_relevancy, context_precision, context_recall, LLM-as-judge, same-family circularity, absolute floor, regression tolerance, ratchet, slow bleed, golden set, compensation stack.

**Connections.** Forward: lesson 10 wraps this engine in a production shell. Backward: completes the rerank story from lesson 6; uses chunking from lesson 8; routes around limits identified in lesson 7.

---

## Lesson 10 — Production RAG Operations (Caching, Observability, Drift)

**What it taught.** The lesson-9 engine works; lesson 10 is the dashboard, warning lights, seatbelt, and inspection sticker. Five primitives that wrap the pipeline without modifying it: semantic caching, structured tracing (OpenInference JSONL), embedding drift detection, CI regression gate, and shadow + A/B rollout. Plus the cost math (Anthropic prompt caching multipliers; Groq cooking-RAG cost-per-uncached-query).

**Core techniques**
- Semantic cache: Chroma `(query_embedding → answer)` keyed on cosine similarity
- Threshold tuning is corpus- AND model-specific (0.95 for Jina v3 ≠ 0.95 for OpenAI 3-large)
- OpenInference span schema; JSONL append-only with parent-child via context-manager stack
- Drift = cosine distance between rolling-window centroid and reference centroid
- Reference-vs-signal asymmetry: build reference from QUERIES, not chunks (apples to apples)
- CI gate: floor catches absolute disasters; tolerance catches slow bleed; together = ratchet
- Shadow before A/B (pure-read pipelines only); win condition is conjunctive (faithfulness AND latency AND cost)

**Memorable insight (from Salman's actual replay).** Threshold tuning numbers — 0.93 → 7.5% hit rate, 23% near-dup hit; 0.90 → 14.5% hit rate, 45% near-dup hit, 0 visible false-positives in 20-sample spot check. *"Threshold defaults from blog posts are model-specific."* And: *"Cache compares queries to queries. Drift should too. Reference and signal must be the same shape — apples to apples."*

**Key terms.** semantic cache, threshold, false-positive cliff, TTL, OpenInference, span, trace, JSONL, flame chart, drift, centroid, divergence, rolling window, warmup, OOD, CI gate, floor, regression tolerance, ratchet, slow bleed, shadow traffic, canary, A/B, fire-and-forget, conjunctive win, prompt-cache write/read, mirage, footgun.

**Connections.** Backward: cosine math from lesson 1; Chroma persistence from lesson 2; chunk embeddings from lesson 3 (reference-asymmetry trap); model-specific thresholds from lesson 4; hybrid as the wrapped pipeline from lesson 5; cross-encoder cost target from lesson 6; HyDE-style query transform as the asymmetry fix from lesson 7; golden set construction from lesson 8; RAGAS faithfulness as the gate metric from lesson 9. Forward: this is the final lesson — the track is complete.

---

## Cross-lesson themes

Seven ideas that span the course. These are the patterns that make the playbook feel coherent rather than a list of tricks.

### 1. Pointwise scoring fails at multiple layers — the compensation stack

Every cheap retrieval primitive is *pointwise*: it scores one input at a time and cannot reason across candidates. BM25 scores documents independently. Bi-encoders embed query and doc independently. Cross-encoders score `(query, doc)` pairs independently. Each lesson 5/6/7/9 fixes the same structural limit at a different layer:

| Lesson | Pointwise tool that fails | Fix |
|---|---|---|
| 5 | BM25 misses paraphrase; bi-encoder misses identifiers | hybrid (BM25 + dense + RRF) |
| 6 | cross-encoder pointwise can't compare across candidates | (sets up the problem) |
| 7 | bi-encoder embeds query the same way regardless of polarity | HyDE / multi-query / decomposition / self-query |
| 9 | cross-encoder pointwise still can't compare | LLM listwise rerank |

You cannot substitute one layer for another. Listwise rerank can't promote a doc that wasn't retrieved. Query rewriting can't fix ordering once candidates are in.

### 2. Apples-to-apples comparison

Lesson 10's drift detector failed because the reference (corpus chunks) and signal (queries) lived in different regions of embedding space. Lesson 4's eval at recall@5 = 1.000 failed because k was bigger than the corpus could exercise. Lesson 8's `doc_hit@5` saturated on a 4-doc set. *Reference and signal — and metric and corpus — must be the same shape.*

### 3. Honest regression as eval working correctly

Lesson 6's reranker regressed on cooking. Lesson 8's late chunking regressed by 62%. Lesson 9's listwise dropped faithfulness 0.027. Each time, the right reaction was: *the eval falsified a should-help intervention; that's the eval working correctly.* A failed hypothesis is data, not failure.

### 4. GIGO — every layer can only re-judge what reaches it

Reranker can't fix what retrieval missed (lesson 6). Listwise can't promote a doc that wasn't in top-N (lesson 9). RAGAS can't detect a wrong-but-confidently-cited chunk that the LLM faithfully repeats (lesson 9). The arrow of intervention points upstream — fix chunking and query understanding before tuning later stages.

### 5. Faithfulness ≠ correctness

A wrong-but-grounded answer scores 1.0 on RAGAS faithfulness; a true-but-ungrounded answer (training-data leak) gets penalized. Faithfulness is *grounding to the retrieved context*, full stop. To catch wrong-source-faithfully-repeated, you need `answer_correctness` with a curated reference set.

### 6. Calibration ⊥ ranking quality

A reranker can be calibrated and wrong-ordering, or uncalibrated and right-ordering. Calibration tells you WHEN TO ABSTAIN (does 0.7 mean ~70% relevant?); ranking tells you what comes first. Two orthogonal axes, fixed by different mechanisms (post-hoc Platt/temperature for calibration; better cross-encoder or LLM rerank for ranking).

### 7. Threshold tuning is corpus- and model-shape-dependent

0.95 is a Jina-v3 paraphrase threshold; on OpenAI text-embedding-3-large the equivalent is more like 0.55, because models trained with different InfoNCE temperatures spread vectors across different fractions of the unit sphere. The 25% target Salman aimed for in lesson 10 was capped by the corpus's near-dup proportion (60/200) — even a perfect cache could only hit 30%. *Threshold defaults from blog posts are model-specific.*

---

## Consolidated glossary (ESL-friendly)

Plain-English meaning first; technical second. Sorted alphabetically. Pulled from every lesson's Gloss blocks, deduplicated.

- **abstention** — choosing not to answer. Refuse to respond when confidence is below a threshold; better than hallucination.
- **anaphora** — Greek "carrying back." A word that points back to something already named — pronouns, demonstratives, definite articles. The failure mode where a chunk's meaning depends on a noun in an earlier chunk.
- **antecedent** — the thing a pronoun refers back to.
- **apples-to-apples** — fair comparison between two like things; reference and signal must share shape.
- **asymmetric embedding** — query and passage embedded with different task flags so they project into the same shared space from opposite ends.
- **asymptote** — a curve approaching a line forever without touching. BM25's TF saturates at `k1 + 1`.
- **attention** — transformer mechanism letting each token "look at" every other token in the input.
- **autoregressive** — predicting the next token from your own past tokens (decoders: GPT, Claude, Llama).
- **baseline** — the reference point; what every intervention is measured against.
- **batch** — group processed together. One HTTP call with many inputs is N× cheaper and faster.
- **BCE / binary cross-entropy** — workhorse classification loss. `−log` of model's confidence in the correct answer.
- **belt-and-suspenders** — using two redundant safeguards for the same job.
- **Bernoulli distribution** — math model of one biased coin flip; the probability model BCE assumes.
- **bi-encoder** — two islands with a bridge. Embeds query and doc separately and compares with cosine; pre-indexable.
- **bidirectional** — attention where every token can attend to tokens both before AND after (encoders).
- **BM25** — "Best Matching, version 25." Lexical retrieval score with TF saturation and length normalization.
- **bottleneck** — the slowest stage of a pipeline; the rate-limiting factor.
- **bounded cost** — has a hard ceiling. Reranker cost is independent of corpus size.
- **bouncer** — club doorman. The CI gate.
- **breadcrumbs** — bits left to retrace a path. `chunk_ids` for citation reuse and surgical invalidation.
- **bubble forward** — good docs at the back rise through successive overlapping rerank windows.
- **calibration** — does the number you say match the long-run frequency of what actually happens? A property of model outputs where absolute value matches empirical probability.
- **canary release** — miners' canary; deploy to a tiny fraction first.
- **cache write / read** — Anthropic prompt caching: write at 1.25× normal price; read at 0.10× (90% discount).
- **causal mask** — triangular matrix that zeros out attention to future tokens.
- **centroid** — geometric center; mean position of a set of vectors.
- **chunk** — a slice of a source document, embedded as one vector.
- **CI gate** — a barrier that blocks a deploy if quality drops below floor or regresses too far.
- **citation** — reference to a source backing a claim. `[1]`, `[2]` markers mapped to retrieved chunks.
- **CLS token** — special "summary" slot at position 0; the score head reads from it.
- **closed vocabulary** — TF-IDF only knows words it saw at training; new SKUs get default weights.
- **cold start** — having no historical data to work with.
- **commodity** — swappable, non-differentiated. *"The LLM is a commodity. Your retrieval is your moat."*
- **conjunctive** — joined with AND; every clause must be true.
- **consensus vs coverage** — same fusion math, different roles. Multi-query rewards agreement; decomposition distributes per-item credit.
- **context manager** — Python `with` pattern; setup on entry, cleanup on exit.
- **contextual retrieval** — Anthropic Sept 2024 technique: prepend a 50–100 token LLM blurb to each chunk before embedding.
- **corpus** — Latin "body." The body of documents being searched.
- **cosine similarity** — direction-only similarity, computed by dividing dot product by both norms. `+1` = same direction, `0` = perpendicular, `−1` = opposite.
- **critical path** — the longest sequence of dependent steps; what the user waits for.
- **cross-cutting query** — requires synthesizing across multiple documents; needs LLM-level reasoning, not pointwise scoring.
- **cross-encoder** — read query and doc together. Returns one scalar per pair; not pre-indexable.
- **decay** — gradual quality drop as the world changes.
- **decoy** — deliberately-similar-but-different test query used to probe false positives.
- **decomposition** — split a comparison/aggregation query into per-item sub-questions, RRF-fuse.
- **defense-in-depth** — multiple independent layers each catching a class of failure.
- **degenerate** — a metric that becomes trivial because conditions can't exercise it (recall@5 with only 4 docs).
- **dense vector** — every position carries a meaningful nonzero value.
- **distractor** — a wrong answer that looks tempting (miso-ramen mentioning raw egg vs caesar's actual raw yolk).
- **distribution shift** — deployment data differs from training data; calibration becomes invalid.
- **divergence** — single number measuring how different two distributions are.
- **dot product** — pair-wise multiply then sum; bigger when arrows point the same way.
- **drift** — gradual change in query distribution; alert to investigate, not auto-fix.
- **dual-channel** — two parallel paths processing the same input. HyDE: dense uses the answer-embedding, BM25 uses the original query.
- **ECE / expected calibration error** — total deviation from the y=x reliability diagonal.
- **embarrassingly parallel** — sub-tasks have zero dependencies on each other.
- **embedding** — a fingerprint for meaning; a list of floats. NOT a readable summary.
- **fail closed** — default to a safe state when something goes wrong (parse failure → passthrough).
- **fail-open parser** — extract IDs, dedupe, append missing at end; never error on malformed LLM output.
- **fan-out** — one input branching into many parallel calls.
- **fingerprint** — a unique pattern identifying one specific thing.
- **fire-and-forget** — kick off an async task without blocking on its result.
- **flame chart** — horizontal-bars-nested-vertically diagram showing where time goes.
- **floor / ceiling** — minimum acceptable / maximum acceptable bounds.
- **footgun** — a feature that looks like it works but reliably hurts you.
- **forward pass** — one full trip through the network, input to output.
- **funnel** — wide top, narrow bottom. Pipeline that over-retrieves for recall then filters for precision.
- **fusion** — combining two or more ranked lists into a single combined ranking.
- **GIGO** — Garbage In, Garbage Out. A model's output quality is bounded by its input quality.
- **golden set** — fixed evaluation queries with reference answers; re-run on every change.
- **graceful degradation** — quality drops smoothly with shrinking dimensions instead of falling off a cliff.
- **grounding** — answer is tied to (and only to) the retrieved passages, not training data.
- **hallucination** — fluent, confident text not grounded in any source.
- **hard negatives** — irrelevant docs that look superficially relevant; teach fine distinctions but distort calibration.
- **hedging** — spreading your bet to limit downside; BCE forces models to avoid extreme confidence.
- **hit / miss** — landing on / missing the target.
- **hit density** — hits per unit of document length. BM25 rewards density, not absolute hit count.
- **HNSW** — Hierarchical Navigable Small World. Multi-layer graph for sub-linear nearest-neighbor search.
- **homogenization** — contextual blurbs collapsing semantically-different items into more uniform vectors.
- **HyDE** — Hypothetical Document Embeddings. LLM writes a hypothetical answer; embed THAT for dense retrieval.
- **hydrate** — to add detail to a thin reference. Search returns child IDs; we look up parent text.
- **idempotent** — Latin "same power." Re-running produces the same state.
- **IDF** — Inverse Document Frequency. Rare words matter more.
- **inverted index** — flips `document → words` to `word → list of documents`. Three orders of magnitude smaller than dense storage.
- **isotonic regression** — non-decreasing step function for non-parametric calibration.
- **joint attention** — every token can attend to every other token; the cross-encoder's superpower.
- **JSONL** — JSON Lines; one JSON object per line; append-only and stream-friendly.
- **knob** — a parameter you tune by experimentation.
- **knowledge distillation** — train a small model to imitate a big one (LLM router → SVM).
- **late chunking** — embed full doc with long-context attention, then mean-pool per chunk.
- **leak** — a wrong cached answer reaching a user; one leak = one user-visible bug.
- **lever** — a control you can pull to change a system's behavior.
- **lexical** — about exact words, no understanding of meaning.
- **listwise rerank** — give the model the whole list and ask for a ranked output (RankGPT).
- **load-bearing** — architectural term; the trick the technique can't function without.
- **logit** — raw network output before sigmoid/softmax.
- **lost-in-the-middle** — LLMs pay most attention to start and end of prompt, least to the middle.
- **manifold** — curved surface with fewer dimensions than the space it sits inside.
- **Matryoshka** — Russian-doll-trained embedding; each smaller doll is complete, not a broken piece.
- **mean-pool** — average per-token vectors into one chunk-level vector.
- **metadata** — scalar fields (string/number/bool) attached to a chunk. The thing that turns search into a product.
- **mic-drop** — a confidence gesture after a powerful statement.
- **mirage** — a metric improvement that doesn't survive contact with the other dimensions.
- **MLE / maximum likelihood estimation** — pick parameters making observed data most probable.
- **moat** — a competitive advantage that's hard for competitors to copy.
- **MRR / Mean Reciprocal Rank** — `1/rank` of the first correct result, averaged across queries.
- **multi-query** — N paraphrases, hybrid each, RRF-fuse rankings.
- **negation polarity** — asserting (positive) vs denying (negative). Bi-encoders are notoriously bad at distinguishing.
- **NLI / natural language inference** — model that scores whether one text contradicts/entails another.
- **NLTK** — Natural Language Toolkit; the OG Python NLP library.
- **OOD** — out-of-distribution; queries about topics the corpus has nothing to say about.
- **OpenInference** — open-standard schema for LLM-app traces; vendor-neutral.
- **oracle outcome** — the answer you'd get if you could see the future.
- **orthogonal** — at right angles, independent. Two retrievers are orthogonal when their failures don't overlap.
- **over-fetch** — pull `top_k × 3` (or more) from each retriever before fusing; gives RRF a wider candidate pool.
- **parametric memory** — world knowledge baked into model weights during training.
- **parent-doc retrieval** — index small "child" chunks for matching, return larger "parent" chunks for generation.
- **passthrough** — send the user's query unchanged.
- **percentile** — the value above which only the top X% of distances sit.
- **permutation** — a reordering of the same set.
- **persistent client** — a vector DB connection that survives across runs.
- **Platt scaling** — 2-parameter logistic regression mapping raw logit → probability.
- **playbook** — recommended sequence of actions; a default, not a rule.
- **pointwise scoring** — scoring each `(query, doc)` pair independently.
- **post-hoc** — Latin "after this." A step bolted on AFTER training.
- **precision@k** — fraction of top-k results that are actually relevant.
- **prompt caching** — Anthropic API discount for cached prefixes; the economic engine of contextual retrieval.
- **provenance** — the chain from a chunk back to its parent document and source file.
- **quantization** — fewer bytes per number (float32 → float16 → int8 → binary).
- **RAGAS** — production eval framework; LLM-as-judge metrics for faithfulness, answer_relevancy, context_precision, context_recall.
- **ratchet** — one-way mechanism preventing backward motion. Floor + tolerance + last-known-good baseline.
- **recall@k** — fraction of expected relevant docs that appeared in top-k.
- **reciprocal** — `1/x`. In RRF, makes higher ranks contribute more.
- **regression** — going backwards. New version scoring worse than last passing version.
- **reliability diagram** — chart of predicted score vs observed frequency; perfect calibration traces y = x.
- **reranker** — second-stage scorer; refines a candidate set already retrieved.
- **rolling window** — most-recent N items; old items drop as new ones arrive.
- **RRF / Reciprocal Rank Fusion** — `score = Σ 1/(k + rank)` across ranked lists. Ignores raw scores; uses ranks only.
- **same-family circularity** — judge LLM and generator LLM from the same family share blind spots.
- **sandwich prompt** — rules at the top AND a brief reminder at the bottom of the prompt.
- **saturation** — the point where additional occurrences stop adding meaningful score (BM25 ceiling at `k1 + 1`).
- **scale-free** — meaning doesn't depend on the unit of measurement. Ranks are scale-free; scores aren't.
- **self-query** — LLM extracts structured filters from natural language.
- **semantic anchor** — a specific fact or distinctive word that pins the embedding to a unique region of the meaning-map.
- **semantic chunking** — cut at biggest inter-sentence distance percentile.
- **shadow** — candidate pipeline tracking real traffic without affecting it.
- **ship (verb)** — release / deploy to real users.
- **sigmoid** — squashes any real number into (0, 1).
- **slow bleed** — quality dropping by a tiny amount per release; invisible week-to-week, devastating over months.
- **softmax** — converts a list of raw scores into a probability distribution that sums to 1.
- **span** — one timed unit of work in a trace.
- **sparse vector** — most positions are zero (BM25 vocabulary indexing).
- **stale** — out of date; corpus or cache that hasn't been updated.
- **structured extraction** — getting the LLM to produce machine-parseable output (JSON, function calls).
- **sub-linear** — work grows much slower than collection size (HNSW: 1B vectors → ~10K comparisons).
- **subword tokenization** — text split into ~30K–50K learned pieces; rare strings get shredded.
- **swap** — improving on metric A while getting worse on B; net-zero or negative.
- **table-stakes** — the baseline feature you must have to be taken seriously (citations).
- **temperature** — divisor on logits before softmax. RAG uses 0–0.3 for faithfulness.
- **temperature scaling** — single learned scalar dividing the logit before sigmoid; the simplest post-hoc calibration.
- **threshold** — a numeric bar; scores above count as hit, below as miss.
- **tokenization** — split text into ~3/4-of-a-word tokens.
- **top-k** — how many results to return; the result-size knob.
- **TPD** — tokens per day. Free-tier daily quota that bites real evaluation runs.
- **trace** — the full timeline of one request, made of nested spans.
- **trend file** — record of metric over time; durable artifact for diff-based gating.
- **tripwire** — automated signal to investigate; not auto-fix.
- **TTL** — time-to-live; how long a cache entry stays valid.
- **U-shape attention** — LLMs attend to start and end most, middle least.
- **unmoored** — drifting; come loose from its anchor.
- **uncalibrated** — score is rank-only signal, not a probability you can threshold cross-query.
- **vibe** — a feeling, an intuition; "it seems to work" with no measurement.
- **warmup** — initial period where alerts are ignored because we don't have enough data.

---

## Production checklist

Synthesized across all 10 lessons. Use this when reviewing a RAG system before it ships.

**Chunking**
1. Default to recursive 512-char with 80-char overlap (~16%). Tune from there with an eval set.
2. Prepend `doc title > section heading` to each chunk before embedding (5–10% recall@5 lift, free).
3. Choose by corpus shape: tiny self-contained → naive; anaphora-heavy → contextual; hierarchical → parent-doc; cross-paragraph dependency in <8K-token docs → late chunking.
4. Use prompt caching when contextualizing — without it, contextual retrieval is too expensive to ship.

**Retrieval**
5. Use cosine for text embeddings. Make the metric explicit at collection creation (`hnsw:space: cosine`).
6. Always use asymmetric embedding tasks (`retrieval.query` vs `retrieval.passage`).
7. Add hybrid (BM25 + dense + RRF) as soon as your corpus contains rare tokens (codes, SKUs, UUIDs).
8. Over-fetch by 3× before fusion or rerank — under-fetching silently destroys recall.
9. Pick orthogonal metadata axes (`category`, `audience`, `tier`, `language`, `last_updated`); never bake combinations into a single field.

**Query understanding**
10. Route per query: passthrough for distinctive-keyword queries; HyDE for negation/vague; multi-query for ambiguous; decomposition for cross-cutting.
11. Self-query (LLM extracts filters + semantic remainder) on corpora with rich structured metadata; lift reaches +0.4 recall@5 on the support-ticket corpus.
12. Wrap any LLM-emitted filter in normalize → validate → fall-back-to-passthrough; treat LLM output as untrusted input.

**Reranking**
13. Cross-encoder rerank as stage 2 of the funnel: hybrid 30 → cross-encoder 20 → LLM listwise 10 → top-5 to LLM.
14. Add LLM listwise rerank only for cross-cutting/comparison queries — it adds 4–6s latency and ~9× cost.
15. Conditional reranking: cheap classifier gates the slow stage so easy queries skip straight to the LLM.

**Generation**
16. Sandwich prompt: rules at top + one-sentence reminder at bottom (defends against lost-in-the-middle).
17. Mandatory abstention phrase, exact wording. Track abstention rate; sweet spot is 5–25% depending on corpus coverage.
18. `temperature=0.1` for RAG. Higher temp destroys abstention.
19. XML-wrap dynamic content (chunks, user query) — prompt-injection defense via structural separation.

**Eval**
20. Build a golden set with categories that catch different failure modes: paraphrase, subtle-detail, negation, cross-cutting, multi-recipe, fact-lookup, abstention.
21. Track recall@k AND precision@k AND MRR AND chunk_hit@k. Recall@k = 1.000 alone is a broken scorecard.
22. Use RAGAS faithfulness as the gate metric, with a cross-family judge.
23. CI gate: absolute floor (≥0.85 faithfulness) AND regression tolerance (≥last_pass − 0.02). Compare against last-known-good, not last run.

**Caching, observability, drift, rollout**
24. Semantic cache with model-specific threshold (re-tune on every embedding-model swap). Daily 20-sample manual spot-check for false positives. Held-out should-miss set in CI.
25. Emit OpenInference JSONL traces from day one, even without a UI. Phoenix / LangSmith ingest natively when you're ready.
26. Drift reference must be QUERIES, not chunks (apples to apples). Cold-start with a synthetic query bank or 7-day bootstrap snapshot.
27. Shadow before A/B. Shadow proves "not dangerous"; A/B proves "users like it." Win is conjunctive: faithfulness AND latency AND cost.
28. Invalidate cache immediately on corpus change or embedding-model swap — never rely on TTL alone for correctness.

---

## Dependency map

A text-art view of how the lessons build on each other. Arrows = "depends on" / "builds upon."

```
                            Lesson 1
                       (embeddings, cosine)
                                |
                                v
                            Lesson 2
                     (Chroma, metadata, HNSW)
                                |
                                v
                            Lesson 3
                     (chunking strategies)
                                |
                                v
                            Lesson 4
            (RAG loop: retrieve -> generate -> cite -> eval)
                  |             |             |
                  v             v             v
              Lesson 5      Lesson 6      Lesson 7
              (hybrid       (cross-       (HyDE, multi-query,
              BM25+RRF)     encoder       decomposition,
                            rerank)       self-query)
                  |             |             |
                  +-------+-----+-------------+
                          v
                       Lesson 8
              (contextual / parent-doc / late chunking)
                          |
                          v
                       Lesson 9
            (LLM listwise rerank + RAGAS + CI gate)
                          |
                          v
                       Lesson 10
       (caching, tracing, drift, regression gate, shadow/A/B)


Layer view (what each lesson FIXES):

  query layer       --->  Lesson 7 (rewrite, HyDE, decompose, self-query)
  chunk layer       --->  Lessons 3, 8 (recursive -> contextual / parent / late)
  retrieval layer   --->  Lessons 2, 5 (Chroma + hybrid + RRF)
  rerank layer      --->  Lessons 6, 9 (cross-encoder -> LLM listwise)
  generation layer  --->  Lesson 4 (prompt sandwich + abstention + citations)
  eval layer        --->  Lessons 4, 9 (recall/MRR -> RAGAS faithfulness)
  ops layer         --->  Lesson 10 (cache, trace, drift, gate, shadow)


Compensation stack (each layer compensates upstream pointwise limits):

  rare tokens (BM25 wins)     -->  hybrid (lesson 5)
  negation, vague queries     -->  HyDE / multi-query (lesson 7)
  cross-doc comparison        -->  decomposition (l7) OR LLM listwise (l9)
  ranking precision           -->  cross-encoder rerank (lesson 6)
  anaphora in chunks          -->  contextual retrieval (lesson 8)
  small chunk + LLM context   -->  parent-doc (lesson 8)


GIGO floor - every layer can only re-judge what reaches it:

  generation can only ground in retrieval's top-k
  rerank can only reorder retrieval's candidates
  retrieval can only find what chunking surfaced
  chunking can only embed what loaders parsed
                    ^
              arrow of intervention points UPSTREAM
```

---

> *"Evaluation isn't a vibe, it's a scorecard. And sometimes the scorecard says 'don't ship.'"*
