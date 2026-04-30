# Lesson 7 — Query Understanding: Fixing What Reranking Couldn't

Lesson 6 closed with a falsified hypothesis — the cross-encoder reranker LOST on the cooking corpus (MRR 0.611 vs hybrid 0.708) and two queries got brutally worse. **Q4 negation** ("baked recipe NOT garlic") fell from 0.25 → 0.00 because the cookies recipe never made it into the top-15 candidates rerank could see. **Q5 cross-cutting** ("longest hands-off step") fell from 1.00 → 0.33 because cross-encoders score `(query, doc)` pointwise — they cannot compare across documents. The mechanical takeaway: **the reranker only sees what retrieval found.** If the right chunk isn't in the candidate pool, no downstream stage can recover it. Lesson 7's fix is upstream of retrieval: transform the QUERY before it ever hits BM25 or the bi-encoder. Four strategies, one router, and a self-query layer that lifts recall +0.425 on the user-1 support-ticket corpus. The mindset to take away: **the query embedding was the bug all along.**

---

## 1. The motivation — why reranking wasn't enough

Lesson 6 ended with a precise diagnosis:

| Failure | Type | Why rerank can't fix it |
|---|---|---|
| **Cross-cutting comparison** ("longest hands-off step") | Mechanical (pointwise architecture) | Cross-encoder scores one pair at a time, no visibility into other candidates during scoring |
| **Negation polarity** ("NOT garlic") | Trained (data sparsity) | Even with joint attention, MS MARCO-trained cross-encoders rarely see "X / NOT X" contrast pairs |
| **GIGO** (right doc not in top-15) | Pipeline | The reranker can only reorder what retrieval surfaced |

The first two are different in nature — cross-cutting is **architecture-locked** (no amount of training fixes a pointwise scorer that can't compare), negation is **data-fixable in theory**. But for both, lesson 7 attacks the same upstream layer: the query.

In 2026 the umbrella term for picking a strategy per-query is **adaptive RAG**. The system inspects the query at runtime, classifies it, and applies the rewrite (or non-rewrite) that fits. This is the dominant production-grade pattern — it consistently beats picking one strategy for the whole pipeline.

**Gloss**
- **upstream** — earlier in a flow (the river-source side). *Here*: the query layer is upstream of retrieval, which is upstream of rerank.
- **lift** — a measurable improvement from baseline. *Here*: the absolute MRR / recall delta vs the no-rewrite pipeline.
- **adaptive RAG** — umbrella term for routing rewrite/retrieval/generation choices per query rather than picking one pipeline. *Here*: the lesson 7 production posture.

---

## 2. The four strategies — one contract, four shapes

Every rewrite returns a `RewriteResult` dataclass. The orchestrator inspects three fields:

- `sub_queries: list[str]` — what to actually retrieve with (length 1 for passthrough/HyDE, length N for multi-query/decomposition).
- `use_embedding: list[float] | None` — only HyDE sets this. The embedding of the LLM-generated hypothetical answer; the dense retriever uses it directly.
- `extra: dict` — strategy-specific scratchpad for telemetry.

`VALID_STRATEGIES = ("passthrough", "hyde", "multi_query", "decomposition")` is the closed set. The router returns one (or falls back to passthrough on parse failure).

### Strategy comparison

| Strategy | Mechanic | Wins on | Hurts on |
|---|---|---|---|
| **passthrough** | Send the user's query unchanged | Queries already aligned with corpus vocabulary (proper nouns, distinctive keywords, exact tokens) | Nothing — but you miss recall on hard queries |
| **HyDE** | LLM writes a hypothetical answer paragraph; embed THAT for dense (BM25 still uses original query) | Short / vague / paraphrased / **negation-bearing** queries | Hallucinates on internal corpora without grounding; redundant on well-aligned queries |
| **multi-query** | LLM emits N paraphrases; hybrid each, RRF-fuse N ranked lists | Phrasing-ambiguous queries with no privileged vocabulary | 4× retrieval cost; dilutes well-anchored queries |
| **decomposition** | LLM splits cross-doc query into one concrete sub-question per item | Cross-cutting comparison/aggregation across multiple docs | RRF spreads credit across candidates → MRR drops even when recall is high |

### Why each one works (or doesn't)

**Passthrough** — Rewriting can only HURT a query whose vocabulary already matches the doc's. "How long do I bake the lasagna at 375" has BM25-perfect tokens AND tight semantic alignment. HyDE on this would add LLM filler ("middle rack", "until bubbly") that drifts the dense vector. Multi-query dilutes the signal across 3 paraphrases each carrying 1/N of the original weight in RRF. **In the eval, passthrough won or tied 4 of 6 queries.**

**HyDE** — Questions and answers live in different regions of embedding space. Questions are short and abstract; answers are long, concrete, and use the right vocabulary. Embed the answer, search with that. Critically, the original query is kept for BM25 — the hypothetical paragraph is full of LLM filler that would tank lexical match. So HyDE is a **dual-channel** pattern: dense uses the answer-embedding, BM25 uses the original question, RRF fuses. **Q4 went 0.25 → 1.00 because the cookies-shaped paragraph embeds right next to the cookies recipe.**

**Multi-query** — One vector is one point in semantic space. N paraphrases give N points, and the union of their nearest neighborhoods covers more ground. The original query is **always prepended** as a safety belt — if the rewrites drift, the original's hits still feed RRF. Two design choices matter: prompt explicitly says "vary the vocabulary and angle", and `temperature=0.3` (vs 0.0 elsewhere) so paraphrases come out genuinely different. **Got highest recall@5 at 1.000.**

**Decomposition** — A query like "longest hands-off step across all recipes" cannot be answered by one vector — comparison is an OPERATION, not a feature in semantic space. Decomposition splits it into per-recipe sub-questions. Each is concrete enough that ordinary retrieval handles it. RRF fuses the N rankings to guarantee per-item coverage. The original query is **NOT prepended** — its un-answerable embedding would pull noise. The downstream LLM does the actual comparison; decomposition's job is to make sure every candidate has a chunk in the top-K. **Trades MRR for coverage.**

### The two RRF flavors

Same `reciprocal_rank_fusion(ranked_lists)` code as lesson 5 (math is `1/(k + rank)`), different semantic role:

| Use | What gets fused | Same query? | Flavor |
|---|---|---|---|
| **Lesson 5 hybrid** | dense + BM25 | Yes — same query, different retrievers | Consensus |
| **Multi-query** | N paraphrase rankings | No — same retriever, paraphrased queries | Consensus (rewards agreement) |
| **Decomposition** | N sub-question rankings | No — same retriever, different sub-questions | Coverage (distributes the credit) |

RRF doesn't care where lists come from. It generalizes to N retrievers, N queries, N parameter settings — anything with a ranked output over a shared item universe.

**Gloss**
- **fan-out** — one input branching into many parallel calls (a hand-fan opening from one rivet to many ribs). *Here*: one user query becoming N retrieval calls.
- **dual-channel** — two parallel paths processing the same input. *Here*: HyDE runs dense on the answer-embedding and BM25 on the original query.
- **safety belt** — a backup that catches you if the primary fails. *Here*: prepending the original query so RRF still has its hits if the LLM rewrites are bad.
- **consensus vs coverage** — same fusion math, different semantic roles. *Here*: multi-query rewards agreement, decomposition distributes per-item credit.

---

## 3. The orchestrator — three fan-out shapes

`run_with_strategy` is where strategies meet the retrieval layer. Critically, the four strategies do NOT fan out the same way — that's why an orchestrator exists instead of a single "rewrite then search" loop.

| Strategy | Fan-out shape |
|---|---|
| **passthrough** | One hybrid call. No LLM, no fan-out. |
| **HyDE** | One dense call (with answer-embedding) + one BM25 call (with original query) → RRF-fuse. Dual-channel. |
| **multi-query / decomposition** | N hybrid calls (one per sub-query) → RRF-fuse N inner-RRF outputs. Two layers of RRF. |

The over-fetch knob from lesson 5 (`HYBRID_OVERFETCH`) applies per sub-query — each sub-query fetches `top_k * 3` candidates so the outer fusion has slack. Without overfetch, a recipe whose best chunk sits at rank 6 (just past top-5) of one sub-query would never reach the outer fusion.

The single-point-of-contract pattern: the orchestrator doesn't know whether `sub_queries[0]` is the original query (multi-query case) or a sub-question (decomposition case). It just iterates whatever it's handed. Strategies decide what fills the contract.

---

## 4. The router — adaptive RAG in 50 lines

A single Llama-3.3-70B call with a four-way classifier prompt. Routing rules:

| Strategy | Trigger |
|---|---|
| `passthrough` | Distinctive keywords appear verbatim in docs (proper nouns, domain terms, numbers). User already knows the corpus's vocabulary. |
| `hyde` | Short / vague / paraphrased OR contains negation (`NOT`, `without`, `doesn't`, `no X`). |
| `multi_query` | Phrasing-ambiguous queries with multiple plausible vocabularies ("best dish for date night"). |
| `decomposition` | Comparison/aggregation across multiple docs ("which has the longest", "compare X and Y", "out of all"). |

The parsing is **belt-and-suspenders**: lower-case → strip punctuation/quotes/markdown bold → validate against the closed set → fall back to passthrough on parse failure. Fail closed to the cheapest strategy.

### The intent-vs-oracle gap

The router picked the best strategy on Q1, Q3, Q4, Q6 (4 of 6 perfect MRR=1.0). It picked decomposition for Q5 — reasonable by the rules (it's a cross-recipe comparison), but passthrough actually scored better. **Routing by intent isn't routing by oracle outcome.** You accept the gap as the price of acting without ground truth — the router can't see which strategy will retrospectively win.

### LLM router vs TF-IDF + SVM — the production maturity arc

The 2026 trade-off you should know: for a stable closed-class problem (4 strategies, hundreds of routing examples), a TF-IDF + SVM classifier outperforms LLM routing on both F1 (~0.928) and latency (~5ms vs ~400ms). RAGRouter-Bench reports surface keyword patterns (TF-IDF) actually beat sentence-embedding features by ~3 macro-F1 points — routing intent IS lexical, semantic embedding adds noise.

So why ship the LLM first?

1. **Cold start.** SVM needs hundreds of `(query, strategy)` labeled pairs. Day 1 you have zero. LLM routing works from English rules immediately.
2. **Editable in plain English.** New rule = edit one line of prompt, ship. SVM rule change = label new examples + retrain + validate no regression on other classes + redeploy pickle.
3. **Zero new infra.** You're already calling Groq for the rewrites. Adding routing through the same endpoint = no new dependency. SVM brings sklearn + saved model + training pipeline + model registry.

The hidden fourth reason — **the production maturity arc**:

| Phase | Strategy | Why |
|---|---|---|
| **Day 1** | LLM router with English rules | Ship instantly, zero labels needed |
| **Months 1-3** | Same LLM router; log every `(query, llm_chose, downstream_eval_score)` | Silently build a labeled dataset |
| **Month 4+** | Train TF-IDF + SVM on logged labels; LLM becomes low-confidence fallback | Distill the slow oracle into a fast classifier |

The LLM and the SVM aren't competing — the LLM is the **scaffold** that bootstraps the SVM, and a clean fallback for ambiguous queries forever after. This is **knowledge distillation**: extract knowledge from a big model into a smaller one. The signal to start the distillation phase: routing accuracy plateaus on the LLM and you've collected enough logged labels.

### The TF-IDF gotcha — closed vocabulary

TF-IDF computes IDF (inverse document frequency) **once** from the training corpus: `IDF(word) = log(N / df(word))`. Words like `the` (in 198/200 queries) get tiny weight; words like `compare` (5/200) get big weight. Each query becomes `TF × IDF` per word — a vector the SVM classifies.

The catch: TF-IDF is **closed-vocabulary** — it only knows words it saw during training. New product names, novel SKUs, or fresh error codes get dropped or assigned defaults. The SVM has zero signal from them. LLMs avoid this because they tokenize at the subword level and have learned representations for any combination. This is one more reason the LLM-then-distill pattern works: LLM handles drift, SVM handles known patterns fast.

**Gloss**
- **belt-and-suspenders** — using two redundant safeguards for the same job. *Here*: lower-case + strip + validate + fall back — four parsing safeguards.
- **fail closed** — to default to a safe state when something goes wrong. *Here*: parse failure returns passthrough — the cheapest, lowest-risk strategy.
- **oracle outcome** — the answer you'd get if you could see the future. *Here*: the strategy that would actually score best, which the router can't know in advance.
- **cold start** — having no historical data to work with. *Here*: deploying a router on day 1 with zero labeled query→strategy examples.
- **knowledge distillation** — train a small model to imitate a big one. *Here*: the LLM router labels queries and the SVM learns the mapping cheaply.
- **closed vocabulary** — only knows words seen at training time. *Here*: TF-IDF's structural limit; LLMs sidestep via subword tokenization.

---

## 5. Why bi-encoders fail on negation (and why HyDE rescues)

This is the deeper Q5 from the chat — worth keeping front-of-mind because it explains the entire HyDE win.

A bi-encoder embedding of `"which baked recipe does NOT use any garlic"`:

1. Tokenize into ~10 tokens.
2. Compute small per-token embeddings.
3. Mean-pool (or CLS-pool) into ONE vector.

`NOT` is **1 of 10 tokens**. Its contribution to the averaged vector is ~1/10. The other 9 tokens (about garlic, baking, recipes) dominate. The vector lands in the neighborhood of "baked recipes that involve garlic" — exactly the wrong place.

The intuition "it should know this is negation" is wrong about HOW bi-encoders work. The bi-encoder never sees the documents while embedding the query. It just produces a vector. Whether the vector lands well is purely a function of training — and contrastive training rarely contains pairs like `"I love cats"` / `"I do not love cats"` labeled DISSIMILAR. Without that signal, `NOT` gets treated like a stopword.

| Model type | Can represent negation? | Trained well on it? | Result |
|---|---|---|---|
| **Bi-encoder** (dense) | Barely — one vector, NOT is 1/N | No (rare in training) | Fails badly |
| **Cross-encoder** (reranker) | Yes — joint attention | Mostly no | Fails sometimes |
| **LLM reranker** | Yes — attention + reasoning | Yes (instruction-tuned) | Handles well |

**HyDE laundering.** HyDE doesn't fix the bi-encoder. It dodges the problem by translating the query into the answer's language first:

```
Query:                "which baked recipe does NOT use any garlic"
LLM hypothetical:     "Chocolate chip cookies are baked goods that contain
                       flour, butter, sugar, vanilla, eggs, and chocolate
                       chips. They do not contain garlic..."
```

Now you embed the hypothetical. It mentions cookies, flour, butter, chocolate — lands near the actual cookies recipe. The "NOT" still doesn't matter much in the embedding, but it doesn't NEED to — the positive description of cookies does the work. **You launder a negation question through LLM reasoning into a positive description that bi-encoders can handle.**

> Memory hook: bi-encoders can't handle negation because one vector can't carry it. HyDE rewrites the question as a positive description so negation never matters.

---

## 6. HyDE prompt scaling — small corpora vs big corpora

The agent-1 HyDE prompt lists all 5 recipes inline. That doesn't scale to 50K docs — but you don't need to. The pattern stays ~500 tokens regardless of corpus size:

```
Stable cached prefix (~500 tokens):
  - Domain description (one paragraph)
  - 2-3 few-shot examples
  - Output format guidance

Per-query suffix (~50 tokens):
  - Just the question
```

### The counter-intuitive flip

**Small corpora need MORE grounding. Big corpora need LESS.**

- **5-recipe toy** — the LLM's training data has WAY more cooking knowledge than YOUR corpus. It will happily invent "Lemon Blueberry Coffee Cake" — real dish, not in your cookbook. You have to actively constrain it by listing the 5.
- **50K-doc product catalog** — the LLM's general world knowledge of "products in this category" already maps reasonably to what's actually in the corpus. Over-constraining hurts. The original HyDE paper used a fully generic prompt with NO grounding on Wikipedia-scale corpora.

### Internal corpora — the central HyDE limitation

Pure HyDE relies on LLM world knowledge — fails on SaaS-specific stuff (product names, error codes, version numbers). Two fixes:

- **Domain description + few-shot examples** (static) — anchors the style and vocabulary.
- **Retrieval-augmented HyDE** (dynamic) — fast cheap retrieval first, inject top-3 chunks into HyDE prompt as anchors. Adds ~50-100 ms but grounds the LLM in real per-query corpus content.

Naked HyDE on a private corpus = generic garbage. Grounded HyDE works.

The cost trick: prompt caching (Anthropic, OpenAI, soon Groq) makes the long stable prefix essentially free after the first call — first call pays full price, subsequent calls with the same prefix cost ~10% and run ~90% faster. This is why "domain description + few-shot" is the production default.

> Memory hook: few-shot anchors the style, retrieval anchors the facts, prompt caching makes both free at scale.

---

## 7. Self-query — the user-1 challenge

User-1 builds a different layer of query understanding — **structured extraction**. Given `"billing issues from enterprise customers last quarter"`, an LLM extracts:

- **Filter:** `category=billing AND tier=enterprise AND date $gte 20260101 AND $lte 20260331`
- **Semantic remainder:** `"issues"`

Pipeline becomes: `extract_filter → hybrid+rerank with where=filter → top-K`. Filtering removes irrelevant candidates from the search window BEFORE ranking — on a 30-ticket corpus where 8 are billing-related, the dense retriever competes only over those 8 instead of all 30.

### The corpus schema (the load-bearing prompt teaching)

| Field | Type | Allowed values |
|---|---|---|
| `category` | str | `billing`, `technical`, `feature_request`, `account`, `integration` |
| `tier` | str | `enterprise`, `business`, `starter`, `free` |
| `status` | str | `open`, `pending`, `resolved` |
| `date` | **int YYYYMMDD** | `20260325` (NOT `"2026-03-25"`) |
| `error_code` | str | `"ERR_4021"` |
| `sku` | str | `NIMBUS-4012`, `ATLAS-7700`, `PHOENIX-X1` |

**The date-int gotcha.** Chroma requires `$gte`/`$lte` operands to be numeric. Dates stored as int `YYYYMMDD` (sortable, comparable). The LLM prompt MUST emit int dates, not ISO strings. This is the kind of corpus-shape decision that has to be encoded into the prompt's schema section — there's no auto-detection.

### The 5-layer production playbook

LLM output is **untrusted input from a third party**. Treat it that way:

```
prompt → structured output → parser → normalizer → abstention
```

| Layer | Purpose |
|---|---|
| **1. Schema-rich system prompt** | Allowed values + Chroma operator surface + date phrase table + common-mistake DO/DON'T |
| **2. Structured-output mode** | `response_format={"type": "json_object"}` — parsing never depends on regex |
| **3. Parse-or-fallback with one retry** | Try parse; on failure retry exactly once; on second failure fall back to passthrough. Pipeline never crashes. (Why exactly one retry: at temp=0 the second attempt gives the same answer.) |
| **4. Filter normalization** | Repair common LLM violations of DB syntax — defense-in-depth |
| **5. Cheap abstention pre-check** | `collection.get(where=, include=[])` walks metadata only (~1 ms) — skip 500-1000 ms hybrid+rerank when the filter eliminates all candidates |

### The two LLM compliance failures (discovered in production)

The `_normalize_filter` function exists because the LLM keeps emitting Chroma-illegal syntax even at temperature=0:

**Failure A — multi-key flat dict** (caught during eval Q10):
```
LLM emitted (Chroma rejects):
  {"category": {"$eq": "billing"}, "status": {"$eq": "open"}}

Chroma needs:
  {"$and": [{"category": ...}, {"status": ...}]}
```

**Failure B — single-clause $and** (caught during CLI testing):
```
LLM emitted (Chroma rejects):
  {"$and": [{"date": {"$gte": 20260326}}]}

Chroma needs:
  {"date": {"$gte": 20260326}}    (just unwrap; $and requires >=2 clauses)
```

`_normalize_filter` handles both — wraps multi-key flat dicts into `$and` AND unwraps single-clause `$and`/`$or` back to bare clauses, recursively. **Each new LLM failure mode discovered in production gets a small piece of code in the normalizer.** Over months this grows into a validation layer just as important as the prompt.

### Empty-semantic-query fallback

`(result.semantic_query or "").strip() or query` — if the LLM strips so aggressively that `semantic_query` is empty (e.g., "feature requests from free tier" → ""), passing empty string to the embedding API crashes. Fall back to original; the filter does the heavy lifting anyway.

**Gloss**
- **self-query** — a query that "queries itself" by extracting structured intent before searching. *Here*: LLM pulls filterable fields out, leaves a cleaner semantic remainder.
- **structured extraction** — getting the LLM to produce machine-parseable output (JSON, function calls). *Here*: extract `where_filter` + `semantic_query` as JSON.
- **abstention** — choosing to return nothing rather than something wrong. *Here*: when the filter eliminates all candidates, return `[]`, NOT a silent unfiltered fallback.
- **defense-in-depth** — multiple independent layers any one of which catches a class of failure. *Here*: prompt + structured output + parser + normalizer + abstention.

---

## 8. Eval results

### Agent-1 (5-recipe cooking corpus, 6 questions)

| Strategy | Recall@5 | MRR | Chunk Hit | Mean Latency |
|---|---|---|---|---|
| `passthrough` | 0.833 | 0.708 | 0.833 | 1591 ms |
| `hyde` | 0.833 | **0.722** | 0.833 | 1948 ms |
| `multi_query` | **1.000** | 0.700 | **1.000** | 5106 ms |
| `decomposition` | 0.833 | 0.556 | 0.500 | 5410 ms |
| **`auto` (router)** | 0.833 | **0.750** | 0.667 | 5845 ms |

The recovery story for the lesson 6 failure modes:

| Query | Hybrid (L5) | Rerank (L6) | Best L7 strategy | Auto picked |
|---|---|---|---|---|
| **Q4 negation** ("baked recipe NOT garlic") | 0.25 | 0.00 | **HyDE: 1.00** | HyDE → 1.00 ✓ |
| **Q5 cross-cutting** ("longest hands-off step") | 1.00 | 0.33 | **Passthrough: 1.00** | Decomposition → 0.50 (router miss) |

Q4 is the headline — same corpus, same retriever, same model; the only thing that changed is the QUERY. Q5 is the honest one — the router classified by intent (cross-recipe comparison → decomposition) but oracle outcome would have been passthrough.

**The punch line:** auto (MRR 0.750) tops every fixed strategy. **Per-query routing > pick one strategy.** This reframes the lesson 6 "rerank failed" verdict as "we were tuning the wrong layer."

### User-1 (30-ticket support corpus, 25 queries)

| Metric | Baseline (hybrid+rerank) | Self-query | Result |
|---|---|---|---|
| **Recall@5 lift** | — | **+0.425** | PASS (target +0.15) |
| **Filter accuracy** | — | **80%** (20/25) | PASS (target ≥70%) |
| **Abstention check** | — | True | PASS |

The defense-in-depth normalizer was the load-bearing fix — without it the eval crashed on Q10's multi-key flat dict. The +0.425 lift demonstrates that **filtering before ranking** is the highest-leverage move on a corpus with rich, structured metadata.

### Latency reality check

| Strategy | Mean total | Rewrite cost |
|---|---|---|
| `passthrough` | 1590 ms | 0 ms |
| `hyde` | 1947 ms | ~600-1500 ms |
| `multi_query` | 5106 ms | ~700 ms LLM + ~3.5× retrieval |
| `decomposition` | 5410 ms | ~500 ms LLM + ~5× retrieval |
| `auto` | 5845 ms | router ~400 ms + chosen strategy |

For comparison, lesson 6's reranker added ~200 ms. **Query understanding is 5-30× slower than reranking on average.** Two takeaways:

1. **Latency is the cost of asking the LLM what to do.** Every strategy except passthrough touches an LLM at least once before retrieval can run.
2. **Auto-router is the most expensive average path** because it pays both router latency AND chosen-strategy latency, strictly serial.

### Production patterns that fix this

- **HyDE-on-fallback (the critical-path play).** Run the cheap pipeline (passthrough hybrid) first. If the top-1 score (or top-1 vs top-2 gap) is below a confidence threshold, fall back to HyDE. Math: if 80% of queries clear the bar at 600 ms and 20% need HyDE at 1200 ms, average = 720 ms vs HyDE-everywhere at 1200 ms. Almost half the average latency, same MRR on the hard queries.
- **Tiny router model.** Llama 3.1 8B Instant on Groq does the routing in ~150 ms vs ~400 ms for 70B. Classification is easy enough that 8B holds up.
- **Prompt caching.** The static prefix (rules, few-shot, schema) sits in cache; per-query suffix is tiny.
- **Parallelize sub-queries.** N hybrid calls in multi-query/decomposition are embarrassingly parallel — `asyncio.gather` them.

**Critical path** = the sequence of operations a request MUST go through to return a response. Anything ON it adds to user-perceived latency. "Puts rewrites on the critical path" = makes every user wait for the LLM rewrite. HyDE-on-fallback is the runtime decision that keeps rewrites OFF the critical path for easy queries.

**Gloss**
- **critical path** — the longest sequence of dependent steps in a process. *Here*: what the user waits for; rewrites on critical path = every user pays the LLM latency.
- **embarrassingly parallel** — sub-tasks have zero dependencies on each other. *Here*: N sub-queries in multi-query / decomposition can run concurrently.
- **fallback** — a backup option that activates when the primary fails. *Here*: HyDE-on-fallback runs HyDE only when passthrough's confidence is too low.
- **SLA** — service-level agreement, the contractual latency target. *Here*: budget against the realistic mix (passthrough on 70% + rewrite on 30%), not the worst-case.

---

## 9. The updated 2026 playbook

Lesson 6 closed with this tuning order:

```
1. chunking
2. hybrid (BM25 + dense + RRF)
3. rerank (cross-encoder)
```

Lesson 7's eval forces a reorder — **query understanding slots in BEFORE hybrid**:

```
1. chunking              ← non-negotiable upstream (lesson 4)
2. query understanding   ← NEW, before hybrid (lesson 7)
3. hybrid                ← lesson 5
4. rerank                ← lesson 6
NEVER swap embeddings first.
```

Why this exact order:

- **Chunking is non-negotiable upstream.** Bad chunks make every downstream stage bad. Re-chunking late requires re-embedding the corpus.
- **Query understanding before hybrid.** The query layer changes WHAT retrieval can find. Hybrid + rerank can only re-arrange what retrieval found. If the right chunk isn't in the candidate pool, no later stage can recover it. (Lesson 6 Q4: cookies recipe never made it into rerank's top-15. Rerank was reordering a list that didn't contain the answer.)
- **Hybrid before rerank.** Hybrid widens the candidate pool with dual signals (lexical + semantic). Rerank is a precision tool — it sharpens the top of a pool that already has the right docs.
- **Rerank last.** Most expensive per-call (full chunk text via cross-encoder). Only worth running once you know the candidate pool is good.
- **Never swap embeddings first.** Re-embedding the corpus is the most expensive intervention you can make (full re-ingest, full re-index, weeks of evaluation). Always exhaust query understanding, hybrid, and reranking before touching the embedding model. **If the query layer fixes your problem, the embedding model wasn't the bottleneck.**

> The arrow of intervention points upstream.

---

## 10. Cross-lesson connections

### Backward — lesson 6 (reranking)

Lesson 7 IS the resolution to lesson 6's falsified hypothesis. Two failure modes from lesson 6, two fixes here:

| Lesson 6 failure | Lesson 7 fix |
|---|---|
| Q4 negation: hybrid 0.25 → rerank 0.00 | HyDE → 1.00 (negation laundered into positive description) |
| Q5 cross-cutting: hybrid 1.00 → rerank 0.33 | Passthrough holds 1.00; decomposition is the structural fix when hybrid alone doesn't nail it |

The deeper takeaway: **reranking can only reorder what retrieval found.** Lesson 6 spotlighted the candidate-pool problem; lesson 7 fixes the candidate pool itself by transforming the query.

### Forward — lesson 8 (advanced chunking)

Lesson 8 returns to lesson 3 / lesson 4 territory with the 2024-2026 production techniques. The headliner is **Anthropic's contextual retrieval** — prepend a 50-100 token LLM-generated context blurb to each chunk BEFORE embedding. Reportedly cuts retrieval failure rate by 35% standalone, 49% with BM25, 67% with reranking. Plus parent-doc retrieval (small chunks index, large chunks generate) and Jina v3 late chunking.

The connection: lesson 7 transforms the QUERY. Lesson 8 transforms the CHUNK. Both fight the same enemy — the lossy compression of a single embedding into a fixed semantic point. Both use an LLM as an upstream enrichment step. The 2026 playbook stacks them: contextual chunking (better doc embeddings) + query understanding (better query embeddings) + hybrid (lexical safety net) + rerank (precision sharpener).

### Cross-lesson grid

| Lesson | Layer fixed | Mechanism |
|---|---|---|
| 4 | Chunks | Better splits, smaller boundaries |
| 5 | Retrieval signals | BM25 + dense + RRF fusion |
| 6 | Rank precision | Cross-encoder rerank (when it earns its keep) |
| **7** | **Query** | **Rewrite, HyDE, multi-query, decomposition, self-query** |
| 8 (preview) | Chunks (again) | Contextual blurbs, parent-doc, late chunking |

---

## 11. Memory hooks

The 5 quotable lines from this lesson — carry these forward:

1. **"The query embedding was the bug all along."** — The Lesson 7 thesis. Stop tuning rerank; fix the query.
2. **"The reranker only sees what retrieval found."** — Why rerank fails on negation/cross-cutting; why query rewriting beats more reranking.
3. **"Bi-encoders can't handle negation because one vector can't carry it. HyDE rewrites the question as a positive description so negation never matters."** — The HyDE laundering mental model.
4. **"Per-query routing > pick one strategy."** — The auto-router beat every fixed strategy. Adaptive RAG is the 2026 default.
5. **"Treat LLM output as untrusted input from a third party."** — The 5-layer self-query playbook (prompt → structured output → parser → normalizer → abstention).

Bonus, for the playbook reorder: **"Never swap embeddings first. If the query layer fixes your problem, the embedding model wasn't the bottleneck."**

---

## 12. What's next

**Lesson 8 — Advanced Chunking (Contextual Retrieval, Parent-Doc, Late Chunking).** Returns to the chunk side of the equation with the 2024-2026 production techniques. Anthropic's contextual retrieval prepends an LLM-generated 50-100 token blurb to each chunk before embedding (35-67% retrieval-failure reduction reported). Parent-doc retrieval indexes small chunks for precision but feeds large chunks to the generator for coherence. Jina v3 late chunking embeds the full doc once and slices the contextualized vectors per-chunk afterwards.

The connection: lesson 7 fixed the query side, lesson 8 fixes the chunk side. The 2026 production stack is:

```
contextual chunking → query understanding → hybrid → rerank
   (lesson 8)            (lesson 7)         (lesson 5) (lesson 6)
```

Both lesson 7 and lesson 8 are LLM-augmented enrichment passes. The arc closes: every lesson adds one more lever, and **the eval is the only honest answer about whether to pull it.**
