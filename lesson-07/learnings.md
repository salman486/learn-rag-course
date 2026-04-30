# Lesson 7 — Query Understanding: Rewriting, HyDE, and Decomposition

## QA

_Live Q&A from teaching. Filled in as Salman asks questions during the lesson._

### Q1 — Does rerank fail on every "compare candidates against each other" query?

**Yes, and the failure is mechanical (architecture-locked), not a training-data problem.** Cross-encoders are *pointwise*: they score one `(query, doc)` pair at a time, in isolation, with no visibility into the other candidates during scoring. So when the query is "which recipe has the longest hands-off cooking step?", the reranker has no way to compare across recipes — each chunk is scored alone. The answer only exists when chunks are compared to each other; a pointwise scorer is architecturally incapable.

But two flavors of "comparison query" need to be kept distinct:

1. **Comparison resolved INSIDE the chunk.** "Which recipe explicitly mentions a vegetarian variant?" — if a single chunk says "for a vegetarian version, swap the beef for mushrooms", the reranker WILL pull it to the top, because the comparison-resolving language already lives in the chunk. The reranker doesn't need to compare; the chunk did.

2. **Comparison requiring cross-document reasoning.** "Which is the longest." "Which is the cheapest." "Compare X and Y." No single chunk has the answer alone — it has to be synthesized across docs. Reranker dead in the water.

Two fixes (both are in lessons 7 and 9):

- **Listwise reranker** (RankGPT / RankZephyr) — LLM-based reranker that sees all N candidates at once and can reason about relative order. Cost: ~9× cross-encoder, ~35× latency, ~4 NDCG point lift. Lesson 9 territory.
- **Decomposition** (this lesson). Don't ask the *reranker* to compare — restructure the *query* so each candidate gets its own sub-query ("how long does miso-ramen simmer?", "how long does tikka masala simmer?", etc.). Retrieval guarantees per-candidate coverage, and the *generator* does the comparison at LLM time with all per-candidate answers in context. Cheaper than listwise rerank, more interpretable. Becoming the production default for cross-cutting questions.

**Don't conflate this with negation polarity ("NOT garlic", lesson 6's other failure).** Negation is a *training* failure: cross-encoders CAN in principle read "NOT" jointly with the doc (that's the whole architectural advantage over bi-encoders), they just usually don't, because training data rarely teaches polarity well. Negation is data-fixable in theory; cross-cutting is architecture-locked.

**Two failure modes summary:**
| Failure | Type | Fix |
|---|---|---|
| Cross-cutting comparison | Mechanical (pointwise) | Listwise rerank OR decomposition |
| Negation polarity | Trained (data sparsity) | Better training OR rewrite + filter |

### Q2 — Why use an LLM router when TF-IDF + SVM beats it on both F1 and latency?

**Plain-English version first (what every term in the question actually means):**

A **router** is a function that takes a query and picks one of 4 labels: `passthrough`, `hyde`, `multi_query`, `decomposition`. One input (a string), one output (one label from a fixed list). In ML terms = a **classifier**.

There are two ways to build it:

1. **Way A — Ask an LLM.** Prompt Llama, get back the label. Slow (~400ms) and uses tokens, but no setup.
2. **Way B — Train a tiny ML model** (TF-IDF + SVM). Fast (~5ms) and free per call, but you have to train it first.

**Way B unpacked:**

- **TF-IDF** turns sentences into rows of numbers ("vectors") based on word rarity. Words that appear in EVERY query (`the`, `which`) get downweighted; rare words (`compare`, `across all`) get upweighted. So `"compare lasagna and ramen"` becomes a vector where `compare`/`lasagna`/`ramen` are large numbers, everything else is zero. Invented in the 1970s. No deep learning involved.
- **SVM (Support Vector Machine)** is a 1990s ML algorithm. Imagine plotting 200 example query-vectors as 200 dots on a map. The SVM draws boundaries that split the map into 4 regions (one per strategy). New queries land in a region and get that label.
- **Training data** = a collection of `(query, correct_label)` pairs that you give the SVM so it can figure out where to draw the boundaries. The SVM needs ~hundreds of these to work well.
- **Latency** = "time to answer one query." SVM ~5ms (math on CPU). LLM ~400ms (network + 70B params + token generation). SVM is ~80× faster.
- **F1** = a quality score between 0 and 1 for classifiers. Balances "labeled it wrong" + "missed the right answer." 0.928 is good. RAGRouter-Bench reports TF-IDF + SVM hits 0.928 on this kind of routing task.

**The trade-off in one sentence:**

> The SVM is faster and more accurate for this specific job — but requires training data first, and you can't easily change its behavior afterward.

**Three reasons to ship the LLM anyway:**

1. **No training data needed.** SVM wants ~hundreds of pre-labeled examples. Day 1 of a new project you have zero. LLM works immediately because you write the rules in English.
2. **Easy to change.** New rule = edit one line of the prompt, ship. With SVM = collect new training examples + retrain + validate no regression on other classes + redeploy.
3. **Same infra you already have.** Already calling Groq for the rewrites (HyDE generation, decomposition split). Routing through the same endpoint = no new dependency. SVM brings sklearn + saved model + training pipeline + model registry.

**The clever production pattern (the punchline):**

You don't pick one forever. You use both, in order:

| Phase | What you ship | Why |
|---|---|---|
| Day 1 | LLM router with English rules | Works instantly, zero labels needed |
| Months 1-3 | Same LLM router, but log every `(query, llm_chose, downstream_eval_score)` | Silently building a labeled training set |
| Month 4+ | Train SVM on logged labels; LLM becomes low-confidence fallback | Distill the slow oracle into a fast classifier |

The LLM was the **labeler** — slow expensive thing teaches the cheap fast thing. This is **knowledge distillation** (extract knowledge from a big model into a smaller one). The LLM router isn't competing with the SVM — it's how you bootstrap to the SVM, and a clean fallback for ambiguous queries forever after.

**Watch for:** if your routing accuracy plateaus on the LLM, that's the signal to start the distillation phase — you've collected enough logged labels to train something faster.

---

### Q3 — When TF-IDF turns a sentence into a vector, does the rarity come from comparing against all 200 examples?

**Yes — TF-IDF needs the whole training corpus to compute the "rarity" signal. It's a two-step process:**

**Step 1 — done ONCE up front, on the whole training set:**

For every word in the training corpus, count how many of the 200 queries contain it at least once. Then compute its **IDF (Inverse Document Frequency)**:

```
IDF(word) = log(200 / number_of_queries_containing_that_word)
```

Examples:
- `the` appears in 198/200 → IDF = log(200/198) ≈ 0.01 (tiny — boring word)
- `compare` appears in 5/200 → IDF = log(200/5) ≈ 3.69 (big — meaningful)
- `across` appears in 2/200 → IDF = log(200/2) ≈ 4.60 (even bigger)

These IDF scores are computed once and saved as the corpus's "rarity table."

**Step 2 — done per query, fast:**

For any new query:
1. Count how many times each word appears in just THIS query → **TF (Term Frequency)**.
2. Multiply each word's TF by its pre-computed IDF score.
3. Result is the query's vector.

`"compare lasagna and ramen"` →
- `compare`: TF=1 × IDF=3.69 = 3.69
- `lasagna`: TF=1 × IDF=2.5 = 2.5
- `and`: TF=1 × IDF=0.05 = 0.05
- `ramen`: TF=1 × IDF=2.5 = 2.5

That row of numbers (one per word in vocab) IS the vector.

**The gotcha — closed vocabulary:**

Because IDF is computed once from the training corpus, TF-IDF is **closed-vocabulary** — it only knows words it saw during training. New words in production queries (new ingredients, new product names) get dropped or assigned defaults. The SVM has zero signal from them.

LLMs avoid this because they work on **subword tokens** (e.g., `unbelievable` → `un` + `believ` + `able`) and have learned representations for every word combination. So LLM routing is more robust on novel vocabulary even when it loses on average accuracy. This is one more subtle reason the LLM-router-then-distill-to-SVM pattern works: the LLM handles drift, the SVM handles known patterns fast.

---

### Q4 — Our HyDE prompt lists all 5 recipes inline. How do you scale this when the corpus has 50,000 docs?

**Short answer:** you don't list every doc — you list the **domain shape** in a few sentences plus 2-3 **few-shot examples**. The pattern stays ~500 tokens regardless of corpus size.

**The simple production pattern:**

```python
HYDE_PROMPT = """You are writing for a cookbook covering home cooking — 
Italian, American, Indian, Japanese, and Mediterranean cuisines, with 
main courses, baked goods, salads, and side dishes. Write a single short 
paragraph that DIRECTLY answers the question as if quoting from a recipe.

Examples:
Q: how long do I bake the lasagna?
A: Bake the lasagna covered for 30 minutes, then uncovered for 15 minutes
   until bubbly and golden. Let it rest for 15 minutes before slicing.

Q: which dish needs marinating overnight?
A: Chicken tikka masala benefits from overnight marination in yogurt and
   spices for the deepest flavor, though 4 hours minimum will work.

Q: {query}
A:"""
```

Two ideas doing the work:

1. **Domain description instead of doc list** — boundaries ("cookbook, these cuisines") without enumeration.
2. **Few-shot examples** — show the *style* and *vocabulary*; the LLM mimics the pattern.

**The counter-intuitive flip — small corpora need MORE grounding, big corpora need LESS:**

Our 5-recipe toy is small enough that the LLM's training data has WAY more cooking knowledge than our corpus. It will happily invent "Lemon Blueberry Coffee Cake" — real dish, not in OUR cookbook. So we have to actively constrain it by listing the 5.

A 50,000-doc product catalog has so many products that the LLM's general world knowledge of "products in this category" already maps reasonably to what's actually in the corpus. Over-constraining hurts — you're solving a problem you don't have. The original HyDE paper used a fully generic prompt with NO grounding on Wikipedia-scale corpora and it worked.

**Fancier patterns when domain description isn't enough:**

- **Retrieval-augmented prompts.** Do a fast cheap retrieval BEFORE HyDE generation, put top-10 actual chunks in the prompt as context. Adds ~50-100ms latency but grounds the LLM in real per-query corpus content.
- **Domain routing.** Classify the query into a coarse category first ("billing" / "technical" / "feature request"), then use a domain-specific HyDE prompt. Each prompt is small but specialized.

**The cost trick — prompt caching:**

Once domain description + few-shot examples settle into a stable prefix, ship it through prompt caching (Anthropic, OpenAI, Groq all support this). First call pays full price; subsequent calls with the same prefix get ~10% cost and ~90% lower latency. Pay for the long context once, amortize across millions of queries. This is why "domain description + few-shot" is the production default — the long prefix is essentially free after caching.

**Concrete production structure:**

```
Stable cached prefix (~500 tokens):
  - Domain description
  - 2-3 few-shot examples
  - Output format guidance

Per-query suffix (~50 tokens):
  - Just the question

Optional: top-5 retrieval injected into suffix for tricky queries
```

Scales from 100 docs to 100M docs without changing structure. **Memory hook:** "few-shot anchors the style, retrieval anchors the facts, prompt caching makes both free at scale."

---

### Q5 — Why do bi-encoders fail on negation? Don't they "know" it's negation?

**The short answer:** bi-encoders don't *know* anything — they produce one vector per text. Whether the vector lands in the right neighborhood depends entirely on training. Training data rarely includes negation-paired contrast, so models never learn to flip the vector when "NOT" appears.

**Mechanical walkthrough — what a bi-encoder does to "which baked recipe does NOT use any garlic":**

1. Split into ~10 tokens: [`which`, `baked`, `recipe`, `does`, `NOT`, `use`, `any`, `garlic`].
2. Compute small per-token embeddings.
3. Combine into ONE vector via mean pool or CLS pool.

`NOT` is **1 of 10 tokens**. Its contribution to the final averaged vector is ~1/10. The other 9 tokens (about garlic, baking, recipes) dominate. So the vector lands in the neighborhood of "baked recipes that involve garlic" — exactly the wrong place.

The intuition "it should know this is negation and check if candidates fit" is wrong about HOW bi-encoders work. The bi-encoder never sees the documents while embedding the query. It just produces a vector. There's no reasoning step. Whether the vector lands well is purely a function of training.

**Why training fails to teach negation:**

Embedding models train via contrastive learning — pairs of similar/dissimilar texts. The model learns "these are paraphrases → make their vectors close" and "these are unrelated → push them apart."

The gap: training data rarely contains pairs like:
- "I love cats" / "I do not love cats" → labeled as DISSIMILAR

If the model never sees those, it never learns that "NOT" should flip the vector. Without that signal in training, "NOT" gets treated like a stopword.

**Failure is structural:** a single vector cannot carry strong negation signal unless training explicitly taught the model to put it there. And training rarely does.

**Full hierarchy on negation:**

| Model type | Can it represent negation? | Does training teach it well? | Result |
|---|---|---|---|
| Bi-encoder (dense) | Barely — one vector, "NOT" is 1/N tokens | No (rare in training) | Fails badly |
| Cross-encoder (reranker) | Yes — sees query + doc jointly via attention | Mostly no (still rare) | Fails sometimes |
| LLM reranker | Yes — attention + reasoning | Yes (instruction-tuned for logic) | Handles well |

- **Bi-encoder** = mechanically constrained (single vector dilutes NOT) + training-deprived.
- **Cross-encoder** = architecturally capable of reading NOT alongside the doc, but under-trained on polarity. This is why lesson 6's Jina reranker still failed Q4.
- **LLM reranker** = can actually reason "query says NOT garlic, doc has garlic, this fails." That's reasoning, not pattern matching.

**How HyDE sidesteps it:**

HyDE doesn't fix the bi-encoder. It dodges the problem by translating the query into the answer's language first.

```
Query: "which baked recipe does NOT use any garlic"
LLM hypothetical answer:
  "Chocolate chip cookies are baked goods that contain flour, 
   butter, sugar, vanilla, eggs, and chocolate chips. 
   They do not contain garlic..."
```

Now you embed the hypothetical answer instead. It mentions cookies, flour, butter, chocolate — lands near the actual cookies recipe. The "NOT" still doesn't matter much in the embedding, but it doesn't NEED to — the positive description of cookies does the work.

You **launder a negation question through the LLM's reasoning into a positive description** that bi-encoders can handle. This is why HyDE rescued Q4 from MRR=0.25 to MRR=1.00 in the eval. Not by fixing the bi-encoder, but by giving it a query it CAN handle.

**Memory hook:** "bi-encoders can't handle negation because one vector can't carry it. HyDE rewrites the question as a positive description so negation never matters."

### Q6 — In multi-query and decomposition, we call `reciprocal_rank_fusion` on N sub-query results. Is this the same RRF as lesson 5 (dense + BM25)?

**Yes — math is identical, source of the lists is different.** RRF doesn't care where the ranked lists come from.

The two uses:

| Use | What gets fused | Same query? |
|---|---|---|
| **Lesson 5** | dense list + BM25 list | Yes — same query, different *retrievers* |
| **Lesson 7** | N ranked lists, one per sub-query | No — same retriever, different *queries* |

Same `reciprocal_rank_fusion(ranked_lists)` code, different inputs. The function signature literally doesn't ask what each list represents.

**The math is unchanged:**

```
score(chunk) = sum over all lists L: 1 / (k + rank_in_L)
```

Worked example with 3 sub-queries (k=20):

```
Sub-query 1: [A=rank1, B=rank2, C=rank3]
Sub-query 2: [B=rank1, A=rank2, D=rank3]
Sub-query 3: [A=rank1, C=rank2, B=rank3]

A appears in all 3: 1/21 + 1/22 + 1/21 = 0.139
B appears in all 3: 1/22 + 1/21 + 1/23 = 0.136
C appears in 2:     1/23 + 1/22 = 0.089
D appears in 1:     1/23 = 0.043

Final ranking: A > B > C > D
```

Chunks appearing in MORE lists at HIGHER ranks get boosted. Same rule as lesson 5.

**Subtle flavor difference between the two lesson-7 uses:**

- **Multi-query RRF = consensus fusion.** All paraphrases ask the same question. A chunk appearing in all 3 paraphrasings = strong agreement signal. Similar to lesson 5's hybrid use (dense + BM25 agreeing).

- **Decomposition RRF = coverage fusion.** Sub-questions are about *different things*. Each sub-question contributes its top results, RRF gives each one a fair share. Consensus boosting is less common because the right per-item answer typically appears in only ONE sub-query's results.

So:
- Multi-query: RRF rewards agreement.
- Decomposition: RRF distributes coverage.
- Math is identical; semantic role differs.

**Why no tuning needed (same property as lesson 5):** RRF only looks at ranks, not scores. It doesn't care if one sub-query's #1 had cosine 0.81 and another's had cosine 0.62. k=20 (or 60) absorbs scale differences. This generalizes to N retrievers, N queries, N parameter settings, N anything — RRF is a generic rank-fusion primitive.

**Mental model:** RRF takes any N ranked lists over the same item universe and produces one ranking. The N can be retrievers, queries, parameter settings, users — RRF doesn't care.

### Q7 — What does "puts rewrites on the critical path" mean? Is it the rewrite strategies (HyDE/multi-query/decomp)?

**No — "critical path" isn't the rewrite strategies. It's a separate latency concept.**

**Critical path** = the sequence of operations a request MUST go through to return a response, in order, each step blocking on the previous. In a RAG pipeline serving a user, the critical path is everything between "user clicks send" and "user sees an answer." Anything ON the critical path adds to user-perceived latency. Anything OFF it can run async, in background, or be skipped.

Project-management term originally (1950s, the path through a project that determines minimum total duration), borrowed into software.

**Applied to the HyDE-on-fallback pattern:**

"Puts rewrites on the critical path" = makes the LLM rewrite step part of every-query response time. Every user waits for the LLM to generate a HyDE answer / paraphrases / sub-questions before retrieval even starts.

"Only when the cheap retriever's confidence is low" = don't make EVERY query pay the wait. Try the cheap pipeline first (passthrough hybrid, ~600ms). Look at confidence. If high → return result, skip rewrite, user sees ~600ms. If low → fall back to HyDE/multi-query/decomp, pay the extra ~1200-2800ms only on hard cases.

**How "confidence" is measured (the gating signal):**

- **Top-1 absolute score.** If top retrieved chunk has cosine ≥ 0.85, probably right. Below that, fall back.
- **Top-1 vs top-2 gap.** If #1 is 0.82 and #2 is 0.81, retriever isn't confident — multiple candidates look equally plausible. If #1 is 0.82 and #2 is 0.55, very confident in #1.

The gap signal usually beats the absolute signal because it's robust to per-query score-scale variation.

**The clarification:** all 4 strategies (passthrough, HyDE, multi-query, decomposition) sit on the critical path when they run. HyDE-on-fallback is a *runtime decision* about WHICH strategy runs for any given query — try cheap first, gate expensive ones behind a confidence check.

**Production payoff:**

If 80% of queries are confidently handled by passthrough hybrid (~600ms) and only 20% need HyDE (~1200ms), average latency is:
```
0.8 × 600 + 0.2 × 1200 = 720ms
```
Versus running HyDE on every query: 1200ms flat. Almost half the average latency, same MRR on the hard queries. This is the production payoff of conditional rewriting — the router-with-fallback pattern.

**Memory hook:** "critical path = what the user waits for. Rewrites on critical path = every user pays the LLM latency. Cheap-first-with-fallback = only hard queries pay."

---

### Q8 — Walkthrough: how the self-query pipeline was implemented (production playbook)

Implementation flows in 8 pieces. Each one tied to a *why* you'll need on every future self-query layer.

**1. System prompt — the heart.** Five sections in order:
- **Schema with allowed values** (5 categories, 4 tiers, 3 statuses, date as int YYYYMMDD). Without this LLM may emit `tier="silver"` or `category="support"` (don't exist).
- **Chroma operator surface** ($eq/$ne/$gte/$lte/$in/$and only). LLM knows Mongo/Elastic operators and would gladly emit $regex/$exists.
- **Common-mistake rule** — explicit DO/DON'T for same-key trap.
- **Date phrase table** — every relative date phrase ("last quarter", "since April") mapped to int YYYYMMDD relative to today (2026-04-26 hard-coded). Without this LLM does training-data date arithmetic — unreliable.
- **JSON output schema** — 3 keys exact: where_filter, semantic_query, reasoning.

**2. `_call_llm` — three production touches:**
- `temperature=0.0` for determinism (same query → same filter)
- `response_format={"type": "json_object"}` to avoid markdown-fence stripping
- 429 retry with exponential backoff (2s → 5s → 12s) — Groq has per-minute rate limits

**3. `_parse_or_none` + retry-once in `extract_filter`.** Even at temp=0, LLMs occasionally emit malformed output. Try parse; on failure retry exactly once; on second failure fall back to passthrough result (no filter, original query). Pipeline never crashes. Why exactly one retry: at temp=0 the second attempt gives same answer — more retries waste latency.

**4. `_normalize_filter` — defense-in-depth.** Most important production lesson. Two LLM compliance failures discovered in this lesson alone:

**Failure mode A** — multi-key flat dict (discovered during eval Q10):
```
LLM emitted (Chroma rejects):  {"category": {"$eq": "billing"}, "status": {"$eq": "open"}}
Chroma needs:                  {"$and": [{"category": ...}, {"status": ...}]}
```

**Failure mode B** — single-clause $and (discovered during CLI testing):
```
LLM emitted (Chroma rejects):  {"$and": [{"date": {"$gte": 20260326}}]}
Chroma needs:                  {"date": {"$gte": 20260326}}    (just unwrap; $and requires >=2 clauses)
```

`_normalize_filter` handles both: wraps multi-key flat dicts into $and AND unwraps single-clause $and/$or back to bare clauses (recursive). **Each new LLM failure mode discovered in production gets a small piece of code in the normalizer.** Over months this grows into a validation layer just as important as the prompt itself.

The full pattern is FIVE LAYERS, each catching a different category of weirdness:
**prompt → structured output → parser → normalizer → abstention**

Treat LLM output as untrusted input from a third party. Prompt rules are guidance; runtime validation/repair is necessary.

**5. `_ensure_loaded` — module-level cache.** Bootstrap (Chroma + BM25 + id_index) takes ~1-2s. Without caching every call pays it. Module-level dict = simplest Python singleton. First call populates, rest early-return.

**6. `_run_filtered_pipeline` — abstention pre-check.**
```python
if where:
    got = collection.get(where=where, include=[])
    if not got["ids"]:
        return []
```
`get(where=, include=[])` walks metadata only — no embeddings, no distance compute (~1ms). Hybrid+rerank costs 500-1000ms. Two reasons to do this:
- **Performance**: skip 500ms when filter eliminates all candidates
- **Semantics**: returning [] (with filter preserved in result) means "filter over-constrained" — different debug signal from "no semantic match"

**7. `search_with_self_query` — orchestrator.** Four lines:
```python
result = extract_filter(query)
semantic = (result.semantic_query or "").strip() or query
chunks = _run_filtered_pipeline(semantic, top_k, where=result.where_filter)
return chunks, result
```
**Non-obvious bit**: `(... or "").strip() or query`. If LLM strips so aggressively that semantic_query is empty (e.g., "feature requests from free tier" → ""), passing empty string to embedding API crashes. Fall back to original; filter does the heavy lifting anyway.

**8. `eval.py` — comparison harness.** Side-by-side baseline (hybrid+rerank, no filter) vs self-query on 25 queries. Reports recall@5, MRR, filter_match (set-comparison of `(field, op, value)` tuples to handle $and-clause-order permutation), abstention check. PASS/FAIL against three spec targets.

---

**THE PRODUCTION SELF-QUERY PLAYBOOK (memorize this 6-step shape):**

1. **Schema-rich system prompt** with allowed values + operator surface + date phrase table
2. **Structured-output mode** (JSON or function calls) — parsing never depends on regex
3. **Parse-or-fallback with one retry** — bad LLM output never crashes the pipeline
4. **Filter normalization** — defense-in-depth, repair common LLM violations of DB syntax
5. **Cheap abstention pre-check** — `get(where=, include=[])` or equivalent, skip expensive search when filter eliminates all candidates
6. **Empty-semantic-query fallback** — LLM stripping is greedy; safe-fall back to original query

**Eval results: recall lift +0.425 vs +0.15 target, filter accuracy 80% vs 70% target, abstention works.** Defense-in-depth (`_normalize_filter`) was the load-bearing fix; without it the eval crashed on Q10 with multi-key flat dict.

---

### CQ1 — Strategy selection on novel queries (SaaS help docs corpus)

**(a)** `"How do I cancel my subscription?"` → **passthrough**. "Cancel"/"subscription" likely verbatim in docs. Hybrid handles it. ✅

**(b)** `"Compare the security features of the Pro and Enterprise plans"` → **decomposition**. Textbook comparison: split into per-plan sub-queries, each retrieves its own security-feature chunks, generator compares at LLM-time. ✅

**(c)** `"Why do users keep getting logged out unexpectedly after the latest mobile update?"` → **multi-query** (Salman's pick) is defensible, but **HyDE-with-grounding** could be stronger. Multi-query catches phrasing ambiguity ("session timeout", "iOS logout bug", "auto-logout v3.4.2"). HyDE could generate "Known issue: session refresh token fails in v3.4.2..." which embeds near the actual bug-fix doc. Both reasonable. ✅

**Bonus insight from Salman: HyDE's central limitation on internal corpora.** Pure HyDE relies on LLM world knowledge — fails on SaaS-specific stuff (product names, error codes, version numbers). Fix: inject internal context into the HyDE prompt via (a) domain description + few-shot examples (static), or (b) retrieval-augmented HyDE — fast cheap retrieval first, inject top-3 chunks into HyDE prompt as anchors (dynamic). Naked HyDE on private corpus = generic garbage; grounded HyDE works.

### CQ2 — Router miss diagnosis on `"what's the ERR-4021 troubleshooting workflow?"`

**Mechanical:** HyDE generates a hallucinated answer ("ERR-4021 is a network connectivity error...") that embeds nowhere near the actual ticket. Passthrough → hybrid → BM25 directly matches the literal token via the inverted index (lesson 5 callback).

**Rule to add to router prompt:** "If query contains exact identifier (error code, SKU, version number, all-caps token, or `[A-Z]+[-_]?\d+`), route to passthrough — BM25 will exact-match via inverted index, rewriting could lose the literal token." Generalizes to product SKUs, API endpoints, version strings, ticket IDs, anything where the exact token IS the signal. ✅

### CQ3 — Latency budget (800ms p95, current 2650ms)

Three changes named, each paired with explicit cost (the trade-off discipline):

| Change | Cost |
|---|---|
| **Confidence-gated fallback** (HyDE-on-fallback) | Borderline-confident queries pass threshold but were hard — slip through without rewrite, miss recall lift |
| **Tiny router model** (Llama 8B or distilled SVM) | SVM closed-vocab → novel words become noise. Smaller LLM less accurate on edge cases |
| **Prompt caching** | Closest to free. Operational cost: cache invalidates on prompt change → prompt iteration slows |

Three more options not named: parallelize multi-query/decomp's N retrieval calls (cost: 3× vector DB load), async pre-retrieval concurrent with rewrite LLM (cost: wasted retrieval when rewrite needed), cache HyDE generations themselves (cost: stale on corpus updates).

**Calibration nudge:** when asked for trade-offs, default to "intervention + cost" pairs. Intervention alone is half the answer. ✅

### CQ4 — Cross-lesson on `"I want a project tracker instead of Jira"`

**Pipeline currently:** hybrid + cross-encoder rerank. **Fix:** prepend HyDE → `HyDE + hybrid + cross-encoder rerank`.

**Why rerank can't fix it — two reasons (Salman got reason 1, reason 2 is the extension):**

1. **GIGO** (lesson 6 callback) — reranker can only reorder what hybrid found. If alternative-tracker docs aren't in the candidate set, no rerank pass surfaces them.
2. **Cross-encoder polarity training gap** (Q5) — even if alt-tracker docs ARE candidates, cross-encoders themselves are under-trained on negation/exclusion. More rerank passes still wouldn't promote them.

**Why HyDE works:** rewrites `"instead of Jira"` → `"alternatives to Jira"` (positive description). Embeds near alternative-tools docs. Negation laundered through LLM into positive description so NEITHER bi-encoder NOR cross-encoder needs to handle polarity. Each subsystem does what it's good at. ✅

---


**Dense version (production-arc compressed):**

For a closed-class routing problem (small fixed set of strategy classes), TF-IDF + SVM hits ~93% accuracy at ~5ms per call. LLM routing is ~400ms even on Groq. RAGRouter-Bench was explicit that surface keyword patterns (TF-IDF) actually beat sentence-embedding features by ~3 macro-F1 points — routing intent IS lexical, semantic embedding adds noise.

**Why teams still ship LLM routing first:**

1. **Rules editable in plain English.** SVM rule change = label new examples + retrain + validate no regression on other 3 classes + redeploy pickle. LLM = edit one line of prompt, ship. For systems where query distribution drifts weekly, iteration speed beats latency cost.

2. **Cold start.** SVM needs hundreds of `(query, strategy)` labeled pairs. Day 1 you have zero. LLM routing works from rules-only — no training data needed.

3. **Zero new infra.** You're already calling Groq for the rewrites (HyDE, multi-query, decomposition). Adding routing through the same endpoint = no new dependency. SVM brings sklearn + pickled model + training pipeline + model registry — a lot of overhead for a small project.

**The production maturity arc (the hidden fourth reason)**

Most teams use the LLM router as a **bootstrap**, not the final answer:

| Phase | Strategy | Why |
|---|---|---|
| Day 1 | LLM router with English rules | Ship instantly, zero labels needed |
| Months 1-3 | Log every `(query, llm_chose, downstream_eval_score)` | Silently build labeled dataset |
| Month 4+ | Train TF-IDF + SVM on logged data; LLM becomes low-confidence fallback | Distill the oracle into a cheaper classifier |

So the LLM router and the SVM aren't competing — the LLM is the **scaffold** that bootstraps the SVM, and a clean fallback for ambiguous queries forever after. The pattern: use the slow oracle to label, then distill into the fast classifier. This is a production maturity progression, not an "LLM vs ML" decision.

**Watch for:** if your routing accuracy is plateauing on the LLM, that's the signal to start the distillation phase — you've collected enough logged labels to train something faster.


---

## End-of-Lesson Quizzes

### Quiz 1 — Strategy mechanics

A user query is `"compare the latency of our v3.4 release with v3.3"` and the corpus is 50,000 changelog/incident docs. Pick a strategy and explain in 3 sentences why the others would underperform.

**Answer:** Decomposition. Splits into "what's the latency of v3.4?" and "what's the latency of v3.3?", retrieves per-version chunks separately, and the generator does the comparison at LLM time with both per-version answers in context. Passthrough wouldn't compare across versions; HyDE would generate one hypothetical doc that probably mixes both versions; multi-query would just rephrase the comparison without splitting it.

### Quiz 2 — Bi-encoder failure mode (mechanical vs trained)

A bi-encoder fails on `"recipes that DON'T contain garlic"`. A cross-encoder ALSO fails on the same query. Which failure is mechanical (architecture-locked) and which is trained (data-fixable)? Why?

**Answer:** Bi-encoder failure is BOTH mechanical AND trained — the single vector dilutes "NOT" (1/N tokens) so even with better training the negation signal is structurally weak. Cross-encoder failure is purely TRAINED — the architecture CAN attend to "NOT" jointly with the doc (that's the bi/cross distinction), but training data rarely teaches polarity contrast pairs ("I love X" / "I don't love X" labeled DISSIMILAR), so the model treats "NOT" as a stopword. LLM rerankers handle negation because instruction-tuning explicitly teaches logic.

### Quiz 3 — RRF generalization

You're running multi-query expansion (3 paraphrases) AND each paraphrase runs a hybrid retrieval (dense + BM25 = 2 retrievers per paraphrase). How many ranked lists feed into the final RRF? Does the math change vs the lesson-5 hybrid use of RRF?

**Answer:** 6 ranked lists (3 paraphrases × 2 retrievers each). The math is **identical** to lesson 5's RRF — `score(chunk) = sum over all lists L: 1 / (k + rank_in_L)`. RRF doesn't care if lists come from different retrievers, different queries, different parameter settings, or any combination — it's a generic rank-fusion primitive that works on any N ranked lists over the same item universe. In practice the implementation usually does this in two layers: per-paraphrase hybrid (RRF over 2 retrievers) → multi-query fusion (RRF over 3 hybrid results). Mathematically equivalent to one big 6-list fusion.

### Quiz 4 — Self-query production gotcha

You ship a self-query layer to production. After 2 weeks, monitoring shows a 0.3% rate of Chroma `ValueError` exceptions on the `where` clause. The system prompt clearly forbids the patterns that trigger them. What should you build, and why is this an architectural pattern (not a bug)?

**Answer:** Build a `_normalize_filter` (defense-in-depth) that detects and repairs the violating shapes BEFORE passing to Chroma. Each new failure mode logged → adds a new repair rule to the normalizer over time. This is the **5-layer self-query playbook** (prompt → structured output → parser → normalizer → abstention) — prompt rules are guidance, runtime validation/repair is necessary because LLMs violate prompt rules ~5-20% of the time even with explicit instruction. The normalizer is just as important as the prompt itself; over months it grows into a validation layer that catches LLM compliance drift.

### Quiz 5 — Updated 2026 playbook

Lesson 6's playbook said: chunking → reranker → hybrid (in that tuning order). Lesson 7 inserts a new layer. Where does it go and why? What's the rule that hasn't changed across lessons 5/6/7?

**Answer:** New order: **chunking → query understanding → hybrid → rerank**. Query understanding goes BEFORE hybrid because reranking can only reorder what hybrid found; query understanding CHANGES what hybrid can find. Specifically: HyDE fixes negation that no reranker could fix, decomposition handles cross-cutting that pointwise rerankers structurally can't. The unchanged rule across all three lessons: **NEVER swap embeddings first**. Embeddings are the most expensive thing to rebuild and almost never the bottleneck — chunking, query understanding, hybrid retrieval, and reranking each have higher ROI per hour of engineering effort.
