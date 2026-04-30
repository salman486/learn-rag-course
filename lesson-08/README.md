# Lesson 8 — Advanced Chunking

Reference notes for the four chunking strategies — naive, contextual, parent-doc, and late chunking — and the production matrix that picks between them. This file is the distilled summary; the full tour lives in [`lesson.md`](./lesson.md), and the deep-dive Q&A lives in [`learnings.md`](./learnings.md).

---

## What this lesson teaches

Recursive chunking has a quiet failure mode: **a chunk by itself often does not say what it is *about*.** The topic word lives at the top of the document; later paragraphs reference it through pronouns ("this", "that method") and definite articles ("the reaction"). When you embed that later chunk you get a vector for *what it locally talks about* — not for the topic word the user will query with.

Three production-grade fixes ship today, plus the naive baseline:

1. **Naive** — recursive split, embed each piece. Baseline.
2. **Contextual retrieval** (Anthropic, Sept 2024) — an LLM writes a 50–100 token "where this chunk sits" blurb; prepend before embedding AND BM25.
3. **Parent-doc retrieval** — index small "child" chunks for matching, return larger "parent" chunks for the LLM at generation time.
4. **Late chunking** (Jina, 2024) — embed the whole document with long-context attention, mean-pool token vectors per chunk so each chunk vector already "knows" the rest.

The lesson builds all four side by side, runs the same queries against each, and shows that **the right answer depends on corpus shape** — not on which technique sounds fanciest.

> *"Chunking strategy is a function of corpus shape, not a fashion choice."*

**Gloss**

- **anaphora** — Greek for "carrying back." The linguistic phenomenon where a word ("this", "the") points back to something already named. *Here*: the failure mode where a chunk's meaning depends on a noun introduced in an earlier chunk.
- **antecedent** — the thing a pronoun refers back to. The Maillard reaction is the antecedent; "this browning" is the anaphor.
- **ship (verb)** — release / deploy to real users. Not the boat.

---

## The four strategies

### 1. Naive — the baseline

Recursive splitter → embed each piece → store in Chroma. No LLM, no second collection, no special embedder flag.

**Mechanism.** A `RecursiveCharacterTextSplitter` cuts the document at paragraph / sentence boundaries with a target chunk size (~500 chars) and small overlap (~40 chars). Each chunk goes through Jina v3 in isolation; the resulting vector represents only what is inside that chunk's tokens.

**When it wins.** Tiny self-contained chunks where each piece already names what it is about — FAQ Q&A pairs, support ticket bodies, product cards, recipe steps. The cost-benefit of upgrading kicks in only once your chunks genuinely lose information at chunk boundaries.

**The crucial property.** Indexing is **idempotent** — `if collection.count() > 0: return collection` guards re-runs. The eval relies on this: it builds all four indexes once at startup, then runs queries.

> *"Idempotent means produces the right state when re-run, not skips work when re-run."*

### 2. Contextual retrieval — LLM blurb prepended

For every chunk, hand the LLM the whole document plus the chunk; the model returns a 50–100 token blurb describing where the chunk sits ("This paragraph is from the section 'When the chemistry kicks in' of an article about the Maillard reaction; it explains why a wet steak refuses to brown."). Prepend the blurb to the chunk before embedding AND before BM25 indexing.

**Why both indexes win at once.** The blurb supplies the topic anchor in the form each retriever consumes:
- **Dense:** the chunk's vector now has the topic word *Maillard* and section heading *"When the chemistry kicks in"* mixed into its mean-pooled representation. Anaphora-heavy chunks no longer drift unmoored.
- **BM25:** the prepended text contains the topic words the query usually mentions. Keyword-overlap goes up; IDF-weighted score rewards the chunk for keyword presence the body would have lacked.

**Why "succinct"?** Long blurbs dilute the original chunk's signal — they mathematically average with the chunk vector and dominate it. Anthropic's research found 50–100 tokens is the sweet spot.

**Production caveat — homogenization.** When two documents share metadata (same product, same tier, same status) but differ in body, contextual blurbs collapse to nearly the same text on both — making them MORE similar in vector space than they should be. The differentiator gets diluted. See [user-1 Q21](#what-worked--what-surprised-me).

**Gloss**

- **succinct** — briefly and clearly expressed; concise. From Latin *succingere*, "to gird up." *Here*: the blurb has to be short on purpose.
- **dilute** — to weaken by adding something else. *Here*: a long context blurb mathematically averages with the chunk vector — the original meaning gets drowned out.
- **homogenize** — to make uniform in composition, like homogenizing milk. *Here*: contextual blurbs can make two semantically-different items look more uniform in vector space, erasing within-bucket distinctions.

### 3. Parent-doc retrieval — search small, return big

Different failure mode, different fix. Contextual assumes the chunk is the right size and just lacks context. Parent-doc assumes the opposite: **the chunk we embed is too small to give the LLM enough to answer with, but making it bigger ruins retrieval precision.**

**Mechanism — two sizes.** Small "child" chunks (~300 chars) for the dense index — these match queries precisely because they are tightly scoped. Larger "parent" chunks (~1500 chars) for the LLM at generation time — these surround the child with enough context to actually answer.

```
chroma_data_parent/
├── parent_children   ← small, embedded, BM25-indexed, what we SEARCH
└── parent_parents    ← large, placeholder embedding, what we RETURN
```

Every child carries `parent_chunk_id` in metadata. ID schema: `<doc_id>::P<idx>::C<idx>` — three parts, you can read any child ID and know its parent.

**Hydration at query time.** Embed query, search children (over-fetch top_k × 4 because one parent can swallow many of its children), dedup by `parent_chunk_id`, return parents. Scoring choice: `max(child_scores)` per parent — the cleanest signal is "did at least one child match strongly?"

**When it wins.** Hierarchical text where the answer is in one sentence but you need the surrounding clause to interpret it. Legal contracts ("the foregoing definitions"), technical specs ("see step 4 above"), books with chapter/section structure where the parent boundary maps to a real semantic unit.

**Gloss**

- **hydrate** — literally "to add water to," like rehydrating dried fruit. In software, filling in details that were stored as a thin reference. *Here*: search returns child IDs; we look up the parent text from those IDs.
- **tile (verb)** — to cover a surface with non-overlapping pieces. *Here*: parents tile the document end-to-end with no overlap; each piece of the doc lives in exactly one parent.
- **swallow (idiomatic)** — to take in completely. *Here*: a parent "swallows many children" = many child chunks belong to the same parent.

### 4. Late chunking — contextualize inside the embedder

Different angle entirely. Contextual retrieval pays an LLM. Parent-doc indexes twice. Late chunking does neither — it **pushes the contextualization down into the embedder itself.**

**Mental model.** A normal embedder reads a chunk's tokens, produces one vector per token, mean-pools them into one chunk vector. The token vectors only "see" their fellow tokens in the same chunk. Anything in the rest of the document is invisible.

Long-context embedders like Jina v3 (8K token window) can read multiple chunks at once. Late chunking exploits this: feed the chunks all together, run the long-context attention pass, **then** mean-pool per chunk. Each chunk's output vector knows about every other chunk it was sent with.

```
naive:  split → [chunk boundary applied] → embed each separately → done
late:   split → embed ALL together with full attention → [chunk boundary applied] → mean-pool per chunk
```

The chunk boundary applies *early* in naive, *late* in late chunking — that's the name. Same chunks, same final number of vectors, richer per-vector context.

**API surface.** One extra parameter — `late_chunking=true` on Jina v3's embeddings endpoint. Pass your own pre-split chunks; Jina embeds them with full-input attention and returns one vector per chunk in the same order.

**The bound.** Jina v3 maxes at 8K tokens. Documents over that limit get split into 8K-token windows and late-chunked within each window — chunks across window boundaries do not see each other. Mitigation: overlapping windows (sliding-window late chunking). See [Q4 in learnings.md](./learnings.md) for the mechanism.

**Production caveat — single-topic regression.** Late chunking pulls every chunk's vector toward the document's overall theme. On short single-topic docs (recipes, FAQ items), this *muddies* per-chunk specificity rather than helping. Within-doc discrimination drops.

**Gloss**

- **mean-pool** — to average together; "pool" being a body of values you are combining. *Here*: averaging per-token vectors into one chunk-level vector.
- **attention (transformer-jargon)** — the mechanism inside a transformer that lets each token "look at" every other token in the input.
- **push down (idiomatic)** — move responsibility to a lower layer. *Here*: solving anaphora inside the embedder (low in the stack) instead of with an LLM call (high in the stack).

---

## Production matrix — which strategy fits which corpus shape

The shape of your corpus, not your gut feeling, picks the chunking strategy.

| corpus shape | first thing to try |
|---|---|
| dense reference docs, anaphora everywhere, you have an LLM budget | **contextual** |
| hierarchical text — legal, technical specs, books with chapters/sections | **parent-doc** |
| small-medium docs that fit 8K tokens; cross-paragraph dependencies dominate; technical/legal where context-loss is fatal | **late** |
| tiny self-contained chunks (FAQ items, support tickets, product cards), simple corpora, prototypes | **naive (don't over-engineer)** |

The meta-rule: **measure first, upgrade chunking second.** Build the eval before you switch strategies. If the failure modes you see are not anaphora or context-loss, contextual / parent / late will not fix them — they will just add cost and latency to a problem they were not designed for.

This nests inside the broader 2026 RAG playbook from lesson 7: **chunking → query understanding → hybrid → rerank, in that order.** Within "chunking" there is no single right answer — there are four strategies and a corpus-shape decision tree.

**Gloss**

- **unmoored** — a moored boat is one tied to a dock; an unmoored boat has come loose and drifts. *Here*: a chunk "unmoored from its topic" has no anchor word identifying what it is about.
- **fatal (idiomatic)** — deadly; causing complete failure. *Here*: "context-loss is fatal" = if a legal/medical answer comes back without surrounding context, it can be dangerously wrong.

---

## Eval findings — what we measured

Two projects, two corpus shapes, two opposite results. That's the lesson.

### agent-1 — cooking recipes + technique articles

Two eval sets, four strategies. Nine docs total: 5 recipe markdowns + 4 cooking-technique articles (Maillard reaction, emulsification, bechamel/roux, pasta water).

**Anaphora set (technique articles, 7 queries):**
```
strategy        doc_hit@5    MRR     chunk_hit@5    avg_lat_ms
naive           1.000        1.000   1.000          660
contextual      1.000        1.000   0.857          590
parent          1.000        1.000   1.000          595
late            1.000        0.893   1.000          580
```

`doc_hit@5` is **degenerate** — there are only 4 technique docs, top-5 trivially returns all of them. The metric cannot discriminate. This is the same shape as lesson-4's `recall@5=1.000` saturation. **Eval-design lesson: pick `k` smaller than your corpus size, or use chunk-level metrics.**

**Recipes set (lesson-7 hard set, 6 queries):**
```
strategy        doc_hit@5    MRR     chunk_hit@5    avg_lat_ms
naive           0.667        0.556   0.500          576
contextual      0.667        0.472   0.667          648
parent          0.833        0.483   0.833          692
late            0.333        0.208   0.500          509
```

Three completely different "winners" depending on metric. **There is no single best strategy on this corpus — there are trade-offs:**

- **Parent-doc wins doc_hit@5 (0.833)** — bigger parent chunks contain more keyword hits per candidate, multi-document comparison queries (*"which dish takes the longest start-to-finish?"*) resolve cleanly.
- **Naive wins MRR (0.556)** — on small, simple, self-contained corpora, fancy strategies do not pay for their overhead.
- **Late chunking REGRESSES BADLY** — MRR 0.208 vs naive 0.556, a 62% relative regression. Cross-chunk averaging on tightly-themed docs makes within-doc chunks more similar to each other → harder to discriminate on specific queries (*"how long to bake"* vs *"how long to rest before slicing"*).
- **Contextual is neutral-to-slightly-worse than naive** (0.472 vs 0.556 MRR). The blurb adds noise on a corpus where each chunk already contains the topic word.

Anthropic's blog reports 35% / 49% / 67% reduction in retrieval failure rate with contextual / +BM25 / +rerank, **on their corpus** (codebases, technical docs, Wikipedia). Our recipes corpus is different; we get a different shape.

> *"Eval falsifying a should-help intervention is the eval working correctly."*

### user-1 — support tickets, +50% failure-rate reduction

Same technique, completely different result. 35-ticket support corpus, contextual retrieval applied with one Groq call per ticket, blurb encoding `(product_area, customer_tier, resolution_status)`. 30-query eval set, hybrid+rerank baseline (lesson-6 stack).

| metric | baseline | contextual | Δ | relative |
|---|---|---|---|---|
| failure_rate (overall) | 0.067 | 0.033 | -0.034 | **-50%** |
| failure_rate (anaphora subset, n=7) | 0.286 | 0.143 | -0.143 | **-50%** |
| MRR overall | 0.894 | 0.917 | +0.023 | +2.6% |
| chunk_hit@5 | 0.933 | 0.967 | +0.034 | +3.7% |
| latency | 1399 ms | 1377 ms | -22 ms | within noise |
| total indexing cost | — | 9,225 tokens | — | $0.000473 |

**26 ties, 1 lift, 1 regression, 1 shared miss, 1 catastrophic rescue.** Strategy difference lives in 4 of 30 queries. **The 50% headline reduction comes almost entirely from one query (Q30).** On a small corpus where the baseline is strong, "moving the needle" looks like one rescued query plus one regression.

The four queries that actually mattered:

- **Q30 — full rescue (the mic-drop).** Query: *"PHOENIX-X1 hardware product issue affecting enterprise customers"*. Baseline: MISS (none of the top-5 contained the right ticket). Contextual: rank 1. The prepended blurb contained literally *"Phoenix handheld-scanner issue; enterprise-tier customer; open."* — both narrowing constraints (tier + hardware-implication) became matchable.
- **Q11 — small lift.** Rank 3 → rank 2. Blurb synonymized ATLAS-7700 → "Atlas" and pinned "webhook"; rerank still couldn't push past the genuine ambiguity (Slack integration also matched).
- **Q21 — regression (homogenization).** Two PHOENIX-X1 5.4 tickets. Body-text differentiator was upgrade-vs-Settings; after contextual, both blurbs collapsed to *"Phoenix [thing] issue; starter-tier customer; ..."* — near-identical signal. Rerank's tie-break got noisier; the wrong one won this time.
- **Q28 — shared miss.** Query asked for "billing issue" but the ground-truth ticket was in the *technical* category. No chunking strategy fixes a query whose framing is genuinely mismatched to the answer. **Lesson 7 / 9 territory** — query understanding or eval-design fix.

The full per-query analysis lives in [Q9 of learnings.md](./learnings.md). The headline punchline:

- **Anaphora-flagging in eval design is not the same as anaphora-dependent in practice.** 5 of 7 queries tagged `depends_on_context: true` were already handled by hybrid+rerank at the body level. Only Q30 was a true anaphora win — the corpus only had one real case.
- **Contextual is not free.** Trade clear wins on anaphora-bound queries (Q30) for soft losses on body-text-discriminated distractor pairs (Q21).

**Gloss**

- **degenerate (technical idiom)** — math/CS: a special case where the structure collapses. *Here*: a metric that becomes trivial because the test conditions can't exercise it (4 docs in top-5 always returns all 4).
- **regress (verb)** — to go backwards. *Here*: a strategy regresses a metric when its score is worse than baseline.
- **muddy (verb, idiomatic)** — to make unclear or impure. *Here*: late chunking "muddies per-chunk specificity" by averaging every chunk toward the document mean.
- **mic-drop (idiomatic)** — gesture of confidently dropping the microphone after a powerful statement. *Here*: Q30 going from MISS to rank 1 is the sentence that "drops the mic" on contextual retrieval.

---

## Key technical concepts

### Anaphora and antecedents

The chunk-meaning failure mode that contextual retrieval and late chunking are both designed to fix. A pronoun ("this", "that method") or definite article ("the reaction") refers back to a noun introduced earlier — but the chunk no longer contains that noun. Embedding that chunk produces a vector for what it locally talks about, not for the topic word the user will query with.

The Maillard worked example: paragraph 3 of `maillard-reaction.md` starts *"This is why a wet steak refuses to brown."* The word "Maillard" never appears in that chunk. A user query *"at what temperature does the Maillard reaction kick in?"* misses or buries the right chunk.

### Bidirectional vs autoregressive attention

Two flavors of transformer attention live in the RAG stack — and the distinction matters for which models go where.

- **Bidirectional (encoder transformers)** — every token attends to every other token, both directions. Models: Jina v3, OpenAI `text-embedding-3-*`, BERT, cross-encoder rerankers. Built for "understand this whole input" tasks: embeddings, classification, reranking.
- **Causal / autoregressive (decoder transformers)** — each token attends only to tokens BEFORE it (left to right, no peeking forward). Models: Llama, GPT, Claude. Built for "generate the next token" tasks. The "future is hidden" via a causal mask.

**Why this matters for late chunking.** Bidirectional attention is what lets cross-chunk attention pull *full document* context into every chunk vector. If Jina v3 were autoregressive, late chunking would only solve backward-anaphora, not forward-anaphora ("the technique we'll see below"). Real reason embedders are encoders.

**Quick heuristic.** Job is "produce a number / vector / score given an input" → encoder, bidirectional. Job is "given an input, produce a continuation" → decoder, autoregressive.

Full layered explanation in [Q5 of learnings.md](./learnings.md).

### Prompt caching cost math

The naive cost of contextual retrieval is brutal. For a 200-page book chunked into 8,000 chunks, you would send the entire book in 8,000 separate LLM calls. With a typical book at 100,000 tokens that is 800 million input tokens — at Claude Haiku's $0.80 per million, **$640 per book before you have written a single answer.**

Prompt caching is the **load-bearing trick.** Anthropic's API lets you mark the document portion as cached. The first call does a "cache write" at 1.25× input price. Every subsequent call within five minutes that uses the same cached prefix pays only **0.10× the input price** for the cached portion — a 90% discount.

```
cache-write the document once  : $0.80 × 1.25 = $1.00 / M tokens
8,000 chunk-specific calls     : $0.80 × 0.10 = $0.08 / M tokens (cached portion)
100K-token book contextualizes for ≈ $1, not $640.
```

That is the famous "$1 per million doc tokens" number from Anthropic's blog. Without prompt caching, contextual retrieval is too expensive to ship. **Prompt caching is the economic engine behind contextual retrieval.**

### Homogenization risk

Mechanism observed in user-1 Q21. When two documents share metadata but differ in body, contextual blurbs collapse to nearly the same text on both. Both become *"Phoenix [thing] issue; starter-tier customer; ..."*. The prepended portion contributes the same signal to dense + BM25 for both items; the differentiator (body-text difference) lives in a smaller fraction of each document — diluted relative to the shared blurb.

Cross-encoder rerank can still see the body, but its tie-break gets noisier because two candidates now look more alike at the document level. **Anywhere two items are semantically similar in metadata but differ in body, contextual blurbs make them MORE similar in vector space.**

Production diagnostic: instrument per-query MRR delta, not just aggregate. Q21-shape regressions are invisible in aggregate but real to users hitting them.

**Gloss**

- **load-bearing** — architectural term for a wall that holds up the floor above. *Here*: the trick that makes the whole technique economically viable.
- **prefix** — something added to the front. In LLM caching, the part of the prompt the cache stores: anything before the cache breakpoint, identical across calls.
- **causal mask (transformer jargon)** — triangular matrix used during training that zeros out attention scores from each token to its future neighbors, enforcing the left-to-right view.

---

## Cross-lesson connections

Lesson 8 sits inside the bigger RAG playbook. Five threads connect back:

1. **Eval design (lesson 4, 6).** `doc_hit@5` saturation on the 4-doc anaphora set is the same failure mode as lesson 4's `recall@5=1.000`. Pick `k` smaller than corpus size, or use chunk-level metrics. **If your eval cannot tell strategies apart, the eval needs more queries — not the strategies need more cleverness.**
2. **GIGO / honest measurement (lesson 6).** The recipes regression is what eval-falsifying-a-should-help-intervention looks like. Anthropic's 35-67% reduction is real on their corpus, not a universal claim. Same lesson-6 callback: *"Eval falsifying a should-help intervention is the eval working correctly."*
3. **Layer separation (lesson 7).** Q4 (negation polarity) and Q5 (cross-cutting comparison) of the recipes hard set fail uniformly across all four strategies — that's a query-layer problem (HyDE, decomposition), not a chunking-layer problem. **Chunking and query understanding solve different problems.** When eval shows uniform failure across chunking strategies on a query, you're looking at a different layer.
4. **2026 tuning playbook order.** Chunking → query understanding → hybrid → rerank, in that order. Q4 negation lives in layer 2; no amount of chunking sophistication will fix it.
5. **Bidirectional attention (this lesson, foundational).** The same property that makes embedders different from generators is what makes late chunking possible. Same property explains why bi-encoders cannot represent NOT — encoder vector compression has nowhere to put polarity. Connects retrieval, embedding, and reranking under one architectural fact.

---

## The production takeaways to internalize

1. **Strategy choice is corpus-shape-dependent. No strategy dominates.** Same technique, different corpus shape, different ROI. Recipes regression and support-tickets +50% are the same lesson on opposite sides.

2. **Measure before flipping any flag.** Especially `late_chunking=true` — it can regress badly on short single-topic docs. The user-1 deploy decision framework: sample 50 random chunks; count how many you can identify the topic of in isolation. >90% → contextual won't pay back its cost. <60% → contextual will measurably help.

3. **Prompt caching is what makes contextual retrieval shippable.** Without it, 200-page books cost $640 to contextualize. With it, ~$1. The 90% cache-read discount is the economic engine.

4. **Contextual is not free — homogenization is real.** Trade Q30-shape wins (anaphora-bound queries) for Q21-shape losses (body-text-discriminated distractor pairs). Instrument per-query MRR delta, not just aggregate.

5. **Parent-doc is the most under-rated of the three.** Best chunk_hit@5 on multi-doc questions, pairs naturally with top-k generation architectures (where you feed the whole top-5 to the LLM anyway). MRR matters more for top-1 architectures; chunk_hit / doc_hit matter more for top-k feeds.

6. **Naive baseline is harder to beat than people admit on small simple corpora.** Sometimes the right answer is "ship naive, move up the playbook stack."

> *"Chunking strategy is a function of corpus shape, not a fashion choice."*

---

## What worked / what surprised me

- **Recipes regression on contextual.** Naive MRR 0.556, contextual 0.472. Anthropic's blog suggests contextual "should help"; on this corpus it didn't, because chunks already contained their topic word. The eval falsified the should-help intervention. That's the eval working.
- **Late chunking regression — 62% relative.** The biggest surprise. Late chunking pulls every chunk's vector toward the document mean; on tightly-themed single-topic docs, that hurts within-doc discrimination far more than it helps cross-chunk anaphora. **Late chunking is not a free upgrade.**
- **The Q30 mic-drop on user-1.** A query that was a complete MISS on baseline becomes rank 1 with contextual. The prepended blurb literally contained the two narrowing constraints the query depended on (tier + product). This is the textbook win Anthropic's blog describes — and it shows up exactly once on a 30-query eval.
- **Q21 homogenization.** Two PHOENIX-X1 5.4 tickets get blurbs that collapse to nearly the same shape. The differentiator (upgrade-vs-Settings) lives only in the body; rerank's tie-break gets noisier and the wrong one wins. **Same mechanism as agent-1 Q3** — contextual blurbs introduce competing matches when the differentiator lives in the body.
- **Doc-level prepending as a cheap alternative.** The Q1 thread in learnings.md: instead of one LLM call per chunk, make one call per document and prepend that single doc-level summary to every chunk. Strictly weaker than per-chunk, but ~10× cheaper and competitive when (a) you can't use prompt caching, or (b) docs are short and single-topic (FAQ items, support tickets — the doc-level summary IS the chunk's context).
- **doc_hit@5 saturation on a 4-doc set.** Same shape as lesson-4's `recall@5=1.000`. The metric is degenerate when k ≥ corpus size. Eval design lesson, not a chunking lesson.
- **Anaphora-flagging by inspection vs in practice.** I tagged 7 user-1 queries `depends_on_context: true`; only 1 actually was. Hybrid+rerank handled the other 6 at the body level. **Eval flags need empirical verification.**

---

## Glossary (consolidated)

- **anaphora** — Greek "carrying back." A word that points back to something already named — pronouns ("it"), demonstratives ("this", "that"), definite articles ("the reaction"). The failure mode where a chunk's meaning depends on a noun in an earlier chunk.
- **antecedent** — the thing a pronoun refers back to.
- **attention (transformer-jargon)** — the mechanism inside a transformer that lets each token "look at" every other token in the input.
- **autoregressive** — literally "self-regressive": predicting the next value from your own past values. *Here*: a model that generates token N from tokens 0..N-1.
- **band-aid (idiomatic)** — a quick patch over a deeper problem.
- **baseline** — the reference point — what every intervention is measured against.
- **bidirectional** — moving in two directions. *Here*: attention where every token can attend to tokens both before AND after.
- **bite (verb, idiomatic)** — to come into effect with consequences. *Here*: a failure mode that "bites" actually causes measurable damage.
- **bottleneck** — the slowest stage of a pipeline; the rate-limiting factor.
- **bound (verb, idiomatic)** — to be limited by. *Here*: late chunking is "bounded by" the embedder's context window.
- **causal mask (transformer jargon)** — triangular matrix that zeros out attention to future tokens.
- **cluster (verb)** — things gathered close together. *Here*: chunks "cluster tightly" when their embeddings are close.
- **coexist** — to exist together. *Here*: all four indexes can be on disk simultaneously.
- **decision tree** — a flowchart-style decision aid. *Here*: corpus-shape decision tree picks the strategy.
- **dedup** — to remove duplicates.
- **degenerate (technical idiom)** — math/CS: a special case where the structure collapses. *Here*: a metric that becomes trivial because conditions can't exercise it.
- **demonstrative** — grammatical name for "this/that/these/those."
- **dilute** — to weaken by adding something else.
- **discriminate (verb, technical)** — in ML, just "tell apart." Not the loaded everyday sense.
- **dispatch** — literally "to send off." *Here*: a function that picks which strategy to run based on a string argument.
- **diverse** — varied; covering different things.
- **drift (verb, idiomatic)** — to gradually move away from where you started. *Here*: a smarter strategy "drifting" the answer backwards.
- **economic engine** — the underlying driver of cost economics. *Here*: prompt caching is what makes contextual retrieval economically viable.
- **fan out (idiomatic)** — to spread out from a central point. *Here*: parallelizing one job into many concurrent worker threads.
- **fashion choice (idiomatic)** — picked for style or trend rather than fit-for-purpose.
- **fatal (idiomatic)** — deadly; causing complete failure.
- **fingerprint (idiomatic)** — a unique pattern identifying one specific thing. *Here*: 40 chars of chunk text used to find the chunk back in the source.
- **floor up (idiomatic)** — one level higher in the abstraction stack.
- **glue (idiomatic, programming)** — the small bits of text/code connecting bigger pieces.
- **gut feeling** — intuition without conscious reasoning.
- **harness** — the supporting code that sets up and runs your tests.
- **homogenize** — to make uniform in composition. *Here*: contextual blurbs making semantically-different items look more uniform in vector space.
- **hydrate** — to add detail to a thin reference. *Here*: search returns child IDs; we look up parent text from those IDs.
- **idempotent** — Latin "same power." `f(f(x)) = f(x)`. Re-running produces the same state.
- **load-bearing** — architectural term for a wall that holds the floor up. *Here*: the trick the technique can't function without.
- **mean-pool** — to average together; arithmetic mean of per-token vectors.
- **mic-drop (idiomatic)** — confidently dropping the mic after a powerful statement.
- **misdirection** — directing attention toward the wrong thing on purpose.
- **mitigation** — engineering technique that reduces a known failure mode without eliminating it.
- **muddy (verb, idiomatic)** — to make unclear by mixing.
- **negation polarity** — the linguistic property of asserting (positive) vs negating (negative). Bi-encoders are notoriously bad at distinguishing.
- **on purpose (idiomatic)** — deliberately, by design.
- **pin (verb, idiomatic)** — to fix firmly in place.
- **placeholder** — something put in temporarily to hold a spot.
- **preamble** — introduction or preface; the unwanted polite stuff at the start of an LLM response.
- **prefix** — something added to the front. In LLM caching, what the cache stores.
- **primitive (jargon)** — a basic building block — fundamental, not crude.
- **probe (idiomatic)** — a slim instrument used to investigate something hard to reach. *Here*: 40-char text fingerprint for finding chunks in source.
- **push down (idiomatic)** — move responsibility to a lower layer.
- **regime** — system of rule; operating mode. *Here*: an "attention regime."
- **regress (verb)** — to go backwards. *Here*: a strategy regresses a metric when its score is worse than baseline.
- **scope / scoped** — the area within view. *Here*: a tightly scoped chunk talks about exactly one specific thing.
- **scorecard (idiomatic)** — compact summary of measured outcomes.
- **self-contained** — standing on its own without external support.
- **slice (verb, idiomatic)** — to filter a dataset down to a subset by some attribute.
- **stitch (verb, idiomatic)** — to join pieces together. *Here*: stitching multiple late-chunked windows.
- **strictly weaker (idiomatic)** — math/CS: always at most as good, never better.
- **succinct** — briefly and clearly expressed; concise.
- **swallow (idiomatic)** — to take in completely. *Here*: a parent "swallowing many children."
- **throughput** — the rate at which something passes through a system.
- **tie-break (idiomatic)** — the rule used to settle a tie.
- **tile (verb)** — to cover a surface with non-overlapping pieces.
- **unmoored** — drifting; come loose from its anchor.
- **wash (idiomatic)** — a tie; no winner, no loser.
- **window (technical idiom)** — the maximum input a model can process at once.

---

## What's next — lesson 9

We have built every retrieval and chunking primitive in the playbook. Lesson 9 is about **how to know any of it works.**

- **Eval-driven development with RAGAS** — production-grade eval framework. Faithfulness, answer relevance, context precision/recall.
- **Listwise LLM reranking** — instead of cross-encoder rerank scoring each candidate independently, hand the LLM the full list and let it reorder. Slower, more expensive, sometimes much better.

The arc: lessons 4–7 built primitives. Lesson 8 added the corpus-shape decision tree for chunking. Lesson 9 closes the loop by teaching you the eval methodology that lets you decide — for *your* corpus — which primitive earns its cost.
