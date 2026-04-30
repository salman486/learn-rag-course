# Lesson 7 — Query Understanding — fixing what reranking couldn't
_Verbatim copy of the Diffity tour for offline review. Tour ID: `dda9e552-4b6a-4875-8795-27e31d14f920`._

## Intro

**The query embedding was the bug all along.**

Lesson 6 added a Jina cross-encoder reranker on top of hybrid retrieval and the hard eval set FAILED the +0.15 lift target — rerank MRR=0.611 vs hybrid=0.708. Two queries got brutally worse:

- **Q4 negation**: `which baked recipe does NOT use any garlic at all?` — passthrough returns caesar-salad (the garlic-anchovy dressing), and rerank can't recover because the cookies recipe never made it into the top-15 candidates.
- **Q5 cross-cutting**: `which recipe has the longest single hands-off cooking step?` — needs per-recipe answers to compare. One vector can't represent "miso-ramen broth simmer = 1 hour AND lasagna bake = 30 min AND tikka simmer = 20 min". The single embedding is one point in semantic space — there's nothing to compare with.

These aren't reranker failures. **The reranker only sees what retrieval found.** If retrieval missed the right doc, no amount of cross-encoder cleverness pulls it back in.

Lesson 7's fix is upstream: transform the QUERY before retrieval. Four strategies, one router that picks among them.

**What to expect:**

1. The four strategies as code shapes (the dataclass, the function signatures).
2. Each strategy in depth — why it works, when it fails.
3. The orchestrator that maps each strategy onto the right retrieval fan-out.
4. The LLM router (adaptive RAG in 50 lines).
5. The recovery table — Q4 negation MRR 0.25 -> 1.00 with HyDE.
6. Latency reality check.
7. The updated playbook order: chunking -> query understanding -> hybrid -> rerank.

**Gloss**

- **fan-out** — literally one thing branching into many (think a hand-held fan opening from one rivet to many ribs). *Here*: one user query becoming N retrieval calls (one per sub-query).
- **playbook** — a coach's collection of plays for different game situations. *Here*: a sequence of tuning interventions you try in a known order.
- **upstream** — earlier in a flow (the river-source side). *Here*: an earlier stage of the RAG pipeline (query layer is upstream of retrieval, which is upstream of rerank).
- **lift** — a measurable improvement from baseline. *Here*: the absolute MRR delta you needed to justify shipping rerank.

## 1. the strategy contract

_Code reference: `lesson-07/agent-1/query_understanding.py` lines 30–40._

**The four strategies, as a shape.**

Every rewrite returns a `RewriteResult`. That's the only contract. The orchestrator inspects three fields to decide what to do next:

- `sub_queries: list[str]` — what to actually retrieve with. Length 1 for passthrough/HyDE, length N for multi_query/decomposition.
- `use_embedding: list[float] | None` — only HyDE sets this. It's the embedding of a hypothetical answer paragraph; the dense retriever uses it directly so we skip re-embedding the original query.
- `extra: dict` — strategy-specific scratchpad. HyDE stashes the hypothetical doc here so the CLI and eval can show it.

`reasoning` and `elapsed_ms` are for telemetry — what the LLM thought it was doing, and how long it took. The eval reads those into `eval_output.json` so you can audit any single query end to end.

`VALID_STRATEGIES = ("passthrough", "hyde", "multi_query", "decomposition")` is the closed set. The router returns one of those four (or falls back to passthrough on parse failure). One contract, four implementations, one orchestrator that fans them out.

**Gloss**

- **scratchpad** — a small piece of paper for working notes you don't keep. *Here*: a free-form dict for fields only one strategy needs, kept off the main interface so the dataclass stays clean.
- **fall back** — to retreat to a safer position when the primary plan fails. *Here*: when the LLM returns garbage instead of one of the four strategy names, the router returns `"passthrough"` so the caller keeps working instead of crashing.

## 2. passthrough — the baseline

_Code reference: `lesson-07/agent-1/query_understanding.py` lines 68–76._

**Strategy 1 — passthrough. The query is already perfect.**

Why is "do nothing" a strategy at all? Because rewriting can only HURT a query that's already well-formed. A query like "how long do I bake the lasagna at 375 degrees" has "bake", "lasagna", and "375" — all of which appear verbatim in the recipe. BM25 nails this on lexical overlap; dense embeddings nail it on semantic similarity. Both retrievers point at the same chunk. RRF fuses them with high agreement.

Now imagine HyDE on that query. The LLM generates a paragraph: "To bake the lasagna, preheat the oven to 375°F. Place the assembled dish on the middle rack and bake until the cheese is golden and bubbling, about 45 minutes...". That paragraph is plausible — but it might add words that don't appear in your recipe ("middle rack", "cheese is bubbling"). Now your dense retrieval is anchored on a slightly drifted vector. You traded perfect anchoring for a chance at lexical noise.

Same for multi-query: paraphrasing "how long do I bake the lasagna" into 3 alternates dilutes the signal — every alternate competes for RRF rank slots.

This is the lesson 7 first principle: **don't transform a query that's already aligned with your corpus.** Passthrough is a strategy because it's the right strategy when the user's vocabulary already matches the doc's vocabulary. The router's job is partly to recognize that and stay out of the way.

In the eval, passthrough wins or ties on Q1 ("slicing the lasagna"), Q3 ("turns bitter"), Q5 ("longest hands-off"), and Q6 ("vegetarian dinner"). Four of six. The lesson is not "always rewrite" — it's "rewrite when the query needs it".

**Gloss**

- **anchored** — held in place by something fixed (a ship by its anchor). *Here*: the query embedding sits at a specific point in vector space; that point is the anchor that nearest-neighbor search radiates out from.
- **dilutes** — to weaken by mixing with more of something else (one drop of dye in a swimming pool). *Here*: spreading the query signal across N paraphrases so each one carries 1/N of the original signal weight in RRF.

## 3. HyDE — embed a guess at the answer

_Code reference: `lesson-07/agent-1/query_understanding.py` lines 83–113._

**Strategy 2 — HyDE. Embed the answer, not the question.**

The trick: instead of embedding the user's question, ask the LLM to write a short paragraph that ANSWERS the question, then embed THAT and search with it. Why this works: questions and answers live in different regions of embedding space. Questions are short and abstract ("which baked recipe does NOT use any garlic"); answers are long and concrete with the right vocabulary ("the chocolate chip cookies recipe contains flour, butter, sugar, eggs, and chocolate chips — no garlic"). The cookie chunk in your corpus is much closer to the second than the first.

Walk through the prompt at line 83. Three things matter:

1. "As if you were quoting from a real recipe" — gets the LLM into doc-style prose, not Q&A prose.
2. The explicit list of five recipes — pins the LLM to the corpus so it doesn't hallucinate "Lemon Blueberry Coffee Cake" (which it absolutely will if you let it). This is a corpus-aware HyDE; the textbook version doesn't constrain.
3. The negation handling — "name the recipe that fits and explicitly state what it does NOT contain" — turns the polarity-fail back into a polarity-win.

The hallucination risk is real. The LLM might invent ingredients or times that aren't in your corpus. The mitigation is that semantic similarity is forgiving — the embedding is shaped by the OVERALL prose style and topic, not any single fact. A halfway-right hallucination still pulls in the right doc.

> Generated for Q4 (negation): "In the chocolate-chip-cookies recipe, combine 2 1/4 cups of all-purpose flour, 1 tsp baking soda, and 1 tsp salt, then cream together 1 cup of unsalted butter and 3/4 cup of granulated sugar, as this sweet treat does not contain any garlic. Bake the cookies at 375°F for 10-12 min..."

That paragraph embeds RIGHT NEXT TO the cookies recipe. Q4 goes from MRR 0.25 (passthrough returns caesar-salad) to MRR 1.00 (HyDE returns cookies at rank 1).

One subtle bit at line 104: `embed_passages([hypothetical])[0]` — note the task is `passage`, not `query`. We're embedding a doc-shaped thing, so we use the asymmetric model's passage half. The corpus chunks are also embedded as passages. Same vector space, no asymmetry penalty.

The original query is kept at `sub_queries=[query]` (line 108) so BM25 can still run on it — the orchestrator does dense-with-HyDE-vector + BM25-with-original-query and RRF-fuses. HyDE for semantic, lexical for keyword anchors. Both, not either.

**Gloss**

- **polarity** — the direction or sign of something (positive vs negative pole on a battery). *Here*: whether the query is asking for X or for the absence of X. Bi-encoders famously can't distinguish polarity reliably.
- **hallucinate** — for an LLM to confidently produce something that isn't true. *Here*: HyDE's risk that the generated paragraph invents details the corpus doesn't have.
- **forgiving** — tolerant of errors that don't matter much. *Here*: cosine similarity is dominated by overall semantic shape, so single wrong details inside a paragraph don't tank the embedding.
- **trick** — a non-obvious technique that works (sleight-of-hand). *Here*: HyDE's clever inversion of the standard "embed the question" pattern.

## 4. multi-query — cast a wider net

_Code reference: `lesson-07/agent-1/query_understanding.py` lines 120–139._

**Strategy 3 — multi-query expansion. One vector is one point; cast a wider net.**

A single query embedding is one point in semantic space. Your corpus chunks are scattered around it. You might be close to one good chunk and far from another equally-good chunk that just happens to use slightly different vocabulary. The single embedding can't reach both.

Multi-query says: ask the LLM for `n` paraphrases of the same question, each from a different angle, and run hybrid retrieval for each. Fuse the per-paraphrase ranked lists with RRF. Now you have N points in semantic space instead of 1, and the union of their nearest neighborhoods covers more ground.

Two design choices in the prompt at line 120:

1. "Vary the vocabulary and angle" — explicit instruction to push the paraphrases apart. If the LLM returns three near-identical rewrites you've spent 3x the retrieval budget for nothing.
2. `temperature=0.3` at line 128 (vs 0.0 elsewhere) — paraphrases need a little entropy to come out genuinely different. Zero-temperature multi-query tends to return three structurally similar sentences.

The original query is **always prepended** at line 132: `sub_queries = [query, *rewrites]`. This is the safety belt — if the rewrites happen to be bad, the original query's hits still feed into the RRF fusion. You can't get worse than the passthrough lower bound.

> Generated for Q6 ("best fit for vegetarian dinner"):
> - which of these recipes is most suitable for a meatless meal?
> - what's a good vegetarian-friendly dish for dinner?
> - which recipe could be adapted to be vegetarian for an evening meal?

Three different angles — "meatless", "vegetarian-friendly", "adapted vegetarian". Each paraphrase fishes a slightly different region of embedding space. RRF rewards a chunk that appears in multiple rankings. The lasagna recipe explicitly mentions a vegetarian variant, so it surfaces across paraphrases and wins by consensus.

Trade-off: 4x retrieval cost (1 original + 3 rewrites). On the eval, multi-query has the highest mean latency (~5.1s vs ~1.6s for passthrough). It also has the highest recall@5 at 1.000 — every expected doc shows up in top-5 for every query. Pay for the recall when you need it; skip it when you don't.

When to reach for it: queries where the user's phrasing is one of many plausible ways to ask the same thing. "best dish for date night", "easiest weeknight dinner", "what should I make this weekend" — these don't have a privileged vocabulary in the corpus, so widening the net helps.

**Gloss**

- **cast a wider net** — to search a broader area for what you're looking for (literally, fishing with a bigger net). *Here*: querying with N paraphrases instead of one to cover more semantic ground.
- **safety belt** — a backup that catches you if the primary fails. *Here*: keeping the original query in the sub-query list so RRF still has its hits even if all the LLM rewrites are bad.
- **consensus** — agreement across multiple voices. *Here*: RRF rewards chunks that appear high in multiple rankings, so the chunk most paraphrases agree on rises to the top.
- **fishes** — searches by trying things in many places (fishing rods cast and recast). *Here*: each paraphrase probes a different region of vector space.

## 5. decomposition — split into sub-questions

_Code reference: `lesson-07/agent-1/query_understanding.py` lines 146–176._

**Strategy 4 — decomposition. The mic-drop strategy for cross-doc questions.**

A query like "which recipe has the longest single hands-off cooking step?" is fundamentally impossible to answer with one vector. The vector embedding can encode "longest cooking step" but it has no way to encode "compared across all five recipes" — comparison is an OPERATION, not a feature in semantic space.

Decomposition splits the query into per-item sub-questions. Each sub-question is concrete enough that ordinary retrieval can answer it. The orchestrator runs hybrid retrieval for each sub-question, then RRF-fuses all the per-sub-question rankings. The fusion guarantees per-recipe coverage in the top-K — every recipe that had a hit on its sub-question gets a chance to rise.

Two key design choices in the prompt at line 146:

1. **"Use vocabulary from the recipe domain (simmer, bake, rest, marinate, chill)"** — generic words like "step" and "cooking" cause every recipe's `## Steps` header chunk to look equally relevant. Recipe-specific verbs anchor each sub-question to its target chunk. Without this constraint we got caesar-salad's `## Steps` chunk crowding out miso-ramen.
2. **"Generate EXACTLY ONE concrete sub-question per item"** — without this, the LLM sometimes generates two sub-questions for the same recipe. RRF then double-weights that recipe's chunks and the comparison breaks.

The few-shot example at line 150 nails the pattern down further. The model sees one good decomposition before generating its own.

Now look at line 172 — the comment matters:

```python
sub_queries=sub_qs,  # do NOT prepend original — decomposition replaces
```

This is the subtle distinction from multi-query. Multi-query prepends the original because the rewrites are paraphrases — the original is just one more valid phrasing. Decomposition does NOT prepend because the original is the WHOLE question; if you include it, its embedding (which can't be answered by retrieval — that's why we decomposed in the first place) pulls in noise that competes with the per-item answers.

> Generated for Q5 ("longest hands-off cooking step"):
> - how long does the miso-ramen broth simmer on the stove?
> - how long does the chicken-tikka-masala simmer in tomato sauce?
> - how long does the lasagna bake in the oven?
> - how long do the chocolate-chip-cookies bake on the sheet?
> - how long does the caesar-salad dressing chill before serving?

Each sub-question targets a specific recipe's specific instruction. The miso-ramen broth-simmer chunk surfaces for sub-question 1 with high rank; the lasagna bake chunk surfaces for sub-question 3; etc. RRF fuses: every recipe gets coverage. The caller (LLM generation step downstream) sees five concrete time-anchored chunks and can compare 1 hour > 45 min > 30 min > 12 min and pick miso-ramen.

In the eval, decomposition's recall is comparable to multi-query but its MRR is lower — because RRF spreads the credit across recipes, the BEST recipe's chunk doesn't always win rank-1. The router's job is to know that decomposition is for COVERAGE, not for rank-1 precision; the downstream LLM does the actual comparison.

**Gloss**

- **mic-drop** — to drop the microphone after a triumphant point (originated from rappers and stand-up comedy). *Here*: decomposition is the strategy that solves the problem reranking can't even attempt — the cross-doc comparison.
- **few-shot** — giving the LLM a handful of examples in the prompt so it can pattern-match. *Here*: the explicit input/output example after "Examples:".
- **coverage** — having all the relevant items represented at least once. *Here*: every recipe gets at least one of its chunks into the top-K, so the downstream comparison has all five options to choose from.

## 6. orchestrator — three fan-out shapes

_Code reference: `lesson-07/agent-1/query_understanding.py` lines 218–251._

**`run_with_strategy` — strategy meets retriever.**

This is where the four strategies hit the retrieval layer. They DON'T fan out the same way — and that's the whole point of having an orchestrator instead of a single "rewrite then search" loop.

Three different shapes:

**Passthrough** (line 224-227): one hybrid call. No LLM, no fan-out. Just `search_hybrid(query, top_k)`. This is the cheapest path; it's what you want for the queries the router classifies as "already aligned".

**HyDE** (line 229-237): one dense call + one BM25 call, each with a DIFFERENT input.
- Dense uses `search_dense_with_embedding(rewrite.use_embedding, ...)` — the hypothetical doc's embedding, NOT the original query embedding.
- BM25 uses `search_bm25(query, ...)` — the original query, because BM25 needs the user's literal keywords. The hypothetical paragraph would tank BM25 (full of LLM filler words that don't appear in the corpus).

Then RRF-fuse the two ranked lists. This is the dual-channel HyDE pattern: semantic via the answer, lexical via the question. Two channels, neither tries to do both jobs.

**Multi-query / decomposition** (line 239-249): N hybrid calls (one per sub-query) → RRF-fuse all N ranked lists into one. Each `_hybrid_for_subquery` is a full hybrid retrieval — dense + BM25 + RRF for that one sub-query. So the OUTER RRF fuses N inner RRF outputs. Two layers of RRF.

The `fetch_k = top_k * HYBRID_OVERFETCH` on line 244 is the lesson-5 overfetch knob, applied per sub-query. Each sub-query fetches 15 candidates so the outer fusion has enough slack — without overfetch, a recipe whose best chunk is at rank 6 of one sub-query (just past top-5) would never make it into the outer fusion.

The subtle thing: **multi-query keeps the original query in `sub_queries[0]`; decomposition does not.** Same orchestrator path, same RRF math — the difference is upstream in what the strategies put into `sub_queries`. Look at `rewrite_multi_query` line 132 (`sub_queries = [query, *rewrites]`) vs `rewrite_decomposition` line 172 (`sub_queries=sub_qs`). The orchestrator doesn't know or care; it just iterates whatever it's handed. Single point of contract, separate strategy decisions about what fills it.

The error case at line 251 is intentional — `ValueError` instead of silent passthrough, because reaching this means a caller passed a strategy name the router never returns. That's a programming bug, not a runtime ambiguity.

**Gloss**

- **fan-out** — one input branching into many parallel calls (a hand-fan opening from one rivet to many ribs). *Here*: one user query becoming N retrieval calls when the strategy is multi-query or decomposition.
- **dual-channel** — two parallel paths processing the same input (think stereo audio: left and right channels). *Here*: HyDE runs dense on the answer-embedding and BM25 on the original query — two channels, fused at the end.
- **knob** — a tunable parameter you can twist (literally, an oven dial). *Here*: `HYBRID_OVERFETCH` is the multiplier you turn up to fetch more candidates before fusion when you're worried about close-ranked misses.
- **slack** — extra room beyond the minimum (a rope held loose, not taut). *Here*: overfetched candidates the outer RRF can use; without slack, off-by-one rank misses fall out of the pipeline.

## 7. router — adaptive RAG in 50 lines

_Code reference: `lesson-07/agent-1/query_understanding.py` lines 183–203._

**The router. Adaptive RAG in 50 lines.**

In production you don't pick one strategy for the whole pipeline. The query "how long do I bake the lasagna at 375?" doesn't need HyDE. The query "which baked recipe does NOT use any garlic?" really really does. Routing per-query is the difference between a system that wins on the easy cases and a system that wins on all cases.

The router is a single Llama-3.3-70B call with a four-way classifier prompt. Walk through the rules at line 185:

- **passthrough** — keywords that appear verbatim in docs (proper nouns, distinctive domain terms, numbers). The signal is "the user already knows the corpus's vocabulary".
- **hyde** — short/vague/paraphrased OR contains negation. The negation rule is the explicit fix for the lesson-6 Q4 failure: "NOT", "without", "doesn't", "no X" — bi-encoders can't represent the polarity flip; HyDE's generated answer states the polarity in plain prose, which DOES embed correctly.
- **multi_query** — phrasing-ambiguous queries where multiple plausible vocabularies exist ("best dish for date night", "easiest weeknight dinner").
- **decomposition** — comparison/aggregation across multiple docs ("which recipe has the longest", "compare X and Y", "out of all").

The rules are heuristics — the LLM is doing fuzzy matching against intent, not regex matching against tokens. That's the trade.

Line 197-203 is the parsing belt-and-suspenders: lower-case, strip punctuation/quotes/markdown bold, validate against the closed set, fall back to passthrough on parse failure. The LLM is mostly well-behaved at temperature=0 but adversarial inputs and rate-limit retries can produce garbage; fail closed to the cheapest strategy.

**The 2026 trade-off you should know:** for a stable closed-class problem (4 strategies, ~hundreds of routing examples), a TF-IDF + SVM classifier outperforms LLM routing on F1 AND latency (~5ms vs ~400ms). Papers like *RAGRouter-Bench* and *Adaptive-RAG* are explicit about this. So why use an LLM here?

- Rules are editable in plain English. "Add: classify as decomposition if the question contains 'across all' OR 'every recipe'" is a one-line prompt edit, no retraining.
- Cold start works without a labeled dataset.
- The same Groq endpoint you're already calling — no new infra.

When your routing-class boundaries stabilize and you have logged user queries, swap to a small classifier. Until then, the LLM is fine. (Or: route with Llama 3.1 8B Instant on Groq — 200ms — and reserve 70B for the actual rewrite.)

In the eval, the router picked the best strategy on Q1, Q3, Q4, Q6 (4/6 perfect MRR=1.0). It picked decomposition for Q2 and Q5 — both reasonable classifications by the rules, even though passthrough actually scored equal/better on Q5. Routing by intent isn't the same as routing by oracle outcome; you accept the gap as the price of acting without ground truth.

**Gloss**

- **belt-and-suspenders** — using two redundant safeguards for the same job (a belt AND suspenders to hold up your pants). *Here*: lower-case + strip + `startswith` + fall back to passthrough — four parsing safeguards, any one of which would catch most LLM mis-formats.
- **fail closed** — to default to a safe state when something goes wrong (a fail-closed valve seals shut on power loss). *Here*: parse failure returns `passthrough` — the cheapest, lowest-risk strategy.
- **oracle outcome** — the answer you'd get if you could see the future. *Here*: the strategy that would actually score best on this specific query, which the router can't know in advance — only retrospect.
- **cold start** — the state of having no historical data to work with. *Here*: deploying a router on day 1 with no labeled query→strategy examples. LLM routing solves cold start; classifier routing requires data.

## 8. the recovery table

_Code reference: `lesson-07/agent-1/eval.py` lines 136–173._

**Eval head-to-head — the recovery story.**

`_per_query_recovery` writes the table that proves the lesson. For each question it shows what every strategy retrieved at rank 1 and the resulting MRR, plus what `auto` chose. The `<- best` tag marks any non-auto strategy that tied or beat the others.

From the actual run (`eval_output.json`):

```
Question: which baked recipe does NOT use any garlic at all?
  Expected: chocolate-chip-cookies.md
  passthrough         MRR=0.250  doc_at_1=caesar-salad.md
  hyde                MRR=1.000  doc_at_1=chocolate-chip-cookies.md  <- best
  multi_query         MRR=0.500  doc_at_1=caesar-salad.md
  decomposition       MRR=0.333  doc_at_1=miso-ramen.md
  auto (hyde)         MRR=1.000  doc_at_1=chocolate-chip-cookies.md
```

Q4 is the headline. **Lesson 6 said the reranker dropped Q4 from MRR 0.25 to 0.00** — cookies fell out of top-5 entirely under the rerank pipeline. Lesson 7 HyDE pulls cookies to rank 1 (MRR 1.00). Same corpus, same retriever, same model — the only thing that changed is the QUERY. The router correctly classifies the negation and picks HyDE.

```
Question: which recipe has the longest single hands-off cooking step?
  Expected: miso-ramen.md
  passthrough         MRR=1.000  doc_at_1=miso-ramen.md  <- best
  hyde                MRR=0.333  doc_at_1=caesar-salad.md
  multi_query         MRR=0.500  doc_at_1=lasagna.md
  decomposition       MRR=0.500  doc_at_1=lasagna.md
  auto (decomposition) MRR=0.500  doc_at_1=lasagna.md
```

Q5 is the honest one. **Lesson 6 said rerank broke Q5 from MRR 1.00 to 0.33.** Lesson 7 passthrough holds the baseline at MRR 1.00 — hybrid retrieval was already nailing this query before any rewrite gets involved. The router picked decomposition (reasonable by the rules — it's a cross-recipe comparison) and got 0.50. This is the per-query gap I mentioned in the router step: classification by intent isn't the same as classification by oracle outcome.

```
Question: which recipe warns that one of its ingredients turns bitter if you let it boil?
  passthrough         MRR=1.000  doc_at_1=miso-ramen.md  <- best
  ...all four tie at MRR=1.000
```

Q3 is the lexical-anchor case — "bitter" is a distinctive verbatim keyword and BM25 nails it. Every strategy ties; passthrough wins on cost.

The aggregate:

```
strategy        recall    mrr    chunk_hit  mean_lat_ms
passthrough     0.833    0.708     0.833       1590.8
hyde            0.833    0.722     0.833       1947.8
multi_query     1.000    0.700     1.000       5105.6
decomposition   0.833    0.556     0.500       5410.3
auto            0.833    0.750     0.667       5845.3
```

The punch line: **lesson 6 said "the eval falsified rerank for the cooking corpus". Lesson 7 says "the eval just told us the right strategy is per-query, not per-pipeline."** Auto (MRR 0.750) tops every fixed strategy. Multi-query has 100% recall but doesn't always rank-1. HyDE wins a specific failure mode (negation). Decomposition trades MRR for coverage. The router's job is to pick the right tool per query — not to find the One Strategy.

**Gloss**

- **headline** — the most prominent, attention-getting result (top of a newspaper). *Here*: Q4 is the dramatic before-and-after that justifies the whole lesson.
- **honest one** — the result that doesn't tell a clean story but tells the truth. *Here*: Q5 — the router didn't pick the optimal strategy, and that's a real limitation worth naming.
- **punch line** — the surprising final point of a joke or argument that recasts everything before it. *Here*: the eval's verdict that "per-query routing > pick one strategy" — which reframes the lesson 6 "rerank failed" result as "we were tuning the wrong layer".

## 9. latency reality check

_Code reference: `lesson-07/agent-1/eval.py` lines 71–105._

**Latency reality check.**

This is the per-query timing block in `evaluate_strategy`. It records `rewrite_elapsed_ms` (just the LLM call) and `total_latency_ms` (rewrite + retrieve). From the actual run:

| strategy | mean total | rewrite cost |
| --- | --- | --- |
| passthrough | 1590 ms | 0 ms |
| hyde | 1947 ms | ~600-1500 ms (one Groq call + one Jina passage embed) |
| multi_query | 5106 ms | ~700 ms Groq + ~3.5x retrieval |
| decomposition | 5410 ms | ~500 ms Groq + ~5x retrieval |
| auto | 5845 ms | router (~400 ms) + chosen strategy |

For comparison, lesson 6's reranker added ~200 ms — Jina rerank on 15 candidates is fast. So query understanding is **5-30x slower** than reranking on average.

Two takeaways:

1. **Latency is the cost of asking the LLM what to do.** Every strategy except passthrough touches an LLM at least once before retrieval can run. Multi-query and decomposition then multiply retrieval too — N sub-queries means N hybrid calls, each with its own dense + BM25 + RRF.
2. **Auto-router is the most expensive path on average** because it pays both the router latency AND the chosen strategy's latency. There's no overlapping; it's strictly serial.

Production patterns that fix this:

- **Tiny router model.** Llama 3.1 8B Instant on Groq does the routing in ~150 ms vs ~400 ms for 70B. The classification is easy enough that 8B holds up.
- **Prompt caching.** If you're routing 10k queries an hour, the static parts of every prompt (the rules, the few-shot examples, the recipe list) should sit in a cache. Groq doesn't have prompt caching yet — Anthropic and OpenAI do.
- **HyDE-on-fallback.** Run the cheap pipeline (passthrough hybrid) first. If the top-1 score or top-1-vs-top-2 gap is below a confidence threshold, fall back to HyDE. Most queries clear the bar; only the hard ones pay the LLM cost. Production-grade RAG in 2026 puts rewrites on the critical path **only when the cheap retriever's confidence is low**.
- **Parallelize the sub-queries.** The N hybrid calls in multi-query/decomposition are embarrassingly parallel. The eval here runs them sequentially for clarity; production would `asyncio.gather` them.

Don't budget HyDE-everywhere into your latency SLA. Budget passthrough-default-with-router-and-fallback. The aggregate eval here treats all-strategies-on-all-queries; the production reality is closer to passthrough on 70% of queries and a rewrite on 30%.

**Gloss**

- **critical path** — the longest sequence of dependent steps in a process; nothing can finish faster than this (project-management term). *Here*: which steps the user has to wait for in real time. The router and rewrite both block retrieval; making them faster shortens the critical path.
- **embarrassingly parallel** — a workload where the sub-tasks have zero dependencies on each other so parallelizing them is trivially obvious (the term is unironic CS jargon). *Here*: each sub-query in multi-query has no dependency on any other sub-query, so they should run concurrently.
- **fallback** — a backup option that activates when the primary fails (a fall-back position in retreat). *Here*: HyDE-on-fallback runs HyDE only when passthrough's confidence is too low — primary is cheap, backup is expensive.
- **SLA** — service-level agreement, the contractual latency/availability target. *Here*: the p95 latency you've promised users; budget against the realistic mix, not the worst-case strategy.

## 10. the playbook update

_Code reference: `lesson-07/agent-1/retrieval.py` lines 261–297._

**The 2026 adaptive RAG playbook — updated.**

Look at this file. It's lesson 6's `main.py` with the rerank stage stripped. The retrieval primitives didn't change. What changed is **where the lesson 7 rewrite sits**: above this layer, before any of these functions are called.

That insight forces a playbook reorder. Before lesson 7 the tuning order was:

```
1. chunking      (lesson 4)
2. hybrid        (lesson 5: BM25 + dense + RRF)
3. rerank        (lesson 6: cross-encoder)
```

Lesson 6 ended with a falsified rerank verdict on the cooking corpus. The honest takeaway from that wasn't "reranking is bad" — it was "reranking can only reorder what retrieval found." Which is what put the spotlight on retrieval-input quality. Which is the QUERY.

**Updated order:**

```
1. chunking
2. query understanding   ← new, slots in BEFORE hybrid
3. hybrid
4. rerank
```

Why this exact order and not, say, swap embeddings first?

- **Chunking is non-negotiable upstream.** Bad chunks make every downstream stage bad. Re-chunking late requires re-embedding the whole corpus. Always first.
- **Query understanding before hybrid.** The query layer changes WHAT retrieval can find. Hybrid + rerank can only re-arrange what retrieval found. If the right chunk isn't in the candidate pool, no later stage can recover it. (See lesson 6 Q4: cookies recipe never made it into the rerank's top-15 input list. Rerank was trying to reorder a list that didn't contain the answer.)
- **Hybrid before rerank.** Hybrid widens the candidate pool with dual signals (lexical + semantic). Rerank is a precision tool — it sharpens the top of a pool that already has the right docs in it.
- **Rerank last.** Most expensive per-call (reads full chunk text via cross-encoder). Only worth running once you know the candidate pool is good.

**Never swap embeddings first.** Re-embedding the corpus is the most expensive intervention you can make (full re-ingest, full re-index, weeks of evaluation). Always exhaust query understanding, hybrid weighting, and reranking before touching the embedding model. If the query layer fixes your problem, the embedding model wasn't the bottleneck.

This file (`retrieval.py`) is the layer that didn't change. `query_understanding.py` is the layer that got added on top. The arrow of intervention points upstream.

**Gloss**

- **playbook** — a set of plays/strategies to try in a known order (sports/coaching). *Here*: the canonical sequence of RAG tuning stages, repeated each lesson with the new addition slotted into its right place.
- **slots in** — fits into a specific position designed for it (a slotted card going into its slot). *Here*: query understanding doesn't replace anything — it adds a stage between chunking and hybrid.
- **arrow of intervention** — the direction along which you should apply fixes. *Here*: upstream — fix the query before tuning retrieval, fix retrieval before tuning rerank.
- **bottleneck** — the narrowest part of a system that limits overall throughput (the neck of a literal bottle). *Here*: the stage that's actually limiting your eval scores. Identify it before tuning anything else.

## 11. summary & key takeaways

_Code reference: `lesson-07/agent-1/query_understanding.py` lines 1–7._

**Summary & key takeaways.**

The four strategies, when each wins:

- **passthrough** — query already aligned with corpus vocabulary. Distinct keywords, proper nouns, exact technical terms. Wins on cost (zero LLM, one retrieval call) and avoids polluting good queries.
- **hyde** — short, vague, paraphrased, OR contains negation. Embed a guess at the answer; semantic similarity is forgiving of small hallucinations. **The fix for lesson 6's Q4 negation failure** (MRR 0.25 → 1.00).
- **multi_query** — phrasing-ambiguous queries with no privileged vocabulary. N paraphrases × hybrid × RRF widens the net. Highest recall@5 in the eval (1.000) at the cost of 3-4x latency.
- **decomposition** — comparison/aggregation across multiple docs. Per-item sub-questions guarantee per-item coverage in top-K via RRF fusion. The honest tool for cross-doc questions, even when hybrid happens to nail one of them anyway.

The router picks per query. **Adaptive RAG** is the term — choose the strategy at runtime instead of committing to one for the whole pipeline. LLM router for cold start; small classifier (TF-IDF + SVM, MiniLM-class) once you have logged labeled queries.

The lesson 6 callbacks:

- **Q4 negation** ("baked recipe NOT garlic"): hybrid 0.25 → rerank 0.00 → HyDE 1.00. The query layer fixed what reranking couldn't.
- **Q5 cross-cutting** ("longest hands-off step"): hybrid 1.00 → rerank 0.33 → passthrough 1.00. The router shouldn't always pick the fancy strategy; sometimes the right move is to leave the query alone.

Latency cost: rewrite-everywhere is 5-30x slower than rerank. Production pattern: passthrough by default, fall back to HyDE/multi-query/decomposition only when confidence is low. Tiny router (Llama 8B Instant) + 70B for the rewrite.

Updated playbook order:

```
chunking → query understanding → hybrid → rerank
```

Never swap embeddings first.

Term reminders (carry these into chat — ask for any to deep-dive):

- **HyDE** — Hypothetical Document Embeddings. Embed an LLM-generated answer instead of the question.
- **multi-query** / query expansion — N paraphrases × hybrid × RRF for recall.
- **decomposition** — split cross-doc questions into per-item sub-questions.
- **router** — LLM (or classifier) that picks the rewrite strategy per query.
- **adaptive RAG** — the umbrella term for routing rewrite/retrieval/generation choices per query rather than committing to one pipeline.

**Gloss**

- **callback** — a reference back to something earlier (in conversation, calling back to an earlier joke). *Here*: explicit links between this lesson's results and lesson 6's failure modes — the recovery story that ties the arc together.
- **umbrella term** — a single name covering many related concepts (one umbrella sheltering many people). *Here*: "adaptive RAG" covers per-query routing of rewrite, retrieval mode, model size, and generation strategy — it's not one technique, it's a posture.

