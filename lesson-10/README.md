# Lesson 10 — Production RAG Operations: Caching, Observability, and Drift

> Lesson 9 was the engine. Lesson 10 is the dashboard, the warning lights, the seatbelt, and the inspection sticker — the operational shell that lets you actually run RAG in production without burning your wallet, going blind to failures, or shipping silent quality regressions.

---

## 1. Why this lesson exists

By lesson 9 you had a RAG pipeline that answers questions correctly: hybrid retrieval, cross-encoder reranking, listwise LLM rerank, RAGAS faithfulness eval. The engine works. The car drives. But you have no fuel gauge, no warning lights, and no inspection sticker that says it's safe to put on the road. Ship that pipeline as-is and three things are guaranteed to bite you within a month: cost will spiral because every paraphrase pays full freight, you will not know which stage causes a 4-second tail latency, and quality will silently regress release-by-release with nobody watching.

Lesson 10 is the operational layer that wraps the lesson 9 engine without modifying it. Five primitives — semantic caching, structured tracing, embedding drift detection, a CI regression gate, and an A/B + shadow rollout strategy — plus one bonus thread (Anthropic prompt caching cost math). Each is a thin wrapper around the existing pipeline. The pipeline does not know it is being cached, traced, gated, or shadowed. That separation is the whole point.

---

## 2. The five production primitives

### 2.1 Semantic caching

**Plain-English.** A help desk with a sticky note. Every paraphrase of "where's the printer" gets the same answer pulled from memory instead of being re-derived from scratch. You key off the question's *meaning* (its embedding), not its exact text.

**Mechanically.** A Chroma collection holds `(query_embedding → answer)` pairs in cosine space. On every incoming query: embed it, top-1 search the cache, convert distance to similarity (`1.0 - distance`), and if the score clears the threshold, return the cached answer and skip the entire pipeline. On a miss, run lesson 9 fully and insert the result.

**When it pays off.** Paraphrase-heavy traffic (FAQ bots, customer support, recipe Q&A) where 20-40% of questions are reworded duplicates. Tolerance for slightly stale answers (TTL hours-to-days).

**When it does not.** Unique-per-user queries (personal financial advice, per-document summaries). High-stakes domains where a single wrong cached answer is unacceptable. Corpus that changes faster than the cache TTL.

**Threshold-tuning curve.** This is the entire game.

| Threshold | Hit rate | False-positive rate | Use |
|-----------|---------:|--------------------:|-----|
| 0.85      | high (~50%) | risky (3/20) | exploratory tools, internal |
| 0.90      | balanced (~30%) | low (1/20) | most production apps |
| 0.93      | low (~7.5%) | near-zero | high-stakes |
| 0.95      | near-zero (~2%) | zero | medical / legal / financial |

**False-positive defense.** False positives never announce themselves. You need two detectors: (1) a held-out should-miss set in CI — pairs like "bake lasagna" / "bake cookies" that should NOT match — and (2) a daily spot-check of 20 random live cache hits, manually verified. 1+/20 wrong → raise the threshold.

**Production rules.**
- Start at 0.95, ratchet down a notch a week until false-positive cliff.
- Re-tune every time you swap embedding models — the cosine score scale literally moves under your feet.
- Cache the answer, not the chunks. If a hit means doing retrieval again, it isn't really a cache.

> Reference: `lesson-10/agent-1/cache.py:35-49` (init), `cache.py:50-79` (lookup), `cache.py:127-176` (threshold demo).

**Gloss**
- **threshold** — a numeric bar; scores above count as hit, below as miss.
- **decoy** — a deliberately-similar-but-different test query used to probe false positives.
- **leak** — a wrong cached answer reaching a user; one leak = one user-visible bug.
- **cliff** — the parameter point where false-positive rate jumps from near-zero to several percent.

---

### 2.2 Structured tracing (OpenInference JSONL)

**Plain-English.** Every stage of the pipeline drops a timestamped breadcrumb on its way through. Three months from now when something is slow, you do not `print("got here")` and grep — you read the breadcrumb trail and see which stage cost the four seconds.

**Span schema.** Each span is one timed unit of work. Standard OpenInference fields:

```json
{
  "trace_id": "tr_a1b2c3",
  "span_id": "sp_x9y8",
  "parent_id": "sp_x9y0",
  "name": "cache.lookup",
  "start_ts": 1735689600.123,
  "end_ts": 1735689600.135,
  "duration_ms": 12,
  "attributes": {"cache.threshold": 0.95, "cache.hit": true, "cache.score": 0.97},
  "events": [{"name": "cache.hit", "ts": 1735689600.130, "attributes": {"score": 0.97}}]
}
```

**Parent-child via stack.** `Span.__enter__` pushes its `span_id` on `logger._stack`; `__exit__` pops it. When you call `start_span` inside another span, the new span's `parent_id` is read from the top of the stack. Nested `with` blocks build the parent/child tree automatically — no thread-local plumbing, no manual span passing.

**Why JSONL, not JSON.** JSONL appends in O(1): open the file once, write one line per span as it exits. A regular JSON array forces a read-parse-rewrite on every append because the closing `]` is a structural commitment. Three properties JSONL gives you: append-only mechanics, streaming reads (a 10 GB trace processes on an 8 GB laptop), and crash-resistance (last partial line is the only loss).

**Phoenix / LangSmith ingestion.** Both consume OpenInference natively. Phoenix is Apache 2.0, self-hostable, ships UMAP visualizations of embedding space alongside flame charts. LangSmith is freemium SaaS, LangChain-native, prompt diffing built in. Either one ingests your `traces.jsonl` directly with no schema translation.

**Production rules.**
- Always emit traces in a standard schema, even if you have no UI yet. Future-you will thank present-you.
- Spans are written on EXIT, not entry — so `inner` appears before `outer` in the file. Consumers must rebuild the tree from `parent_id`.
- Telemetry must never break the caller. Wrap span writes in try/except.

> Reference: `lesson-10/agent-1/trace.py:1-13` (rationale), `trace.py:24-99` (Span + TraceLogger).

**Gloss**
- **span** — one timed unit of work; has start, end, name, attributes.
- **flame chart** — horizontal-bars-nested-vertically diagram showing where time goes.
- **JSONL** — JSON Lines; one JSON object per line, no wrapping array.
- **OpenInference** — open-standard schema for LLM-app traces; vendor-neutral.

---

### 2.3 Embedding drift detection

**Plain-English.** A weather vane for your user-base. Watch where incoming queries are pointing in embedding space; alert when they drift away from where they used to point. The detector tells you to LOOK; it does not auto-fix anything.

**Mechanics.**
- Reference centroid: `reference_embeddings.mean(axis=0)` — one vector representing "what normal queries look like".
- Rolling window: `collections.deque(maxlen=50)` of recent query embeddings; old ones evicted as new ones arrive.
- Divergence: cosine distance between window-centroid and reference-centroid. Range `[0, ~2]`.
- Alert when BOTH window has ≥ warmup samples (default 20) AND divergence exceeds threshold (default 0.25).

**The reference-vs-signal asymmetry trap.** Lesson 10's `drift.py` builds the reference from CORPUS CHUNKS for cold-start convenience. This is a teaching artifact, not production behavior. Corpus chunks are long paragraphs (100-500 tokens of cooking nouns); queries are short questions (5-20 tokens of question words). They live in different regions of embedding space even when about the same topic. Reference and signal must be the same shape — apples to apples.

**Production fix.** Build the reference from QUERIES, not chunks:
1. **Cold-start synthetic query bank.** Day 0: hand-curate or LLM-generate 50-200 representative expected queries. That's the reference.
2. **Bootstrap from real traffic.** Run 7 days with drift detection disabled, snapshot those queries, that's the reference. Phoenix and LangSmith both do this.

**Three drift types, three references.**

| Drift type | What it looks like | Reference to use |
|------------|--------------------|-----------------|
| Domain drift | New topics appear (cooking bot suddenly asked about refunds) | In-domain query bank |
| Behavioral drift | Same domain, different shapes (longer queries, more typos) | Yesterday's queries |
| Adversarial drift | Bots, scrapers, attack patterns | Human-written examples |

Production systems run 2-3 detectors in parallel.

**Production rules.**
- Drift alert is "investigate", never "auto-rollback".
- Centroid distance is the cheapest 80%-correct version. Real shops add KS test, PSI, per-feature percentile shifts (Evidently, NannyML, Aporia ship these).
- Warmup matters — without it, the first query always trips the alarm.

> Reference: `lesson-10/agent-1/drift.py:27-45` (centroid), `drift.py:46-91` (observe / divergence / alert).

**Gloss**
- **centroid** — geometric center; mean position of a set of vectors.
- **divergence** — single number measuring how different two distributions are.
- **rolling window** — most-recent N items, with old items dropped as new ones arrive.
- **tripwire** — automated signal that something is worth looking at; not an automated fix.

---

### 2.4 CI regression gate

**Plain-English.** A bouncer at the deploy door. Before any change ships, re-run the golden set; block the merge if quality drops below the floor or regresses too far from the last passing version.

**Two checks, conjunctive.**

1. **Absolute floor.** `aggregate >= faithfulness_floor` (default 0.85). Even if you're better than yesterday, if you're below the bar, you don't ship.
2. **Regression tolerance.** `aggregate >= last_pass.aggregate - regression_tolerance` (default 0.02). Even if you're above the floor, a sudden 3-point drop is almost always a real regression.

**Why both.** This is load-bearing.
- **Floor-only** is vulnerable to *slow bleed*: 1% per release for 12 months → quietly lose 12% before anything trips.
- **Tolerance-only** bakes regressions into the baseline: one bad ship from 0.92 → 0.78 becomes the new comparison point forever.
- **Both together** = a ratchet. Floor catches absolute disasters; tolerance catches sudden slides; comparing against the last KNOWN-GOOD pass (not yesterday's pass) prevents the ratchet from slipping.

**The trend file.** `evals/{YYYY-MM-DD}.json` per run. After a few weeks the directory unlocks two things: (1) A/B comparison without re-running history — yesterday's baseline file vs today's candidate file; (2) decay diagnostics — plot aggregate over time, the slope tells you if the corpus is going stale or the embedding model deprecated silently.

**`_previous_pass`** walks the directory in reverse-chronological order and finds the most recent file with `passed: true`. That's the comparison point — last KNOWN-GOOD, not yesterday's failure.

**Production rules.**
- Use RAGAS faithfulness from lesson 9 (LLM-as-judge), not the lesson-10 `claim_overlap` heuristic. The metric is a knob; the gate logic is the frame.
- Push trend files to durable storage (S3 with versioning); CI runners get recycled.
- Both checks together. Either alone is a footgun.

> Reference: `lesson-10/agent-1/ci_eval.py:96-172` (gate), `ci_eval.py:76-95` (trend file + previous pass).

**Gloss**
- **floor** — absolute minimum below which nothing is acceptable.
- **slow bleed** — quality dropping by a tiny amount per release; invisible release-by-release, devastating over months.
- **ratchet** — one-way mechanism that pins the baseline to last known-good.
- **footgun** — a feature that looks like it works but reliably hurts you in subtle ways.

---

### 2.5 A/B + shadow testing

**Plain-English.** Three rungs of a ladder, in order. Each rung uses more realistic signal than the last at the cost of more risk. Skip a rung and you take the higher rung's risk before ruling out the lower rung's failure modes.

**The ladder.**

```
golden set (CI gate)         catches obvious regressions     cheap, fake distribution
        ↓
shadow test (real traffic)   catches edge cases + real dist  costs 2× compute, no user impact
        ↓
A/B test (small % of users)  catches user-perception (CTR)   real risk, real users exposed
        ↓
100% rollout
```

**What each stage uniquely catches.**

| Stage | Traffic | User sees candidate? | Catches |
|-------|---------|---------------------|---------|
| Golden set | Curated test data | No (no users involved) | Obvious regressions on YOUR test queries |
| Shadow | Real user queries | **No** (candidate invisible) | Edge cases + long-tail queries golden sets miss |
| A/B | Real user queries | **Yes** (5-25% see candidate) | User-perception (CTR, satisfaction, escalation) |

**Why shadow first, A/B second.** Concrete failure: candidate says "bake lasagna at 850°F for 4 hours". Shadow catches it within 24h — every real lasagna query in the window logs the wrong answer to trace store, daily diff flags it, no user ever sees 850°F. A/B catches it via complaints — users WERE exposed, damage done. Shadow proves the candidate isn't dangerous; A/B proves users actually like it. Two questions, two stages, in that order.

**Side-effect-free constraint.** Shadow only works for pure read-side pipelines (RAG retrieve+generate). If the candidate writes to the DB, sends email, or charges a card, "running it" already did the damage. For pipelines with side effects, use canary releases or feature-flag-with-kill-switch.

**The win condition is conjunctive.**

```
SHIP if  (faithfulness >= floor)
   AND   (latency_p95   <= budget)
   AND   (cost_per_query <= ceiling)
```

Three failure patterns this prevents:
1. **Faithfulness mirage** — 0.94 vs 0.91 looks great, but 4× slower and 6× more expensive. Latency budget catches it.
2. **Latency win** — 2× faster but faithfulness 0.91 → 0.84. Floor catches it.
3. **Cheap-and-fast trap** — smaller model wins on cost and latency but hallucinates more. Floor + sanity checks catch it.

**Production rules.**
- Shadow before A/B, never the reverse.
- Shadow is async fire-and-forget; the candidate failing must not affect the user-facing path.
- 2× compute cost during shadow window — sample 10% of traffic to keep budget reasonable.
- For RAGAS judging in shadow, use a cross-family judge (gpt-oss-20b judging GPT-4 Turbo answers) — same-family-circularity from lesson 9.

**Gloss**
- **shadow** — a candidate pipeline that follows production traffic without affecting it.
- **fire-and-forget** — kick off an async task without blocking on its result.
- **canary release** — deploy to a tiny fraction first so it dies before everything else does.
- **conjunctive** — joined with AND; every clause must be true.
- **mirage** — a metric improvement that looks real but doesn't survive contact with the other dimensions.

---

## 3. The honest first-run gotcha

Salman's first 200-query replay at threshold=0.95, mock=False produced two surprises that turned into the most important production lessons in the whole lesson.

### Gotcha 1 — Hit rate 7.5% (target was 25%+)

Threshold 0.95 was too tight for Jina v3 paraphrases. Tour says Jina v3 clusters paraphrases at 0.85-0.95 — at 0.95 we caught only the 9 closest of 30 near-dups; the other 21 fell just below 0.95 and missed. Drop to 0.90 → ~30%. Drop to 0.85 → 50%+ but false positives appear.

**The lesson that holds.** *Threshold defaults from blog posts are model-specific.* 0.95 is a Jina-v3 number. The same 0.95 on OpenAI text-embedding-3-large catches only byte-identical text — the paraphrase-grade threshold there is more like 0.55. Why? Embedding models trained with different InfoNCE temperatures spread vectors across different fractions of the unit sphere. Always re-tune when you swap models. Diagnostic: 50 known-paraphrase pairs through both models, plot histograms side by side, the gap between paraphrase-peak and unrelated-peak is your threshold.

### Gotcha 2 — Drift alerts firing on every batch

Divergence sat at 0.26-0.31 from batch 2 onward, all above the 0.25 alert threshold, even though batches 2-9 were mostly cooking queries. The OOD batch was supposed to be the outlier, not the baseline.

**The lesson that holds.** *Reference and signal must be the same shape.* The reference centroid was built from corpus chunks (long paragraphs, 100-500 tokens, full of cooking nouns and steps). The signal was queries (short questions, 5-20 tokens, full of question words). They live in different regions of embedding space even when both are about lasagna. This is the **query-document asymmetry problem** — it's WHY retrieval works (questions and answers cluster together but aren't on top of each other), and it's why naive drift detection on raw query-vs-chunk embeddings is broken in production.

Fix: rebuild reference from a QUERY snapshot — synthetic query bank for cold-start, or bootstrap from 7 days of real traffic. Cache compares queries to queries; drift should too.

> Memorable line: *"Cache compares queries to queries. Drift should too. Reference and signal must be the same shape — apples to apples."*

---

## 4. Cost math reference

### Anthropic prompt caching multipliers

| Operation | Cost vs normal input |
|-----------|---------------------|
| Cache write (5-min TTL) | 1.25× |
| Cache read (5-min TTL)  | 0.10× (90% discount) |
| Cache write (1-hour TTL) | 2.00× |
| Cache read (1-hour TTL) | 0.10× |

**Break-even.** ≥ 2 cache reads in 5 minutes pays for the write. At 10 reads, 87% saved. At >1 query/min on a stable system prompt, prompt caching is essentially free wins.

**SDK pattern.**

```python
client.messages.create(
    model="claude-opus-4-7",
    system=[{
        "type": "text",
        "text": LARGE_STABLE_SYSTEM_PROMPT,
        "cache_control": {"type": "ephemeral"},
    }],
    messages=[{"role": "user", "content": query}],
)
```

### Groq cooking-RAG cost-per-uncached-query

Lesson-9 pipeline (hybrid retrieve + cross-encoder rerank + Groq listwise + Groq generate) ≈ **$0.0008 per uncached query**.

### Cache savings math

```
100 queries / day, 0% hit rate:   100 × 0.0008 = $0.080 / day  → $2.40 / month
100 queries / day, 30% hit rate:   70 × 0.0008 = $0.056 / day  → $1.68 / month   (30% saved)
30k queries / month, 0% hit:                                    $24.00 / month
30k queries / month, 30% hit:                                   $16.80 / month
```

The two caches stack at different levels:
- **Semantic cache** (this lesson) skips the WHOLE pipeline on a hit.
- **Prompt cache** (Anthropic SDK) skips re-tokenizing the system prompt on a miss.

Use both.

---

## 5. Decision tables

### When to ship a candidate

Ship only if ALL three are true:

| Check | Bar | Source |
|-------|-----|--------|
| Faithfulness | ≥ floor (0.85 typical) AND ≥ last_pass − tolerance | RAGAS on shadow traffic |
| Latency p95 | ≤ budget | trace store |
| Cost per query | ≤ ceiling | provider invoice |

One win paid for by another loss is not a win — it's a swap.

### When to enable caching

Enable when ALL true:
- Paraphrase-heavy traffic (≥ 20% expected near-duplicate rate).
- Answer staleness tolerance ≥ TTL (typically 24h for FAQ; 1h for dynamic; never for medical/legal/financial without versioned keys).
- Hit rate climbs from 0% by day 3-4 of monitoring. If not, kill the cache project.

### When to invalidate cache

Invalidate immediately (do NOT wait for TTL) when:
- Corpus changes (recipe temperature corrected 425°F → 375°F). Three patterns: manual flush on deploy, versioned cache keys, or chunk-id-tagged surgical invalidation.
- Embedding model swap (cosine score scale moves; old hits become meaningless).
- False-positive rate spike from the daily spot-check.

For TTL-only invalidation, users get the OLD WRONG answer for the entire TTL window. Recipe app: ruined food. Medical: dangerous advice. Legal: malpractice exposure.

---

## 6. Cross-lesson dependencies

Lesson 10 builds on every previous lesson. None of these primitives stand alone.

- **Lesson 1 — cosine similarity.** Both the cache and the drift detector compute cosine in embedding space. Same math, different application.
- **Lesson 2 — Chroma persistence.** The cache is a Chroma collection with `hnsw:space: cosine`. Same `PersistentClient` pattern; different metadata schema.
- **Lesson 3 — chunking.** The drift reference is the mean of chunk embeddings (and that's exactly where the asymmetry trap comes from — see §3).
- **Lesson 4 — embedding models.** Threshold tuning is model-specific because each model's training (InfoNCE temperature, hard-negative mining) compresses cosine into different fractions of [0, 1].
- **Lesson 5 — hybrid retrieval (BM25 + dense).** The pipeline being wrapped by cache/trace/drift is hybrid retrieval; mean uncached latency 5.5-6.3s comes from this stack.
- **Lesson 6 — cross-encoder + listwise rerank.** The expensive part of the uncached path; biggest target for caching savings.
- **Lesson 7 — HyDE / query transformation.** The "embed each query through a hypothetical-answer prompt before drift measurement" fix for reference-signal asymmetry comes from lesson 7.
- **Lesson 8 — golden set construction.** The CI gate's input. Quality of the gate ceiling-bounded by quality of the golden set.
- **Lesson 9 — RAGAS faithfulness + same-family-circularity.** The metric the gate SHOULD use (lesson 10 ships a cheaper `claim_overlap` heuristic for demo purposes). Same-family-circularity applies to shadow eval too: cross-family judge required.

---

## 7. Glossary (consolidated)

Plain-English first; technical second. Pulled from every Gloss block in `learnings.md` and `lesson.md`, deduplicated.

**Operational metaphors**

- **shell** — protective outer layer. *Here:* the wrapper of operational code (cache, trace, drift, gate) sitting around the pipeline.
- **gate** — a barrier you can open or close. *Here:* code that decides yes/no on a numeric threshold and blocks deploys.
- **bouncer** — club doorman who decides who gets in. *Here:* the CI gate.
- **floor / ceiling** — minimum acceptable / maximum acceptable bounds.
- **tripwire** — wire stretched across a path that triggers an alarm. *Here:* automated signal to investigate; not auto-fix.
- **firefighter** — the thing that goes in and ACTS. Drift detectors are NOT this.
- **kill switch** — emergency-shutoff button. *Here:* a feature flag to instantly disable a candidate.
- **canary release** — miners' canary; deploy to a tiny fraction first so it dies before everything else.
- **operating system** — the layer between hardware and applications. *Here:* extended metaphor for this whole lesson.

**Failure modes**

- **regression** — going backwards. New version scoring worse than last passing version on the same test set.
- **drift** — being slowly carried off course. *Here:* gradual change in query distribution.
- **slow bleed** — wound losing blood gradually. *Here:* quality dropping a tiny amount per release; invisible release-by-release, devastating over months.
- **decay** — rotting; getting worse over time. *Here:* gradual quality drop as the world changes.
- **stale** — bread gone old. *Here:* corpus or cache that hasn't been updated.
- **leak** — fluid escaping a container. *Here:* a wrong cached answer reaching a user.
- **footgun** — gun pointed at your own foot. *Here:* a feature that looks like it works but reliably hurts you.
- **mirage** — desert illusion. *Here:* a metric improvement that doesn't survive contact with the other dimensions.
- **gotcha** — slang "got you" — hidden trap that catches you the first time.
- **theater** — a performance for show. *Here:* code that pretends to enforce a rule but doesn't actually block.

**Cache / search vocabulary**

- **cache** — squirrel's hidden store of nuts. *Here:* fast lookup of recent answers.
- **hit / miss** — landing on / missing the target.
- **threshold** — strip of wood at a doorway. *Here:* numeric bar above = hit, below = miss.
- **knob** — turnable dial. *Here:* a parameter you tune by experimentation.
- **sweet spot** — the part of a baseball bat where contact feels best.
- **decoy** — fake bird used to attract real ones. *Here:* deliberately-similar-but-different probe query.
- **recall** — the fraction of true matches your system catches.
- **precision** — the fraction of "yes" answers that are actually correct.
- **cliff** — sudden drop. *Here:* parameter point where false-positive rate jumps abruptly.
- **fall through** — passing through a hole. *Here:* request not caught by an early check; continues to the next layer.
- **scalar** — a single number. *Here:* storage backends accept simple types; lists must be serialized.
- **orthogonal** — at 90 degrees. Cosine similarity ≈ 0.
- **false positive** — false alarm; saying yes when truth is no.
- **payload** — cargo a vehicle carries. *Here:* the data stored alongside a key.
- **breadcrumbs** — bits left to retrace a path. *Here:* `chunk_ids` for citation reuse and surgical invalidation.
- **TTL** — time-to-live; how long a cache entry stays valid before expiry.
- **flavor** — variety or variant of an algorithm.
- **short-circuit** — bypass the intended path. *Here:* a cache hit jumping straight to the answer.
- **ride along** — extra fields traveling with the primary key.

**Tracing / observability**

- **span** — distance from one end to another. *Here:* one timed unit of work.
- **trace** — path or mark left behind. *Here:* the full timeline of one request.
- **flame chart** — horizontal bars stacked vertically; reveals where time goes.
- **JSONL** — JSON Lines. One JSON object per line.
- **OpenInference** — open-standard schema for LLM-app traces.
- **freemium** — free + premium hybrid pricing.
- **context manager** — Python `with` pattern; setup on entry, cleanup on exit.
- **stack** — pile you push onto and pop from in last-in-first-out order.
- **trail** — recorded breadcrumbs of an error.
- **bolt on** — attach with a bolt; add without rewriting.
- **flush** — push fluid through. *Here:* write buffered data to disk.
- **syntactic sugar** — shorter syntax that compiles to the same code, more readable.
- **boilerplate** — repetitive setup code.
- **stamp (a timestamp)** — press an ink stamp; record current time.
- **handle** — a variable referencing an object.
- **desugar** — rewrite convenient syntax into its longer explicit equivalent.

**Drift / distributions**

- **centroid** — geometric center; mean position of a set of vectors.
- **dimension** — independent measurement axis; Jina v3 = 1024 dims.
- **variance** — single number measuring how spread out values are.
- **warmup** — initial period where alerts are ignored because we don't have enough data.
- **rolling window** — most-recent N items; old items drop as new ones arrive.
- **divergence** — single number measuring how different two distributions are.
- **eviction** — being kicked out. *Here:* old item dropped from window.
- **OOD** — out-of-distribution; queries about topics the corpus has nothing to say about.
- **manifold** — curved surface with fewer dimensions than the space it sits inside (crumpled paper in 3D room).
- **uncrumple** — flatten a curved manifold into its natural lower-D shape.
- **outlier** — point far from any cluster.
- **layout artifact** — feature of the algorithm output, not the data; misleading.
- **lens** — focusing glass. *Here:* a viewing tool that brings hidden structure into focus.
- **steady state** — system has settled and is no longer changing rapidly.
- **long tail** — the wide variety of rare-individually-but-collectively-dominant queries.
- **the long tail** — same; the long thin part of a distribution far from the peak.
- **bucket** — container for grouping. *Here:* a category of test data.
- **near-duplicate / near-dup** — paraphrase that means the same thing in different words.

**Testing / rollout**

- **shadow** — dark shape that follows you. *Here:* candidate pipeline tracking real traffic without affecting it.
- **shadow traffic** — copy of production requests sent to a candidate.
- **fire-and-forget** — send it off and don't wait. *Here:* async task with no result-blocking.
- **rung** — step on a ladder. *Here:* one stage in cheap-and-fake → expensive-and-true.
- **graduate to** — move up to the next level.
- **conjunctive** — joined with AND; every clause must be true.
- **break-even** — point where revenue equals cost.
- **ship (verb)** — deploy a new version to production users.
- **ratchet / ratchets back** — one-way mechanism preventing backward motion.
- **swap** — improving on metric A while getting worse on B; net-zero or negative.
- **multi-tenant** — multiple renters in one building. *Here:* one deployment serving multiple customers with isolation.
- **trend file** — record of trend over time.
- **diagnostics** — medical examination findings.
- **nerf** — secretly degrade a paid model's quality (gaming term turned ML term).
- **trajectory** — path of a thrown object. *Here:* path of a metric over time.
- **invoice math** — actual numbers from the provider's billing page, vs estimates.
- **end-to-end** — from one end to the other.
- **latency budget** — money set aside for an expense. *Here:* max time a request can take.

**Test-engineering vocabulary**

- **collect (pytest)** — discovery phase where pytest imports test files first.
- **stub** — fragment left after cutting. *Here:* function with the right signature but no logic.
- **explode on tiny input differences** — hash avalanche effect.
- **avalanche effect** — small disturbance triggering huge cascade. *Here:* hash function 1-bit input change produces ~50% output change.
- **tainted counter** — contaminated measurement; every decision based on it is wrong.

**Misc**

- **conductor / orchestra** — code coordinating several independent components.
- **mock** — fake stand-in returning fixed values.
- **wired up** — passing references so modules can talk to each other.
- **baseline** — starting reference point.
- **batch** — group processed together.
- **edge** — the entry point of a system; "wrap at the edge" puts cross-cutting concerns there.
- **callback** — function passed in to be called at a specific moment.
- **checkpoint** — periodic point where we measure something.
- **cross-cutting** — concern that touches many parts of a system.
- **out-of-the-box** — works immediately after unboxing.
- **blast radius** — area of damage from an explosion.
- **CTA** — call to action; the button asking the user to do something.
- **mismatch** — things that don't fit together.
- **haywire** — tangled wire from a hay-baling machine. *Here:* erratic / nonsense values.
- **plug straight in** — connects without an adapter.
- **wrapping** — outer layer enclosing something. *Here:* outer `[...]` brackets of a JSON document.
- **structural commitment** — load-bearing decision you can't easily undo.
- **streaming-friendly** — works with code that reads/writes piece-by-piece.
- **ceiling** — top of a room; max value (1.0 for cosine).
- **band** — strip; operating range a model tends to produce.
- **packed / compressed** — squeezed into less space; scores crammed into a narrow slice.
- **headline benefit** — most prominent advantage; the result you'd lead with.
- **apples to apples** — fair comparison between two like things.
- **crash through** — break past a barrier; query crossing the threshold that shouldn't have.

---

## 8. What you built

### `lesson-10/agent-1/` — the production-shell reference project

| Module | Role |
|--------|------|
| `agent-1/main.py` | Conductor; wires cache + trace + drift + replay together |
| `agent-1/cache.py` | SemanticCache: Chroma-backed cosine cache with threshold knob |
| `agent-1/trace.py` | TraceLogger + Span context manager; OpenInference JSONL output |
| `agent-1/drift.py` | DriftDetector: rolling-window centroid vs reference centroid |
| `agent-1/ci_eval.py` | Floor + tolerance gate with trend-file ratcheting |
| `agent-1/traffic.py` | Replay engine + ReplayMetrics |
| `agent-1/pipeline.py` | Slim wrapper around lesson-9 pipeline |
| `agent-1/data/traffic_replay.json` | 100-query stream: 60 novel / 30 near-dup / 10 OOD |
| `agent-1/tests/` | 13 smoke tests, pass without network |
| `agent-1/traces.jsonl` | Output spans from a real run |
| `agent-1/evals/` | Trend-file directory |

### `lesson-10/user-1/` — the deployable-service challenge

| File | Role |
|------|------|
| `user-1/main.py` | Solution conductor |
| `user-1/cache.py` | SemanticCache implementation |
| `user-1/observe.py` | TraceLogger (renamed from `trace.py` to avoid stdlib clash) |
| `user-1/ci_eval.py` | Floor + tolerance gate |
| `user-1/pipeline.py` | Pipeline wrapper |
| `user-1/traffic.py` | Replay |
| `user-1/tests/test_main.py` | 11 tests, each protecting one production property |
| `user-1/postmortem.md` | First-run reflection |
| `user-1/REVIEW.md` | Self-review notes |

---

## 9. Where to go next

Five concrete moves, ordered by ROI:

1. **Install Phoenix locally and pipe `traces.jsonl` into it.** `pip install arize-phoenix`, run as Docker, point ingestion at the JSONL file. Get a flame-chart UI plus UMAP visualizations of your embedding space — the visual answer to "is my retrieval pulling weird chunks?".
2. **Replace `claim_overlap` with real RAGAS faithfulness in the gate.** Same gate logic from `agent-1/ci_eval.py:96-172`; swap the metric. Use a cross-family judge to avoid same-family-circularity from lesson 9.
3. **Build per-tenant cache namespaces.** `collection_name = f"q_cache_{tenant_id}"` in `SemanticCache.__init__`. Run multi-tenant evals; verify tenant A's cache never serves tenant B's data.
4. **Wire `ci_eval.py` into a real GitHub Actions workflow.** Block PRs on regression. Push the trend-file directory to S3 with versioning so it survives runner recycling.
5. **Add a cost-tracking dashboard.** Streamlit or Grafana reading `evals/*.json` and (future) per-trace cost attributes. Plot aggregate score, p95 latency, cost-per-query over time. The slope is decay diagnostics.

Stretch: implement HyDE-style query→hypothetical-answer transformation (lesson 7) before drift measurement to fix the reference-signal asymmetry without rebuilding the reference centroid.

---

> *"If a cache hit means doing the work again, it isn't really a cache."*

> *"Faithfulness floor + regression tolerance — neither alone is enough. Floor catches one-shot disasters; tolerance catches slow bleed."*

You now know what the dashboard, the warning lights, the seatbelt, and the inspection sticker look like — and you have a working version of all of them.
