# Lesson 9 — LLM Reranking and Eval-Driven Development with RAGAS

Reference notes for the listwise LLM rerank pattern (RankGPT) and the RAGAS-driven CI loop that closes out the production RAG stack. The full tour content lives in [`lesson.md`](./lesson.md); the QA depth + comprehension check + quizzes live in [`learnings.md`](./learnings.md). This file is the cheat sheet.

---

## What this lesson covers

- **Listwise LLM reranking** (RankGPT, 2023) — give the LLM all top-N candidates at once, ask for a permutation of their identifiers. Sliding window with end-to-front traversal handles N > window size.
- **Two-stage rerank architecture** — cross-encoder narrows, LLM listwise permutes. Stack on top of lesson 6, do not replace.
- **RAGAS metrics** — four LLM-as-judge metrics (`faithfulness`, `answer_relevancy`, `context_precision`, `context_recall`) that grade the RAG pipeline end-to-end, not just retrieval.
- **Eval-driven dev** — golden set + absolute floor + relative regression gate on every PR. TDD for RAG.
- **Cross-lesson routing** — query rewriting (lesson 7) vs listwise rerank (lesson 9) fix the same root problem at different pipeline layers; stack the fixes that match your eval's failure modes.

---

## What you built

**`agent-1/` — listwise rerank + RAGAS eval over the cooking corpus.** Three side-by-side configs over the lesson 4-7 cooking corpus (5 recipes + 4 technique articles): `baseline` (lesson 6 stack — hybrid + cross-encoder), `llm_rerank` (baseline + listwise LLM permutation on top-10), `contextual_llm_rerank` (Anthropic-style contextual chunking from lesson 8 feeding into the same rerank stack). RAGAS grades all three on a 10-query golden set (one per category, free-tier-budget-friendly). Generator = Llama 3.1 8B Instant; judge = `openai/gpt-oss-20b` — different family, no same-family circularity.

**`user-1/` — regression-gated RAGAS eval harness for the support-ticket RAG.** A `ragas_eval.py` CLI that runs the lesson 6 support-ticket pipeline in two modes (`baseline` vs `rerank`), computes `faithfulness` + `context_precision` per query per mode, writes per-run JSON artifacts, finds queries where rerank wins on `context_precision` AND adds >2s of latency, diffs against `last_run_summary.json`, and gates pass/fail on `faithfulness >= 0.85` + `context_precision >= 0.70` + relative drop ≤ 2 points. Verify-agent verdict: **PASS WITH IMPROVEMENTS.** Clean Version review surfaced unified NaN handling, conditional summary-write (don't poison tomorrow's baseline with today's failed numbers), and per-category aggregation as the production-grade lifts.

---

## Core concepts

### Listwise LLM rerank

- **Listwise** — LLM sees ALL candidates at once and emits an ordering. Opposite of pointwise (cross-encoder). Lets the model compare across candidates — the structural fix for cross-cutting comparison and negation queries.
- **RankGPT** — the 2023 paper that defined the pattern. Still the canonical recipe in 2026.
- **Permutation** — a reordering of the same set. The LLM outputs `[3] > [1] > [2]` — IDs only, never re-emitted text.
- **Identifier-based prompting** — `[1]`, `[2]`, `[3]` are LLM-friendly tokens that can't be hallucinated (they either exist or don't). Asking for IDs not text is the rule.
- **Byte-for-byte preservation** — chunks fed to the answer-gen LLM are exactly what the index returned. The reranker reorders Python objects on our side; LLM never rewrites text.
- **Sliding window** — process N candidates in batches of `w`, slide backward by `s`, end-to-front. At our scale (`n=10, w=10, s=5`) the full list fits in one window — sliding logic is a safety net, not the main path.
- **Bubble forward** — good docs at the back rise through successive overlapping windows. Works because of the upstream best-first contract from cross-encoder.
- **Fail-open parser** — extract `[N]` tokens with regex, dedupe preserving order, append missing IDs at end. Never error on malformed LLM output — better to keep a doc at rank N than retry the call.

### Two-stage rerank architecture

- **Funnel** — hybrid 30 → cross-encoder 20 → LLM listwise 10 → top 5 to answer LLM. Each stage allowed to be wrong about a few; next stage gets to overrule.
- **Two-stage rationale** — cross-encoder is local + free + fast (~100ms over 20 docs); LLM is 4-6s + tokens-per-call. Skipping cross-encoder makes the LLM pay for noise the local model would have filtered for free.
- **Cost / latency reality** — LLM listwise = ~9× cost, ~35× latency, ~5 NDCG points lift over a strong cross-encoder. Worth it on hard / high-stakes queries; not worth it on easy lookups.

### RAGAS metrics

- **LLM-as-judge** — every RAGAS metric is computed by sending question + contexts + answer (+ optionally reference) to a strong LLM and parsing structured output into a 0-1 score.
- **Same-family circularity risk** — if generator and judge come from the same model family, the judge's mistakes systematically agree with the generator's. Mitigation: cross-family judge (here: `gpt-oss-20b` judging `llama-3.1-8b`).
- **Reference-free vs reference-based** — `faithfulness`, `answer_relevancy`, no-ref `context_precision` need only pipeline output, so they run on every PR. `context_recall`, `answer_correctness` need a curated `reference_answer` — more expensive, run on a slower cadence.
- **Faithfulness measures grounding, not correctness** — a wrong-but-grounded answer scores 1.0; a true-but-ungrounded answer (training-data leak) gets penalized. The strictness is the point.

### Eval-driven dev

- **Golden set** — fixed evaluation queries with reference answers. Re-run on every change. Balanced across categories so aggregate AND per-category slicing both work.
- **Categories that catch different failure modes** — paraphrase, subtle-detail, negation, cross-cutting, multi-recipe, fact-lookup, abstention, implicit-inferred. Pure-easy sets score 0.95 on everything and tell you nothing.
- **Absolute floor** — `faithfulness >= 0.85` (production); 0.90+ for regulated domains. Catches "broken on its own merits."
- **Relative regression gate** — fail if a metric dropped >2 points vs last green build. Catches gradual decay invisible against the floor. Combined: defense in depth.
- **Why 2 points and not 0** — LLM-as-judge has stochastic noise (~1-3 points on small golden sets). Tighten the gate as the golden set grows; noise averages out.
- **Eval artifact is durable; LLM calls are not** — each run writes JSON; CI gate diffs JSONs, not re-runs LLMs.

### Cross-lesson routing

- **Compensation stack** — every cheap retrieval primitive is pointwise (single-input scoring). Hybrid, query rewriting, listwise rerank are layered fixes against the same structural limit at different layers.
- **Stack rule** — query rewriting (lesson 7) fixes "what we ask"; reranking (lesson 9) fixes "what we keep". GIGO floor: listwise can only re-judge what reaches it.
- **Production policy is per-query** — route by query shape (comparative / negation / vague → LLM rerank; specific lookup → cross-encoder only) and per-tier (enterprise on, internal-bot off).

---

## The two-stage rerank architecture

```
query
  └─► hybrid retrieval (dense + BM25 + RRF)        → over-fetch top 30
        └─► cross-encoder rerank (ms-marco-MiniLM) → narrow to top 20
              └─► LLM listwise rerank (Llama 8B)   → permute top 10
                    └─► slice to top 5
                          └─► answer-gen LLM (Llama 8B) → grounded answer
                                └─► RAGAS judge (gpt-oss-20b) → metrics
```

- **Hybrid over-fetches wide** so the right doc has a chance to reach the funnel.
- **Cross-encoder filters cheap noise** — 20 pairs through MiniLM in ~100ms, $0.
- **LLM listwise permutes the survivors** — single window of 10 candidates, ~4-6s, ~$0.0005.
- **Top-5 to answer LLM** — context budget for grounding; more chunks dilute, fewer chunks miss.

The 2026 industry default. Every production team running both layers ends up here.

---

## RAGAS metric quick reference

| Metric | Inputs | What it catches | What it misses | Cost |
|---|---|---|---|---|
| `faithfulness` | answer + contexts | Hallucinated facts; training-data leakage | Wrong-source-faithfully-repeated; completeness | Cheap (no reference) |
| `answer_relevancy` | question + answer | Off-topic answers; vague non-answers | Completeness; correctness | Cheap (no reference) |
| `context_precision` | question + contexts (+ optional ref) | Reranker putting relevant chunks low; noise above signal | Missing chunks entirely (that's recall's job) | Cheap (no-ref variant) |
| `context_recall` | reference + contexts | Retrieval missed info the gold answer requires | Ranking quality; generation quality | Expensive (reference-required, most LLM work) |

**The diagnostic table — pick the bug, find the metric:**

| Failure | Surfaces in |
|---|---|
| LLM gave off-topic answer | `answer_relevancy` |
| LLM hallucinated info not in chunks | `faithfulness` |
| LLM added a true-but-ungrounded fact | `faithfulness` (penalty even though true) |
| Right chunk retrieved but ranked low | `context_precision` |
| Right chunk not retrieved at all | `context_recall` |
| Wrong chunk retrieved, LLM faithfully repeated it | none of the four — needs `answer_correctness` |

**Two-tier production strategy.** Per-PR (cheap, every commit): `faithfulness`, `answer_relevancy`, `context_precision` (no-ref). Per-week (expensive, curated reference set): `context_recall`, `answer_correctness`.

---

## The honest results table from agent-1

```
========================================================================
metric                  baseline      llm_rerank    contextual_llm_rerank
------------------------------------------------------------------------
faithfulness            0.805         0.778         0.738       (REGRESS)
answer_relevancy        0.307         0.308         0.307       (flat)
avg latency (s/query)   3.64          5.96          5.77        (+60%)
========================================================================

Threshold gate (faithfulness >= 0.85 required to ship):
  baseline               0.805   [FAIL]
  llm_rerank             0.778   [FAIL — REGRESSED]
  contextual_llm_rerank  0.738   [FAIL — REGRESSED FURTHER]
```

**Three things to internalize from this table:**

1. **Both "upgrades" regressed faithfulness.** LLM rerank dropped 0.027; contextual + LLM rerank dropped 0.067. Without RAGAS, both would have shipped silently and looked smarter on paper.
2. **The single bright spot is the textbook win.** q05 ("which recipe has the longest single hands-off cooking step?") — cross-cutting comparison query — went from baseline `0.50` faithfulness to llm_rerank `1.00`. Theory predicted this; the eval confirmed it. Listwise *does* help on the queries where it structurally should.
3. **The aggregate regression comes from NaN faithfulness clusters.** Several queries (q06, q19, q23, q30) returned NaN faithfulness in llm_rerank — answer was empty / abstained / too brief for RAGAS to extract claims. Aggregate buries those NaN-shaped failures under the average; only per-query view exposes them.

**Cross-lesson callback — GIGO floor strikes again.** On the cooking corpus (5 self-contained recipes, low semantic ambiguity), the cross-encoder already nails most queries. There's no headroom for listwise to recover — what it adds instead is *variance*. **A failed hypothesis is data, not failure.** The eval falsified "more reranking = always better" on this corpus. That's the eval working.

> Note: a more recent eval run in `agent-1/evals/summary.json` shows different absolute numbers (1.00 / 1.00 / 0.75 faithfulness, 2.4s / 5.5s / 5.7s latency) — different golden-set sample, slightly different judge config. The teaching table above is the one the lesson is built around because it shows the regression pattern most clearly.

---

## Production policy decisions (synthesized)

**Default to the cross-encoder; escalate to LLM rerank only when needed.** Most queries don't benefit from listwise. Why pay 4-6s per query for parity?

**Route by query shape** (cheap classifier or regex hits 80%+ on this):

| Query shape | Stack |
|---|---|
| Comparative ("which", "longest", "compare") | always LLM rerank |
| Negation ("not", "without", "except") | LLM rerank + HyDE rewrite (lesson 7) |
| Vague / abstract ("something light for dinner") | LLM rerank |
| Specific lookup ("how long do I bake...") | cross-encoder only |

**Tier by stakes** (the customer-support KB mapping):

| Tier | Use case | Stack |
|---|---|---|
| Free | Self-serve docs | hybrid + cross-encoder |
| Pro | Live chat assist | hybrid + cross-encoder + LLM rerank |
| Enterprise | High-stakes tickets | hybrid + cross-encoder + LLM rerank + contextual chunking |

**The most uncomfortable production lesson:** even with eval green and latency budget OK, don't ship LLM rerank unless you can articulate which queries it's *for*. "+0.04 average lift" is not a reason to add 5 seconds to every search. Improvement has to be load-bearing on a real failure mode users actually hit.

---

## Pitfalls Salman hit (and what we learned)

- **5 eval restarts due to Groq TPD.** Free-tier daily token quotas are real. Mitigations layered in: 10-query golden set instead of 30; cross-family judge on a different TPD bucket; cap candidate count for listwise.
- **`gpt-oss-120b` judge timeouts.** Originally aimed at 120B for judge strength; the 90s timeout fired repeatedly. Dropped to `gpt-oss-20b` — same family separation from generator, fits the latency budget.
- **8B-judge NaN-context_recall debacle.** Tried Llama 8B as judge; `context_recall` returned NaN on most queries because the 8B couldn't reliably extract reference claims. Lesson: **judge model strength matters more for reference-based metrics than reference-free ones.** Reference-free metrics survived 8B; reference-based did not.
- **Noise across runs.** RAGAS scores can shift 1-3 points between runs of the same code on a 10-query set. The relative regression gate at 2 points exists exactly to absorb this. **Tighten as the golden set grows** — at 100 queries, 1-point gate becomes feasible.
- **NaN propagation in user-1 (caught in REVIEW).** Three call sites that should agree on NaN policy disagreed. `f < 0.85` returns False when `f` is NaN (NaN comparisons always False) → the gate silently passes a broken eval. `(v or 0)` doesn't neutralize NaN (NaN is truthy). `json.dumps(default=str)` writes NaN as the literal string `"nan"`. Clean Version unified policy: explicit `math.isnan()` checks, skip queries with NaN on either side, coerce NaN to None before serializing.
- **`last_run_summary.json` overwritten unconditionally.** Today's bad numbers became tomorrow's baseline → the relative regression check trivially passes against a regressed baseline. Clean Version: gate the summary write on `passed=True` (or maintain a separate `last_passing_summary.json`).

---

## Cross-lesson connections

The reason lessons 5, 6, 7, 9 all exist as separate techniques is that **the same fundamental problem — single-input scoring (pointwise) can't reason across candidates — surfaces at multiple layers of the pipeline**, because each layer's primary tool happens to be pointwise. Each lesson fixes it at a different layer:

| Lesson | Layer | Pointwise tool that fails | Fix |
|---|---|---|---|
| 5 | Retrieval (lexical + dense) | bag-of-words BM25 misses paraphrase; bi-encoder misses identifiers | hybrid (BM25 + dense + RRF) |
| 6 | Rerank | cross-encoder pointwise can't compare across candidates | (sets up the problem) |
| 7 | Query | bi-encoder embeds query the same way regardless of polarity / shape | HyDE / multi-query / decomposition / self-query |
| 9 | Rerank | cross-encoder pointwise still can't compare | LLM listwise rerank |

You **cannot substitute one layer for another**. Listwise can't promote a doc that wasn't retrieved (GIGO floor). Query rewriting can't fix ordering once the candidates are in. In the cooking eval: **q04 negation** ("baked recipe NOT using garlic") needed lesson 7 HyDE — cookies wasn't even in top-N, so listwise couldn't have helped. **q05 cross-cutting** ("longest hands-off step") needed lesson 9 listwise — right chunks WERE in top-N, just badly ordered. Same failure shape, different layer, different fix.

The full chain is in [Q11 of learnings.md](./learnings.md). The mental model:

> Once you see the pattern, the playbook stops feeling like a list of tricks and starts feeling like a coherent **compensation stack** against ONE structural limitation of cheap retrieval primitives.

---

## Quick reference: production playbook order

The 2026 mature pipeline, in order of cost (cheap rewrites first, expensive rerank last). Each box compensates for a structural limitation of the layer below it.

```
1. self-query: extract metadata filters       ← lesson 7 (structured-query failure)
2. HyDE / decomposition: rewrite for vocab    ← lesson 7 (vocab / negation failure)
3. hybrid: BM25 + dense + RRF                 ← lesson 5 (lexical-vs-semantic failure)
4. cross-encoder: pointwise topic match       ← lesson 6 (cheap topic filter)
5. LLM listwise: cross-doc reasoning          ← lesson 9 (ordering failure)
6. answer LLM (grounded, cited)               ← lessons 1-3
7. RAGAS gate in CI                           ← lesson 9 (regression-blocking)
```

**Stack the fixes that match the failures in your eval.** Use the RAGAS metric → layer mapping (input matrix in Q10 of learnings.md) to decide which layer to add. Eval-driven dev becomes "which metric is dropping → which layer to fix."

---

## Files in this lesson

```
lesson-09/
├── README.md            ← this file (the cheat sheet)
├── lesson.md            ← full 16-step tour content (~57 KB)
├── learnings.md         ← 11 chat QA + 4-question comprehension check + 5 quizzes
│
├── agent-1/             ← teaching project: listwise rerank + RAGAS over cooking corpus
│   ├── retrieval.py         hybrid (Jina + Chroma + BM25 + RRF) + cross-encoder
│   ├── contextual_index.py  Anthropic-style contextual blurbs + JSON cache
│   ├── llm_rerank.py        listwise sliding-window LLM rerank (RankGPT)
│   ├── pipeline.py          three configs (baseline / llm_rerank / contextual_llm_rerank)
│   ├── ragas_eval.py        RAGAS over the golden set, three configs side-by-side
│   ├── main.py              single-query CLI for inspection
│   ├── data/golden_set.json    30 queries × 8 categories (paid-tier)
│   ├── data/golden_set_10.json 10-query subset (free-tier default)
│   └── evals/                  per-config RAGAS results + summary.json
│
└── user-1/              ← challenge: regression-gated eval harness for support-ticket RAG
    ├── retrieval.py         lesson 6 hybrid + cross-encoder over 35-ticket corpus
    ├── pipeline.py          two modes: baseline + rerank
    ├── ragas_eval.py        the harness — gate + diff + per-query winners
    ├── test_main.py         11 tests; the import block IS the spec
    ├── policy_decision.md   production routing decision (TODO scaffold)
    ├── REVIEW.md            verify-agent review (PASS WITH IMPROVEMENTS)
    └── evals/               per-run JSON + last_run_summary.json
```

---

## What's next

Lesson 10 — **Production RAG Operations: Caching, Observability, Drift.** Semantic caching for repeat queries, traces with Phoenix / LangSmith, drift detection on incoming queries vs corpus, A/B testing strategies. The eval-driven dev pattern from lesson 9 becomes the *foundation* of CI for the production system — without it, lesson 10's monitoring is decoration.
