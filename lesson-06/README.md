# Lesson 6 — Reranking: The Cross-Encoder Layer

Lesson 5 closed with hybrid retrieval (BM25 + dense + RRF) hitting MRR 1.0 on the easy queries — and still leaking on paraphrased questions, near-duplicates, and adversarial wording. Lesson 6 plugs that leak with a **second stage**: a slow-but-accurate model that reads each `(query, doc)` together and returns one calibrated-or-raw relevance score. Under the hood it is almost always a **cross-encoder**. The lesson teaches the bi-encoder vs cross-encoder split, the two-stage retrieval architecture, the 2026 reranker landscape, the calibrated-vs-raw distinction (and why it costs 8× more to get honest scores), how BCE training shapes a reranker, and three engineered queries that show every possible reranker outcome — win, neutral, GIGO. The surprising twist: on the user-1 cooking corpus, the reranker **regressed** by −0.097 MRR vs hybrid. The eval did its job, falsifying a "should-help" hypothesis before deployment. The mindset to take away: **a failed hypothesis is data. Treat it that way.**

---

## 1. The core mental shift — bi-encoder vs cross-encoder

This is THE distinction the lesson is built on. Everything downstream depends on getting this right.

### Bi-encoder (lessons 1–5)

Two islands with a bridge between them. The query lives on one island, the doc on the other. To compare them, you embed each side independently and measure the bridge — cosine similarity.

```text
vec_q   = embed(query)      # one pass through the model
vec_d_i = embed(doc_i)      # one pass per doc, done ONCE at ingest time
score   = cosine(vec_q, vec_d_i)
```

Two properties fall out:

1. **Doc vectors are pre-indexable.** Embed the corpus once, store every `vec_d_i` in Chroma forever. At query time you only embed the query; HNSW handles the rest in sub-linear time.
2. **Query and doc never see each other's tokens.** Each side is encoded in isolation. The doc vector has to summarize "everything anyone might ever ask about me" before the actual question shows up. That's lossy compression — and the lossy compression is the **ceiling** of bi-encoder quality.

Bi-encoders are FAST, SCALABLE, LOSSY. For million-doc first-stage retrieval, nothing else has the recall-per-millisecond.

### Cross-encoder (lesson 6)

Query and doc go through the model **together**, as one packed input. There is no separate "query vector" and "doc vector" — there's one joint representation, and one scalar score at the end.

```text
bi-encoder:    vec_q = f(query)        vec_d = f(doc)    score = cosine(vec_q, vec_d)
cross-encoder: score = g(query, doc)   # [CLS] query [SEP] doc [SEP] — one forward pass
```

Inside the transformer, **every token attends to every other token**. A query token can attend to a doc token and vice versa. The model learns things like:

> "but not crash" in the query attends to "memory allocation failure" in the doc → contradict, down-weight.
> "but not crash" in the query attends to "memory usage stays flat" in the doc → align, up-weight.

That joint attention is what saves Query A in the demo. It's also why a cross-encoder cannot be pre-indexed — its score depends on **both** inputs at the same time. There is no per-doc summary you can store.

### Concrete example — the cake test

Query = `"bake lasagna"`, Doc = `"preheat to 375 then assemble noodles and cheese"`.

- Bi-encoder sees two cooking vectors that are semantically close but lacks a direct word match for "bake." It might rank a generic recipe higher because the cosine is closer.
- Cross-encoder's attention can learn "preheat to 375" IS baking, "assemble noodles and cheese" IS the lasagna — because it reads both strings simultaneously and forms that link inside the model.

**Output shape**: cross-encoder gives one scalar per pair. Not two vectors, not a distance — a relevance score.

---

## 2. The two-stage retrieval architecture

Because a cross-encoder must compute per query, it is **never** the first stage. Napkin math:

```text
1,000,000 docs × 100 ms per pair = 27.8 hours per query
```

So every production cross-encoder lives BEHIND a fast retriever, scoring a small candidate set. The pipeline:

```text
                   stage 1 (wide, fast)        stage 2 (narrow, precise)
  query ──► BM25 + dense + RRF ──► top 15 ──► cross-encoder ──► top 5 ──► LLM
                  full corpus                     15 pairs            answer
                    O(N)                        O(candidates)
```

The metaphor is a **funnel**:
- **Mouth (wide):** RECALL — make sure the right answer is somewhere in the top 15.
- **Neck (narrow):** PRECISION — put the right answer at rank 1 of the final 5.

`RERANK_CANDIDATES = 15` is the main knob. Smaller (5–10) is cheaper but risks GIGO (right doc at rank 8 never reaches the reranker). Larger (50–100) is more thorough but each extra candidate is another forward pass.

### Bounded cost — the property that makes this scale

Reranker cost is `O(N_candidates × forward_pass)`, **NOT** `O(corpus_size)`. Grow the corpus from 30 tickets to 30 million docs and the reranker's contribution does not change — it still only sees 15 candidates. The first-stage retriever absorbs the corpus growth (HNSW for dense, inverted index for BM25). The reranker's budget is **insulated** from corpus scale.

Empirical 2026 baseline for production RAG: hybrid + rerank gives **+25–40% precision** for **+50–400 ms latency** depending on which reranker.

> **Reranker is a refiner, not a fixer.**

**Gloss**
- **funnel** — wide top, narrow bottom. Technical: pipeline that over-retrieves for recall then filters for precision.
- **bounded cost** — has a hard ceiling. Technical: cost is independent of corpus size.
- **GIGO** — Garbage In, Garbage Out. Technical: a model's output quality is bounded by its input quality.
- **forward pass** — one full trip through the network, input to output. Technical: one execution producing one prediction.

---

## 3. The 2026 reranker landscape

| Reranker | Strength | Latency (p95) | Cost / 1k | Calibrated? |
|---|---|---|---|---|
| **Cohere Rerank 4 Pro** | 1627 ELO. Top of public leaderboards. 32K context. | ~210 ms | $2.40 | Yes |
| **Voyage Rerank 2.5** | Near-Cohere quality at ~2× the speed. Production sweet spot. | ~110 ms | mid | Partial |
| **Jina Reranker v2** | 100+ languages. Cheap. The value pick. (Used in this lesson.) | ~110 ms | $0.30 | No |
| **BGE-reranker-v2-m3** | Open-source champion, Apache 2.0. Self-host on your GPU. | 50–100 ms (GPU) / ~350 ms (CPU) | free + infra | No |
| **ms-marco-MiniLM-L-6-v2** | Tiny, CPU-friendly, English-only. Prototyping. (Used locally.) | ~130 ms / 16 pairs (CPU) | free + infra | No |
| **Qwen3-Reranker** (0.6B / 4B / 8B) | 2026 open-source contender. Size-tiered to fit your GPU budget. | depends on size | free + infra | No |
| **ZeroEntropy zerank-2** | ~40× cheaper than Cohere. Calibrated. Cross-lingual. Newer, less battle-tested. | ~150 ms | very low | Yes |

### Pick by use case

- **Prototyping / learning** → ms-marco-MiniLM or Jina v2.
- **Production, English, max accuracy, cost not the constraint** → Cohere Rerank 4 Pro.
- **Production, mixed languages, need fast** → Voyage 2.5 or Jina v2.
- **Air-gapped / no-vendor-lock / data sovereignty** → self-host BGE-v2-m3 or Qwen3.
- **Need a reliable abstain rule (`if top < 0.3: refuse`)** → Cohere 4 Pro or ZeroEntropy.

The one capability jump that gets interesting in 2026 is **calibration** — it lets the system know when to shut up. That matters more for production RAG than another 2% MRR on easy queries.

---

## 4. Calibrated vs raw scores — THE concept of the lesson

> **The number is real either way. Calibration is about whether you can trust what the number means across different queries.**

### The weather forecaster analogy

A weatherman says "70% chance of rain" every day for 100 days. **Was he honest?**

Look at what actually happened:
- It rained on ~70 days → **calibrated**. The number matched reality.
- It rained on 95 days → **under-confident**.
- It rained on 30 days → **over-confident**.

Repeat at every score level. "Of all days he said 90%, did it rain on ~90%?" Pass at every level → perfectly calibrated.

**Calibration = does the number you say match the long-run frequency of what actually happens?**

Now map onto a reranker. The reranker is the weatherman. The "weather event" is "is this `(query, doc)` pair actually relevant?" To check calibration at score 0.70:

1. Collect every pair the reranker scored at ~0.70.
2. Have humans / labels judge: was it actually relevant?
3. Compute the fraction.

7 of 10 relevant → calibrated at 0.70. 3 of 10 → over-confident at 0.70 (the 0.70 lies — it really means 30%). Plot predicted score vs observed frequency across all buckets and you get a **reliability diagram**; the diagonal `y = x` is perfect calibration. Total deviation from the diagonal = **expected calibration error (ECE)**.

### Concrete worked example from this lesson's run

Looking at Jina's output for the three engineered queries:
- Query A (reranker WIN): top 0.643, gap to next 0.293.
- Query B (reranker NEUTRAL): top 0.931, gap to next 0.161.
- Query C (GIGO): top 0.043, all clustered near zero.

If Jina were calibrated, `if top < 0.3: abstain` would correctly answer A and B and refuse C. On this 3-query run it does. But across 10K queries you'd find queries where Jina scores a clearly-irrelevant doc at 0.55 and a clearly-relevant doc at 0.25. The threshold misfires. That's "uncalibrated" in practice.

### Reranker output formats

| Reranker | Output range | Calibrated? | What you can do |
|---|---|---|---|
| ms-marco-MiniLM (local) | raw logit (signed, unbounded) | No | Ranks, Platt, score-gap rules |
| Jina Reranker v2 (API) | [0, 1] sigmoid'd | No | Same, friendlier range |
| Cohere Rerank 4 Pro | [0, 1] | Yes | Threshold directly |
| ZeroEntropy zerank-2 | [0, 1] | Yes | Threshold directly |
| BGE-reranker-v2-m3 | raw logit | No | Sigmoid + post-hoc calibrate |

### Why calibration ⊥ ranking quality

Calibration relabels scores with honest probabilities. It does NOT change the order. A reranker can be:

- Calibrated + wrong-ordering (e.g., Cohere on a cross-cutting query)
- Uncalibrated + right-ordering (Jina on most easy queries)
- Calibrated + right-ordering (the dream — what you pay for)
- Uncalibrated + wrong-ordering (Jina on negation/cross-cutting)

> **Calibration ⊥ ranking quality.**

Calibration tells you WHEN TO ABSTAIN. It doesn't help you pick a better top-1.

**Gloss**
- **calibrated score** — score whose absolute value matches empirical probability across queries. Technical: 0.7 reliably means "~70% chance relevant" no matter the query.
- **uncalibrated** — score is a within-query comparator only. Technical: 0.7 ranks above 0.6 within one query but you can't compare 0.7 across queries.
- **ECE (expected calibration error)** — total deviation from the y=x reliability diagonal. Technical: the standard metric for measuring miscalibration.
- **reliability diagram** — chart of predicted score vs actual frequency. Technical: the visual diagnostic for over/under-confidence.
- **abstention** — choosing not to answer. Technical: refuse to respond when confidence is below a threshold.
- **deterministic** — same input → same output every time. Technical: scoring is deterministic; the doubt is about meaning, not computation.

---

## 5. How calibration is achieved — the 4-stage pipeline

No, the reranker is not trained on every possible `(query, doc)` pair — that's infinite. Calibration is a **statistical property of a distribution**, achieved through this production pipeline:

### Stage 1 — Pretraining

Foundation model (BERT, MiniLM, RoBERTa) trained unsupervised on web text via masked language modeling. Learns general language. Hundreds of GB, weeks of GPU time. No calibration goal yet.

### Stage 2 — Relevance fine-tuning

Add a classification head, train on labeled `(query, doc, label)` data. MS MARCO has ~530K positive pairs + millions of mined negatives. Loss = BCE if calibration matters, pairwise margin if only ranking matters. After stage 2, BCE-trained models have **rough** calibration; rarely perfect.

### Stage 3 — Post-hoc calibration on a held-out set (the magic stage)

Take 10K labeled `(query, doc, was_relevant)` triples the model never saw. Run them through the model, get raw logits, fit a tiny correction:

- **Temperature scaling** (1 parameter):
  ```
  calibrated = sigmoid(raw_logit / T)
  ```
  T > 1 softens over-confident outputs; T < 1 sharpens under-confident ones.

- **Platt scaling** (2 parameters):
  ```
  calibrated = sigmoid(a * raw_logit + b)
  ```
  Logistic regression fitting `(a, b)` to map raw → label.

- **Isotonic regression** (non-parametric): non-decreasing step function. Most flexible, more data needed.

The beauty: even though you only have 10K calibration pairs, the calibrator has only 1–2 parameters — 10K is plenty. Compare to 22M model parameters where 10K would be wildly insufficient.

### Stage 4 — Continual recalibration

Re-validate quarterly. If the domain drifts (medical → legal, English → multilingual), refit the calibrator. This is what Cohere does internally to keep Rerank 4 Pro honest long-term.

**This is what you pay for at $2.40/1k vs Jina's $0.30/1k.** You're paying for the calibration pipeline, not just the inference compute.

**Gloss**
- **post-hoc** — Latin "after this." Technical: a step bolted on AFTER training, not part of the original training loop.
- **Platt scaling** — 2-parameter logistic regression mapping raw → calibrated. Technical: `sigmoid(a * raw + b)` fit on labeled held-out data.
- **temperature scaling** — single learned scalar dividing the logit before sigmoid. Technical: `sigmoid(logit / T)`; the simplest post-hoc calibration.
- **isotonic regression** — non-decreasing step function. Technical: most flexible calibrator, needs more data than Platt.
- **distribution shift** — deployment data differs from training data. Technical: a Bing-calibrated reranker is not calibrated on your medical corpus.

---

## 6. BCE training in plain terms

Binary cross-entropy is the workhorse loss — and the reason calibration is **theoretically possible** at all.

```
BCE(y, p) = -[ y · log(p) + (1 - y) · log(1 - p) ]
```

In one line: **penalty = −log(your confidence in the correct answer).**

### Why log? The shape that brutally punishes confident-wrong predictions

| p | -log(p) |
|---|---|
| 0.99 | 0.01 |
| 0.50 | 0.69 |
| 0.10 | 2.30 |
| 0.01 | 4.61 |
| 0.001 | 6.91 |
| → 0 | → ∞ |

Confidently-wrong predictions are catastrophic. Forces the model to **hedge** — never fully commit to 0 or 1 unless training evidence overwhelmingly supports it. That hedging is what makes BCE-trained outputs feel like real probabilities. A linear penalty like `(1 − p)` would cap at 1.0 even at p = 0 — no fear of extreme confidence.

### Three angles, same answer

1. **Steepness at zero** — see table above. `−log(p) → ∞` as `p → 0`.
2. **Information theory** — `−log(p)` is the **self-information** (surprise) of an event with probability p. BCE = expected surprise under the model's distribution given true labels. Minimizing surprise = matching the true distribution = optimal coding. Shannon 1948.
3. **Maximum likelihood** — Bernoulli likelihood `P(y|p) = p^y (1−p)^(1−y)`. Take the log, negate it, you get BCE. **BCE is the negative log-likelihood of Bernoulli.** Minimizing it = MLE.

### Why BCE produces calibration in theory

Derivative `dBCE/dp = (p − y) / (p · (1 − p))` — zero **exactly when p = y**. Over a population: 1M pairs with identical features, 70% relevant. Loss-minimizing p across the population is exactly **0.7**. The model is mathematically incentivized to output empirical probability.

### Why BCE often fails to deliver calibration in practice

Three things break the theoretical guarantee:

1. **Hard negative mining** distorts the training distribution. Sampling irrelevant docs that look superficially similar to positives makes the training task harder than reality. Model over-discriminates at inference.
2. **Pairwise margin loss** replaces BCE in many production rerankers:
   ```
   loss = max(0, margin - score(q, pos) + score(q, neg))
   ```
   Optimizes ORDER, not probability. Sharper rankings, destroyed calibration.
3. **Distribution shift at deployment.** Calibration is distribution-specific.

Hence stage 3's post-hoc calibration, which is where the model actually meets reality.

**Gloss**
- **BCE / binary cross-entropy** — the standard binary classification loss. Technical: −log of model's confidence in the correct answer.
- **MLE (maximum likelihood estimation)** — pick parameters making observed data most probable. Technical: minimizing BCE = MLE for Bernoulli.
- **Bernoulli distribution** — coin flip with bias p. Technical: the underlying probability model BCE assumes.
- **logit** — raw network output before sigmoid/softmax. Technical: a real number, not a probability.
- **sigmoid** — squashes any real number into (0, 1). Technical: bounds the range, doesn't calibrate.
- **vanishing gradient** — gradients so small that learning stalls. Technical: a problem MSE+sigmoid suffers from; BCE+sigmoid avoids it.
- **hedging** — spreading your bet to limit downside. Technical: BCE forces models to avoid extreme confidence unless evidence is overwhelming.
- **hard negatives** — irrelevant docs that look superficially relevant. Technical: high keyword overlap with the query but actually wrong; teaches fine distinctions.

---

## 7. When the reranker wins, is neutral, or loses — three engineered queries

The agent-1 demo runs the same three queries through Dense, Hybrid (RRF), Hybrid + Jina API rerank, and Hybrid + local cross-encoder rerank.

### Query A — RERANKER WIN

**Query:** `"users see freeze but not crash when opening attachments"`

```text
Dense                Hybrid (RRF)         Hybrid+Rerank API     Hybrid+Rerank Local
1. ticket-21 (0.61)  1. ticket-03 (0.09)  1. ticket-21 (0.64)   1. ticket-21 (+4.66)
2. ticket-03 (0.55)  2. ticket-21 (0.09)  2. ticket-03 (0.29)   2. ticket-28 (+2.11)
3. ticket-17 (0.45)  3. ticket-05 (0.08)  3. ticket-28 (0.29)   3. ticket-03 (-2.60)
```

- **Hybrid puts ticket-03 (the crash) at rank 1 — wrong.** BM25 over-weighted "crash" in the query (even though it was negated). The bi-encoder ranked ticket-03 competitively because its overall vector is close to the query — it can't isolate "NOT crash" without joint attention. RRF fused those and the wrong answer won.
- **Both rerankers flip ticket-21 (the freeze, no crash) to rank 1.** The cross-encoder reads the WHOLE query and the WHOLE doc together. The token "crash" attends to "memory allocation failure" in ticket-03 (contradict, demote) and "memory usage stays flat" in ticket-21 (align, promote).
- **The two rerankers disagree at rank 2.** API picks ticket-03 second; local picks ticket-28. Different models, different margin judgments. Don't treat any single one as gospel.

This is the cleanest "reranker beats hybrid" demo in the lesson — exactly the negation polarity that only joint cross-attention can catch.

### Query B — RERANKER NEUTRAL

**Query:** `"ATLAS-7700 unit takes two minutes to reach ready state on cold power-on"`

All four columns put ticket-11 at rank 1. The query practically paraphrases the ticket title plus the SKU. BM25 matches the rare token ATLAS-7700. Bi-encoder matches semantics. Cross-encoder agrees. **Local reranker scores ticket-11 at +8.57 with a wide gap (-4.90) to rank 2** — high confidence in the winner.

The teaching moment: reranking is **not a free lunch**. You pay 300–1000 ms extra latency for zero accuracy gain. Production systems often add **conditional reranking** — a cheap upstream classifier decides whether a query is "hard enough to warrant the reranker," and easy queries skip straight from hybrid to the LLM.

### Query C — GIGO

**Query:** `"kubernetes pod autoscaler oscillating during traffic spikes"`

There is **nothing** in the 30-ticket corpus about Kubernetes. Retrieval can't say "I don't know" — it returns its top 15. The reranker dutifully reorders 15 unrelated tickets.

```text
Hybrid+Rerank API      Hybrid+Rerank Local
1. ticket-06 (0.043)   1. ticket-11 (-11.41)
2. ticket-22 (0.043)   2. ticket-26 (-11.42)
3. ticket-04 (0.036)   3. ticket-06 (-11.43)
4. ticket-26 (0.034)   4. ticket-09 (-11.43)
5. ticket-11 (0.029)   5. ticket-27 (-11.43)
```

Read this carefully. The Jina top score is **0.043** — basically zero. The local cross-encoder logits cluster at **-11.41 to -11.43** — that's a sigmoid probability of ~0.000015. The model is screaming "none of these are good" as loudly as it can.

> **GIGO: a reranker can only reorder what the retriever found.**

If this reranker were calibrated, the rule `if top_score < 0.3: abstain` would correctly refuse to answer. With Jina v2 (uncalibrated) you can't trust the absolute number across queries — but the **flat distribution** itself (everything tied at the floor) is a useful diagnostic signal: "no good answer exists in the candidate set."

**Abstention is often better than hallucination.** That's the production payoff calibrated rerankers unlock.

**Gloss**
- **negation polarity** — whether a statement asserts (positive) or denies (negative). Technical: BM25 sees "crash" but can't read "but not."
- **flat distribution** — many values clustered close together with no clear winner. Technical: diagnostic signal that the model has no real preference among candidates.
- **conditional reranking** — only rerank when it'll help. Technical: a router that gates the reranker based on query features or predicted difficulty.
- **hallucination** — making something up. Technical: an LLM producing a fluent answer not grounded in retrieved context.

---

## 8. The challenge outcome — rerank LOST on the cooking corpus

Salman's user-1 implementation ran the same two-stage pattern on a 5-recipe cooking corpus. The hard-eval result:

**Rerank MRR = 0.611 vs Hybrid MRR = 0.708. Delta = −0.097. The +0.15 lift target FAILED.**

### The three divergent queries

| Query type | Expected | Hybrid MRR | Rerank MRR | Outcome |
|---|---|---|---|---|
| Multi-recipe ambiguity ("longest start-to-finish") | chicken-tikka-masala | 0.00 | 0.33 | small win |
| Negation polarity ("baked recipe NOT use garlic") | chocolate-chip-cookies | 0.25 | 0.00 | regression — cookies fell out of top-5 |
| Cross-cutting comparison ("longest single hands-off step") | miso-ramen | 1.00 | 0.33 | major regression — miso-ramen demoted 1 → 3 |

The other 3 queries (paraphrase, mid-chunk detail, implicit inference) tied at MRR 1.0 — no room for the reranker to add value because hybrid already nailed them.

### Why each failure happened — mechanical limits of pointwise scoring

**Negation polarity (regression).** Cross-encoders trained on MS MARCO inherit MS MARCO's negation weakness — there's no special signal in their training to handle "NOT X" semantics. Both BM25 and the bi-encoder match on "garlic" and ignore "NOT." Rerank actually pushed cookies further down because it scored caesar-salad and lasagna higher (both contain "garlic" prominently, both bread-adjacent → "baked"-ish surface match). **You cannot fix a negation gap with a better cross-encoder. The fix is a different model in the pipeline** (query rewriting via LLM, or NLI for natural language inference).

**Cross-cutting comparison (major regression).** Cross-encoders score `(query, doc)` pairs **independently — pointwise**. They cannot "compare across documents." The query "which recipe has the longest hands-off step" requires reading multiple recipes, extracting durations, and comparing — that's LLM-level reasoning. The cross-encoder just scores each recipe's likelihood of matching the phrase "hands-off cooking step" at the surface:
- caesar-salad's "let it chill" / "rest" → high match to "hands-off"
- lasagna's "let it rest 15 min" → matches "hands-off"
- miso-ramen's "simmer for 1 hour" → "simmer" reads as ACTIVE, lower match

The reranker is answering "which doc is ABOUT hands-off cooking?" — NOT "which doc has the LONGEST hands-off step?" Two different questions. Hybrid got it right by accident — dense embeddings captured the CONCEPT of "long cooking time" because "1 hour" and "long" co-occur in the training corpus.

### Would calibration fix it? No.

Calibration changes the absolute meaning of a score. It does NOT change order. Wrong order stays wrong, calibrated or not. Calibration only helps you decide WHEN TO ABSTAIN.

```text
Uncalibrated Jina       After Platt scaling
caesar-salad: 0.62      caesar-salad: 0.71
lasagna:      0.55  →   lasagna:      0.60
miso-ramen:   0.41      miso-ramen:   0.48
```

Same order. To fix order you need a different mechanism: **LLM reranker (RankGPT)**, **query decomposition**, or **multi-hop retrieval**.

### Why corpus shape matters

- **Agent-1 (30 support tickets)** — engineered near-duplicates with semantic ambiguity → reranker shines. Query A's negation-polarity flip is exactly the joint-attention sweet spot.
- **User-1 (5 cooking recipes)** — clear domain boundaries between recipes, much less semantic tangling → reranker has little room to add value, and where it does try, it regresses on negation and cross-cutting.

Wins from one corpus don't transfer. **Reranker effectiveness is corpus-dependent. Test on YOUR corpus before deploying.**

### The production decision

**Don't ship the cross-encoder reranker for this corpus.** Hybrid + over-fetch already solves the easy cases; the reranker doesn't earn its latency on these recipes. For cross-cutting / multi-doc reasoning, add an LLM reranker (Q12). For negation queries, add a query-rewriting step. For everything else, hybrid is fine.

> **Evaluation isn't a vibe, it's a scorecard. And sometimes the scorecard says "don't ship."**

The +0.15 lift was a HYPOTHESIS, not a goal. The eval falsified it on this corpus. **That's the eval working.** Treating eval results as decisions, not as scores, is the production-grade mindset.

> **A failed hypothesis is data. Treat it that way.**

**Gloss**
- **pointwise scoring** — scoring each `(query, doc)` pair independently. Technical: cross-encoder fundamental architecture; explains why it can't compare across docs.
- **cross-cutting query** — requires synthesizing/comparing across multiple documents. Technical: needs LLM-level reasoning, not pointwise scoring.
- **NLI (natural language inference)** — model that scores whether one text contradicts/entails another. Technical: the architectural fit for negation queries.
- **multi-hop retrieval** — multiple rounds where later rounds use earlier rounds' results. Technical: extract durations first, then compare them.
- **query decomposition** — breaking a complex query into structured parts. Technical: turning "longest hands-off step" into `{aggregate: max, attribute: hands_off_duration}`.

---

## 9. The tuning playbook — pipeline order vs tuning order

Two different orderings, both correct, answering different questions.

### Pipeline order (runtime data flow)

```text
query → retriever (hybrid) → top-15 → reranker → top-5 → LLM
```

Reranker is **after** hybrid in data flow. It refines whatever the retriever shortlists.

### Tuning order (which lever to add next when improving)

1. **Fix chunking first.** Cheapest, highest-leverage knob. Always start here.
2. **Add a reranker.** Second-largest win in modern RAG. This lesson.
3. **Add hybrid retrieval.** Cheap to add, solves the "exact identifier" failure class (codes, SKUs, UUIDs).
4. **Swap embeddings last.** Most expensive change — re-embed the corpus, re-tune chunks, re-evaluate. Only do it with a real eval harness.

### Why reranker before hybrid in tuning order

Starting from a working dense-only RAG:

| | Add reranker | Add hybrid |
|---|---|---|
| Quality lift | +25–40% on hard queries | +5–15% depending on corpus |
| Effort | ~1 hour (one API call, sort) | ~half a day (BM25 index, RRF, over-fetch tuning) |
| Failure modes | GIGO only | RRF dilution on prose-heavy corpora |
| Universal? | Helps any retriever | Conditional — helps when queries have rare keywords/codes |

Reranker = bigger lift, less work, fewer failure modes, universal benefit. Add it first.

### When to break from the playbook

If your corpus is dominated by codes / SKUs / UUIDs (the agent-1 ATLAS-7700 case), **add hybrid before reranker**. Dense embeddings systematically struggle with rare exact-match tokens because codes lack semantic neighbors in the embedding space. The retriever's top-15 won't even contain the right docs — and reranker can't fix what isn't there (GIGO). Hybrid surfaces codes via BM25; reranker then refines the now-correct candidate set.

**Playbooks are defaults, not rules. Diagnose the failure pattern first, then pick the lever that addresses it.**

### Summary

| | Pipeline order (runtime) | Tuning order (build) |
|---|---|---|
| Describes | Data flow at query time | Order of improvements |
| Where reranker | After hybrid | Before hybrid |
| Why | Reranker refines retriever output | Reranker has bigger ROI |

**Gloss**
- **pipeline order** — sequence of stages at runtime when handling a query. Technical: how data flows through the system in production.
- **tuning order** — sequence of layers added when building/improving a system. Technical: playbook for "what to do next" when iterating on quality.
- **lever** — a control you can pull to change a system's behavior. Technical: chunking, reranking, hybrid, embeddings are the four main RAG quality levers.
- **bang for buck / ROI** — return on investment; improvement per unit of effort. Technical: reranker delivers more lift per hour than hybrid does.
- **RRF dilution** — fusion that drowns the dense signal in BM25 noise. Technical: a known failure mode on prose-heavy corpora, mitigated by tuning RRF k or filtering pre-fusion.

---

## 10. Production patterns to remember

- **Always over-fetch 3× before fusion or rerank.** Lessons 5 and 6 both. Each stage in a multi-stage pipeline must give the next stage room to recover. Under-fetching silently destroys recall.
- **Reranker is BOUNDED cost.** Per-candidate, not per-corpus. Budget is insulated from corpus growth.
- **Calibration ⊥ ranking quality.** Two orthogonal axes. Fix each separately. Calibration via post-hoc Platt/temperature; ranking via a smarter or more capable reranker.
- **For cross-cutting / negation queries, swap to an LLM reranker or a query-rewriting step.** A pointwise cross-encoder cannot do multi-doc reasoning or polarity inversion — those need a different mechanism.
- **The eval is the only honest answer.** Run it before shipping any "should-help" intervention. The scorecard says ship or don't ship.
- **First-run local rerankers are slower than API.** Cold cache, model load. Always include a warm-up call before measuring latency.
- **Don't compare two rerankers' scores directly.** Each model has its own scale. Even the same model with vs without sigmoid is on a different scale.
- **Two rerankers will disagree at the margins.** Don't treat any one as gospel.
- **Conditional reranking saves latency.** Cheap upstream classifier decides whether a query is hard enough to deserve the reranker.

---

## 11. Glossary

Plain-English meaning first, technical meaning second.

### Architecture

- **bi-encoder** — two islands with a bridge. Technical: a model that embeds query and doc separately and compares with cosine; pre-indexable.
- **cross-encoder** — read query and doc together. Technical: a model that takes `(query, doc)` as one packed input and returns a single scalar; not pre-indexable.
- **joint attention** — every token can pay attention to every other token. Technical: the property of a cross-encoder that lets query tokens attend to doc tokens and vice versa, enabling polarity-sensitive matching.
- **pointwise scoring** — score each pair on its own with no awareness of other candidates. Technical: the cross-encoder's fundamental architecture; the limit that breaks on cross-cutting queries.
- **listwise reranking** — give the model the whole list and ask for a ranked output. Technical: RankGPT-style; one LLM call replaces N pointwise calls.
- **forward pass** — one full trip through the network, input to output. Technical: the unit of compute cost — one pair scored = one forward pass.
- **bounded cost** — has a hard ceiling. Technical: cost is independent of corpus size; reranker cost grows with N_candidates only.

### Calibration

- **calibration** — does the number you say match the long-run frequency of what actually happens? Technical: a property of model outputs where absolute value matches empirical probability.
- **calibrated score** — a score whose absolute meaning is stable across queries. Technical: 0.7 reliably means "~70% relevant" no matter the query.
- **uncalibrated** — the number is real but its interpretation shifts between queries. Technical: rank-only signal, not a probability you can threshold cross-query.
- **ECE (expected calibration error)** — total deviation from the y=x reliability diagonal. Technical: the standard metric for measuring miscalibration.
- **Platt scaling** — 2-parameter logistic regression mapping raw logit → probability. Technical: `sigmoid(a · raw + b)` fit on labeled held-out data.
- **temperature scaling** — single learned scalar dividing the logit before sigmoid. Technical: `sigmoid(logit / T)`; the simplest post-hoc calibration.
- **isotonic regression** — non-decreasing step function. Technical: most flexible calibrator; needs more data than Platt.
- **reliability diagram** — chart of predicted score vs observed frequency. Technical: visual diagnostic for over/under-confidence; perfect calibration traces y = x.
- **post-hoc** — Latin "after this." Technical: a step bolted on AFTER training, not part of the original training.

### Loss & training

- **BCE / binary cross-entropy** — workhorse loss for binary classification. Technical: −log of model's confidence in the correct answer; the negative log-likelihood of Bernoulli.
- **cross-entropy** — measure of distance between predicted and true distributions. Technical: BCE is the binary case; categorical cross-entropy generalizes to multi-class.
- **log-likelihood** — log of the probability of observed data under a model. Technical: maximizing log-likelihood = MLE; minimizing negative log-likelihood = same thing.
- **MLE (maximum likelihood estimation)** — pick parameters making observed data most probable. Technical: minimizing BCE = MLE for Bernoulli outcomes.
- **Bernoulli distribution** — math model of one biased coin flip. Technical: the underlying probability model BCE assumes.
- **hard negatives** — irrelevant docs that look superficially relevant. Technical: high keyword/embedding overlap with the query but actually wrong; teaches fine distinctions but distorts calibration.
- **distribution shift** — deployment data differs from training data. Technical: a Bing-calibrated reranker is not calibrated on your medical corpus.

### Outputs & math

- **logit** — raw network output before any squashing. Technical: a real number, often unbounded, can be negative.
- **sigmoid** — squashes any real number into (0, 1). Technical: `1 / (1 + exp(−x))`; bounds the range, doesn't calibrate.
- **softmax** — converts a list of raw scores into a probability distribution that sums to 1. Technical: not what rerankers do — softmax is for picking among mutually exclusive options.
- **hedging** — spreading your bet to limit downside. Technical: BCE forces models to avoid extreme confidence unless evidence is overwhelming.
- **vanishing gradient** — gradients so small that learning stalls. Technical: a problem MSE+sigmoid suffers from; BCE+sigmoid avoids it.

### Tokens & internals

- **CLS token** — special "summary" slot. Technical: position 0 of the input; the model is trained to pack a learned summary into its representation; the score head reads only from CLS.
- **SEP token** — boundary marker. Technical: separates query from doc so attention can treat them as different roles.
- **embedding lookup** — turning a token ID into a vector by indexing into a learned matrix. Technical: each row of the embedding table is a learned vector; row index = token ID.
- **multi-head attention** — every token's vector updates based on every other token's vector. Technical: the operation that produces the cross-encoder's joint reasoning.

### Pipeline & decisions

- **GIGO** — Garbage In, Garbage Out. Technical: a model's output quality is bounded by its input quality; a reranker can only reorder what was retrieved.
- **RRF dilution** — fusion that drowns the dense signal. Technical: a failure mode where adding BM25 makes dense worse on its best queries.
- **narrow query** — highly specific, niche, technical, rare vocabulary, few candidate matches. Technical: at the edges of the reranker's training distribution.
- **narrow corpus** — small or domain-specific document set. Technical: a corpus that may genuinely lack good matches for some queries.
- **deterministic** — same input → same output every time. Technical: scoring is deterministic; the doubt with uncalibrated scores is about meaning, not computation.
- **non-deterministic** — different output on retry. Technical: LLMs at temperature > 0; a reason dedicated rerankers are preferred for ranking work.
- **conditional reranking** — only rerank when it'll help. Technical: a router that gates the reranker on query features.
- **abstention** — choosing not to answer. Technical: refuse to respond when confidence is below a threshold; better than hallucination.

### Decisions & doctrine

- **tuning order vs pipeline order** — which lever to add next vs runtime data flow. Technical: tuning order = chunk → rerank → hybrid → swap embeddings; pipeline order = hybrid → rerank → LLM.
- **lever** — a control you can pull to change a system's behavior. Technical: chunking, reranking, hybrid, embeddings are the four main RAG quality levers.
- **ROI / bang for buck** — return on investment; improvement per unit of effort. Technical: reranker delivers more quality lift per hour than hybrid in most cases.
- **playbook** — the recommended sequence of actions. Technical: a prioritized list of interventions ordered by cost/benefit; a default, not a rule.

---

## 12. What's next

The next four lessons close out the production track:

- **Lesson 7 — Query Understanding (Rewriting, HyDE, Decomposition).** Direct pickup from this lesson's eval failures. The negation query ("NOT garlic") and the cross-cutting comparison query ("longest hands-off step") both fail because the cross-encoder can't fix what the retriever doesn't understand. Lesson 7 fixes the retriever side: LLM-driven query rewriting, HyDE (embed a hypothetical answer instead of the question), multi-query expansion fused via RRF, and self-query (LLM extracts metadata filters from natural language).

- **Lesson 8 — Advanced Chunking (Contextual Retrieval, Parent-Doc, Late Chunking).** Returns to lesson 3 territory with the 2024-2026 production techniques. Anthropic's contextual retrieval (prepend a 50-100 token LLM-generated context blurb per chunk before embedding) reportedly cuts retrieval failure rate by 35% standalone, 49% with BM25, 67% with reranking. Plus parent-doc retrieval (small chunks index, large chunks generate) and Jina v3 late chunking.

- **Lesson 9 — LLM Reranking + RAGAS.** Listwise LLM reranking (RankGPT-style sliding-window pattern). Then wires up RAGAS — the standard eval framework — to measure faithfulness, answer_relevancy, context_precision, context_recall. The full eval-driven dev loop: golden set → run pipeline → RAGAS → diff vs last commit → block regressions in CI.

- **Lesson 10 — Production RAG Operations.** Semantic caching, observability with Phoenix or LangSmith, drift detection, A/B testing, continuous eval gates in CI. Closes the track by turning the system into a deployable product.

The arc throughout: every lesson adds one more lever, but the eval is the only honest answer.

> **Evaluation isn't a vibe, it's a scorecard. And sometimes the scorecard says "don't ship."**
