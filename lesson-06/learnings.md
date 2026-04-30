# Lesson 6 — Reranking: The Cross-Encoder Layer

## QA

### Q1 — Is `sentence_transformers` a built-in Python package, and why is the import buried inside `search_hybrid_rerank_local` instead of at the top of `main.py`?

**A.** It's not built-in — it's a third-party PyPI package, listed in `requirements.txt` as `sentence-transformers>=3.0`. You can verify with `pip show sentence-transformers` once `.venv` is activated.

The reason it's imported **inside** the function is the **lazy import** pattern. Three reasons make this the right call here:

1. `import sentence_transformers` triggers `import torch` under the hood. Loading PyTorch costs 1–3 seconds and grabs ~200 MB of resident memory just to set up its C extensions and CUDA stubs. That's a real wall-clock penalty paid every time the script starts.
2. Most runs of `main.py` never hit the local-rerank code path. You might run with `SKIP_LOCAL_RERANKER=1`, or you're only iterating on the dense/hybrid path. Paying torch's startup tax for nothing is waste.
3. Putting the `import sentence_transformers from CrossEncoder` line inside `search_hybrid_rerank_local` means the cost only shows up the first time that specific function is called. If it's never called, torch never loads.

The `# noqa: PLC0415` comment is a linter suppression. Ruff/Pylint normally flag "imports should be at the top of the file" with rule code `PLC0415`. `noqa` (Norwegian-flavored "no quality assurance" — really "no quality-assurance complaint") tells the linter "I know about this rule, I'm intentionally violating it on this line." This is the standard idiom for legitimate lazy imports — you're not hiding a problem, you're saying "yes, on purpose."

Note that this pattern doesn't apply to every import. You should only lazy-import packages that are (a) expensive to load and (b) only conditionally needed. Lazy-importing `os` would be silly. Lazy-importing `torch` or `tensorflow` or `pandas` (when you only need it for one optional code path) is good engineering.

**Gloss**

- **third-party** — literally "an outsider in a deal" (you, the other person, and a third). *Here*: a library that's neither Python's standard library nor your own code.
- **lazy** — everyday English means "not wanting to do work." In programming this flips positive: "doesn't do the work until forced to." *Here*: an import that's deferred until the function that needs it runs.
- **idiom** — a recognized convention in a community. *Here*: a Python code pattern experienced developers immediately recognize.
- **suppression (linter)** — turning off a complaint. *Here*: telling Ruff/Pylint not to flag a deliberate rule violation.

---

### Q2 — Which LLM is `cross-encoder/ms-marco-MiniLM-L-6-v2`?

**A.** It's not an LLM in the modern generative sense. It's a small transformer **encoder** — it consumes a `(query, doc)` pair and produces a single relevance score. It doesn't generate text. It has no "decoder" half. Calling it an LLM is technically a stretch — most people call this class of model a **cross-encoder** or **scoring model**.

Decoding the name piece by piece:

- **`cross-encoder/`** — the HuggingFace organization namespace. The cross-encoder org is published by the sentence-transformers project (Nils Reimers / UKP Lab at TU Darmstadt). It hosts cross-encoder variants specifically — bi-encoders live under `sentence-transformers/`, cross-encoders under `cross-encoder/`.
- **`ms-marco-`** — the fine-tuning dataset. **MS MARCO** = Microsoft MAchine Reading COmprehension, a 2016 dataset of ~1 million real Bing search queries paired with ~8.8 million candidate passages and human-labeled relevance judgments. It is THE standard benchmark for retrieval and reranking. Cohere Rerank, BGE, Jina v2 — basically every commercial reranker in 2026 has MS MARCO somewhere in its training pipeline.
- **`MiniLM`** — the base architecture. From a 2020 Microsoft paper *"MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers."* Knowledge-distilled from BERT-base — about 1/3 the parameters (~22M total) but ~99% of the performance on most retrieval tasks. Distillation = train a tiny "student" model to mimic the outputs of a big "teacher" model.
- **`L-6`** — 6 transformer layers. BERT-base has 12, BERT-large has 24. Fewer layers = faster inference, less memory, slightly less accuracy. The L-6 variant is the speed pick; an L-12 variant exists if you want more accuracy at higher cost.
- **`v2`** — second iteration of the fine-tuning recipe (better negative samples, longer training schedule).

Mechanically when you call `model.predict([(query, doc)])`:

1. The query and doc are concatenated as `[CLS] query [SEP] doc [SEP]` and tokenized.
2. The 6 transformer layers process the sequence. Every query token attends to every doc token (and vice versa) at every layer — this is the joint-attention property that makes cross-encoders accurate.
3. The final `[CLS]` token's representation is fed through a single linear layer to produce one scalar.
4. That scalar is the **raw logit**. NOT calibrated. High score = "this doc is more relevant than other candidates for THIS query." But you cannot compare 0.7 from query A to 0.7 from query B and conclude they mean the same thing.

This is exactly why the tour's calibrated-vs-raw step matters: `ms-marco-MiniLM` is the textbook "raw scores, ordinal only" example. Cohere Rerank's calibrated scores went through extra training stages specifically to make absolute thresholds meaningful across queries — that's part of what you're paying for at $2.40 per 1k queries.

Footprint:
- ~30 MB on disk (the model weights file).
- ~150 MB resident once loaded (model + tokenizer + torch overhead).
- ~10–20 ms per (query, doc) pair on CPU, ~130 ms for a batch of 16. That's why we batch — 15 candidates in one forward pass is much faster than 15 sequential calls.
- ~3–8x faster on a CUDA GPU if you have one.

**Gloss**

- **distillation** — literally chemistry: heating a mixture and condensing the vapor to extract the pure essence (whisky from fermented mash). *Here*: training a small "student" model to mimic a large "teacher" model — compressing the big model's behavior into a tiny one.
- **fine-tuning** — additional specialized training on top of pretraining. Like a chef who already knows general cooking taking a focused course on pastry.
- **logit** — the raw output of a neural network **before** any 0-1 squashing (sigmoid/softmax). A real number, not a probability.
- **calibrated score** — a score whose absolute value has consistent meaning across different queries (0.7 means roughly the same level of "relevant" no matter which query produced it). Raw scores are only meaningful relative to other scores from the same query.
- **encoder vs decoder** — encoder reads input and produces a representation (a vector or score); decoder generates output tokens one at a time. LLMs like Llama or Claude have a decoder. Cross-encoders are encoder-only — they score, they don't generate.

---

### Q3 — Calibrated vs raw scores: is uncalibrated about scores not summing to 1? Why is it a limitation? Is there no solution? And does the local reranker behave the same way?

**A.** Three sub-questions, three answers.

**A3a — Sums-to-1 is a different concept entirely.**

Summing to 1 is what `softmax` produces — a probability distribution over **mutually exclusive** options ("70% cat, 20% dog, 10% rabbit"). Used when only one choice can be true.

Reranker scores don't compete that way. Each `(query, doc)` pair is scored **independently**. Doc-A could be 0.91 AND doc-B 0.88 AND doc-C 0.85 — all highly relevant simultaneously. The model asks "is THIS doc relevant?" not "which of these is THE relevant one?" There's nothing forcing the scores to sum to anything.

**Calibration is a property about absolute value matching empirical probability.** A score is calibrated if the following is true: collect 1M `(query, doc)` pairs the model scored at 0.70, count how many are actually relevant. If ~700K are, calibrated. If only 400K are, the model is over-confident at 0.70. A perfectly calibrated model passes this test at every score.

Concrete from this lesson's run:
- Query A: top 0.643, gap to next 0.293
- Query B: top 0.931, gap to next 0.161
- Query C (GIGO): top 0.043, all near zero

If Jina were calibrated, "abstain if top < 0.3" would correctly answer A and B and abstain on C. In this 3-query run it does — but across 10K queries you'd find queries where Jina scores a clearly-irrelevant doc at 0.55 and a clearly-relevant doc at 0.25. The threshold would misfire. That's "uncalibrated" in practice.

**A3b — The limitation, and the solutions.**

The limitation in one line: with uncalibrated scores, business rules that read the absolute score across queries are unreliable. "Abstain below 0.5", "show a confidence badge from the score", "filter to docs above 0.7" — all break.

Solutions, in order of common production use:

1. **Use a calibrated reranker.** Cohere Rerank 4 Pro and ZeroEntropy zerank-2 train for calibration explicitly. ZeroEntropy advertises "calibrated scores for reliable filtering." Trade-off: more $ per query for a thresholdable score.

2. **Post-hoc calibration.** Train normally, bolt a calibrator on top:
   - **Platt scaling** — tiny logistic regression mapping raw → probability using labeled data. Two parameters. Cheap.
   - **Isotonic regression** — non-decreasing step function. More flexible, needs more data.
   Both run in microseconds at inference. Need labeled data to fit them.

3. **Per-query relative thresholds.** Don't depend on absolute values:
   - **Score gap rule**: abstain if `top1 - top2 < 0.1` (no clear winner).
   - **Top-1 vs median**: abstain if `top1 < 2 * median(all_candidate_scores)`.
   - **Z-score normalization**: `(score - mean) / std` within the query, then threshold.
   Works without calibration; loses cross-query meaning.

4. **Use ranks, not scores.** **RRF from lesson 5 already does this.** `1/(k + rank)` discards score values entirely. You learned the canonical workaround a lesson ago.

5. **Build your own eval, pick a threshold empirically.** 100 labeled queries from your domain, sweep the threshold, pick the one that maximizes your metric. Workable threshold for **your specific corpus**.

Pragmatic 2026 default: option 1 (calibrated reranker) if you need thresholding, option 4 (RRF / rank-based) if you don't.

**A3c — Local reranker (ms-marco-MiniLM) is uncalibrated too, with a worse default range.**

`ms-marco-MiniLM-L-6-v2` outputs a **raw logit** by default — a real number, often unbounded, can be negative. Even further from calibrated than Jina, which at least sigmoid-squashes to [0, 1].

```python
model.predict([(query, doc)])  # → e.g. 8.42 or -2.17
model.predict([(query, doc)], activation_fn=torch.nn.Sigmoid())  # → e.g. 0.9998
```

Applying sigmoid only **bounds** the range, not calibrates it. Some queries the top sigmoid'd score is 0.99; other queries the right answer scores 0.40. Same fix options apply: post-hoc calibrate, use ranks, or use score-gap rules.

Why ms-marco-MiniLM is uncalibrated by design: trained with binary cross-entropy on MS MARCO labels, but the scale of logits depends on optimization dynamics. No training objective said "if you predict 0.7, you should be right 70% of the time." Calibration was not a training goal.

Quick comparison:

| Reranker | Output range | Calibrated? | What you can do |
|---|---|---|---|
| ms-marco-MiniLM (local) | raw logit | No | Ranks, Platt, score-gap rules |
| Jina Reranker v2 (API) | [0, 1] sigmoid'd | No | Same, friendlier range |
| Cohere Rerank 4 Pro | [0, 1] | Yes | Threshold directly |
| ZeroEntropy zerank-2 | [0, 1] | Yes | Threshold directly |
| BGE-reranker-v2-m3 | raw logit | No | Sigmoid + post-hoc calibrate |

**Gloss**

- **calibration (model)** — does score 0.7 mean ~70% chance of being right? *Here*: a property of a model's output where the absolute value matches empirical probability. Most rerankers lack this without extra work.
- **softmax** — converts a list of raw scores into a probability distribution that sums to 1. *Here*: not what rerankers do — softmax is for picking among mutually exclusive options.
- **sigmoid** — squashes any real number into (0, 1). *Here*: maps a raw logit like 8.42 to 0.9998. Bounds the range, doesn't calibrate.
- **logit** — raw network output before any squashing. *Here*: ms-marco-MiniLM's default output.
- **post-hoc** — Latin "after this." *Here*: a step bolted on AFTER the model is trained, not part of original training.
- **Platt scaling** — a calibration technique. *Here*: fit a tiny logistic regression mapping raw scores to calibrated probabilities using a labeled dataset.
- **isotonic regression** — flexible calibrator using a non-decreasing function. "Iso" (same) + "tonic" (stretch/tone) → "monotonic" = one-direction. *Here*: more flexible than Platt, needs more data.
- **z-score** — number of standard deviations from the mean. *Here*: a way to normalize scores within a query for relative comparison.
- **empirical** — based on observation, not theory. *Here*: "empirical probability" = actual fraction observed in real data.
- **abstain** — to deliberately not answer. *Here*: the reranker's score is too low across all candidates → system says "I don't know" instead of guessing.

---

### Q4 — How does the cross-encoder actually decide a score, what are its parameters, and how would you train it so scores are honest across different queries?

**A.** Three parts: how the score is produced mechanically, how training shapes the parameters, why honest scores are hard.

(Note: ms-marco-MiniLM is not an LLM in the generative sense — it's a small encoder-only transformer. The mechanics below apply to all cross-encoder rerankers.)

**Part 1 — How the score is produced (forward pass)**

For `model.predict([(query, doc)])`:

1. **Tokenize and concatenate.** Input becomes `[CLS] query_tokens [SEP] doc_tokens [SEP]`. `[CLS]` is a special "classification" token always at position 0; the model is trained to use this slot as the summary. `[SEP]` marks the boundary. Each token → integer ID via vocabulary lookup. Sequence length capped (~512 for MiniLM).

2. **Embedding lookup.** Each token ID becomes a 384-dim vector by indexing into a learned embedding table of shape `vocab_size × 384`. Position info is added.

3. **N transformer layers (6 for MiniLM-L-6).** Each layer:
   - **Multi-head self-attention** — every token's vector updates based on every other token's vector. The attention matrix comes from dot-products of query/key projections per token-pair. THIS is where joint query-doc reasoning happens — `query_token_5` can attend to `doc_token_47`.
   - **Feed-forward network** — each token's vector independently passes through a small 2-layer MLP.

4. **Score head.** A single linear layer:
   ```
   raw_logit = W · CLS_vector + b
   ```
   where `W` is a learned 384-dim weight vector and `b` is a scalar bias. Optionally sigmoid'd: `score = 1 / (1 + exp(-raw_logit))`.

**The score is a dot product between the [CLS] token's 384-dim summary and a learned 384-dim weight vector, plus a bias.** ~22M total trainable parameters across embedding table + transformer layers + score head.

**Part 2 — How training shapes the parameters**

Labeled dataset of `(query, doc, label)` triples. MS MARCO has ~1M queries × ~8.8M passage candidates with ~530K labeled positive pairs and millions of mined negatives.

Standard loss = binary cross-entropy:
```
loss = -[ label * log(score) + (1 - label) * log(1 - score) ]
```
- label=1, score=0.9 → small loss (correct).
- label=1, score=0.2 → huge loss (model gets shoved toward predicting 1 next time).
- label=0, score=0.8 → huge loss (model gets shoved toward predicting 0).

Training loop:
1. Batch of 32 (query, doc, label) triples.
2. Forward pass → 32 scores.
3. Compute total loss = sum of BCE per example.
4. **Backpropagate** — gradient of loss w.r.t. every one of 22M parameters.
5. **Gradient descent step** — nudge each parameter to reduce loss.
6. Repeat for millions of batches.

After enough iterations, parameters settle into a configuration where the score head's output approximately matches the label.

**Part 3 — Why honest scores across queries is so hard, and how to actually achieve it**

The cruel irony: BCE in theory IS calibrated. Minimizing it perfectly on the true distribution produces calibrated probabilities. Three things break this:

1. **Negative sampling distorts the training distribution.** Hard negative mining (sampling irrelevant docs that look superficially similar to positives) makes the training task harder than reality. Model over-discriminates at inference.

2. **Many production rerankers use pairwise margin loss instead of BCE:**
   ```
   loss = max(0, margin - score(q, pos) + score(q, neg))
   ```
   This optimizes ORDER, not probability. Sharper rankings, destroyed calibration.

3. **Distribution shift at deployment.** Calibration is distribution-specific — calibrated on Bing queries doesn't mean calibrated on your medical/legal queries.

**Three production approaches to get honest scores:**

- **A — Pointwise BCE training with balanced sampling.** Use BCE not pairwise. Match positive-to-negative ratio to deployment (often 1:5 to 1:20). Don't over-mine hard negatives. Sacrifice some peak accuracy for calibration.

- **B — Explicit calibration objectives during training.** Temperature scaling (learned scalar `T`, score = `sigmoid(logit / T)`). Add ECE (expected calibration error) as a loss term. ZeroEntropy advertises this.

- **C — Post-hoc calibration on a held-out set** (most common in practice):
  1. Take 1K-10K labeled `(query, doc, was_relevant)` triples from your domain.
  2. Run through the reranker → raw scores.
  3. Fit Platt scaling (`calibrated_p = sigmoid(a * raw + b)`) or isotonic regression on `(raw, label)`.
  4. Apply calibrator to every score before thresholding at inference.

Cohere likely combines B + C — part of why Rerank 4 Pro costs $2.40/1k vs Jina's $0.30. You're paying for the calibration pipeline, not just inference compute.

**One-line mental model.** The score is `W · [CLS]_vec + b` where 22M parameters were tuned by gradient descent to minimize a loss; calibration emerges only when the loss is BCE AND training distribution matches deployment AND no aggressive hard-negative mining — three conditions most rerankers don't meet, which is why uncalibrated scores are the default.

**Gloss**

- **forward pass** — running an input through a neural network from input to output. *Here*: the sequence that turns `[CLS] query [SEP] doc [SEP]` into a score.
- **embedding table / lookup** — a giant learned matrix where each row corresponds to one vocabulary word. *Here*: how token IDs become 384-dim vectors at network entry.
- **multi-head attention** — mechanism letting every token's vector update based on every other token's. *Here*: where the cross-encoder's joint reasoning happens.
- **feed-forward network** — small 2-layer fully-connected net applied per-token. *Here*: second sub-block of every transformer layer.
- **gradient descent** — algorithm that nudges parameters in the loss-reducing direction. *Here*: how 22M parameters get tuned.
- **backpropagation / backprop** — algorithm computing gradients through a deep network via chain rule. *Here*: the math figuring out how to nudge each parameter.
- **batch** — group of training examples processed together. *Here*: typical 16-128.
- **loss function** — single number measuring model wrongness. *Here*: BCE vs pairwise margin choose different score behaviors.
- **BCE / binary cross-entropy** — standard loss for binary problems. *Here*: penalizes scores far from binary labels.
- **hard negatives** — irrelevant docs that look superficially relevant. *Here*: high keyword/embedding overlap with the query but actually wrong — teaches the model fine distinctions.
- **margin / pairwise margin loss** — loss saying "positive should beat negative by ≥ margin." *Here*: optimizes ranking order, not calibration.
- **distribution shift** — deployment data differs from training data. *Here*: a Bing-query-calibrated reranker isn't calibrated on medical queries.
- **ECE (expected calibration error)** — metric measuring distance between predicted probabilities and observed frequencies. *Here*: the number you'd minimize to make scores honest.
- **temperature scaling** — divide logits by a learned scalar before sigmoid. *Here*: a one-parameter post-hoc calibration trick.
- **pointwise vs pairwise** — pointwise loss looks at each (q, d, label) independently; pairwise looks at (q, d_pos, d_neg) triples. *Here*: BCE is pointwise; margin loss is pairwise.

---

### Q5 — Re-teach: what does "a calibrated score's absolute value matches empirical probability" actually mean?

**A.** Use the weather forecaster analogy. It's the textbook intro for a reason.

**The weather setup.** A weatherman says "70% chance of rain tomorrow" every single day for 100 days. The question is: **was the weatherman honest?**

You check by looking at what actually happened on those 100 days:
- It rained on ~70 of them → **calibrated**. The number matched reality.
- It rained on 95 of them → **under-confident**. Said 70% but truth was 95%.
- It rained on 30 of them → **over-confident**. Said 70% but truth was 30%.

Repeat the check for every score he ever uses. "Of all the days he said 50%, did it rain on ~50%?" "Of all days he said 90%, did it rain on ~90%?" Pass at every level → perfectly calibrated.

**Calibration = does the number you say match the long-run frequency of what actually happens?**

**Map onto a reranker.** The reranker is the weatherman. The "weather event" is "is this `(query, doc)` pair actually relevant?" — a yes/no fact known after the fact via labels.

To check the reranker's calibration at score 0.70:
1. Collect every pair the reranker scored at ~0.70.
2. Have humans / labels judge: was that pair actually relevant?
3. Count the fraction that were "yes."

- ~70% relevant → calibrated at 0.70.
- 40% relevant → over-confident at 0.70 (model said 0.70, true probability was 40%).
- 90% relevant → under-confident at 0.70.

**Tiny worked example.** 10 `(query, doc)` pairs, all scored between 0.65 and 0.75 (the "around 0.7" bucket):

| pair | score | actually relevant? |
|---|---|---|
| q1, d1 | 0.74 | yes |
| q1, d2 | 0.69 | yes |
| q2, d3 | 0.72 | no |
| q3, d4 | 0.68 | yes |
| q4, d5 | 0.71 | yes |
| q5, d6 | 0.66 | no |
| q6, d7 | 0.73 | yes |
| q7, d8 | 0.70 | no |
| q8, d9 | 0.67 | yes |
| q9, d10 | 0.75 | yes |

7 of 10 pairs at "around 0.7" were relevant = 70%. **Well-calibrated in this bucket.**

Now imagine a different reranker that scored the same 10 pairs around 0.70 but only **3 of 10 were actually relevant** = 30%. That reranker is massively over-confident at 0.70. Its 0.70 score lies — it really means "30% chance" if you cared about absolute meaning.

**Reliability diagram.** Repeat the bucket check across all score levels and plot:
- x-axis: predicted score
- y-axis: actual fraction relevant in that bucket

Perfectly calibrated reranker traces the diagonal `y = x`. Above the diagonal = under-confident. Below = over-confident. Total distance from diagonal across buckets = **expected calibration error (ECE)** — the standard metric.

**Why it matters (threshold rules).**

Calibrated reranker → write `if top_score < 0.5: abstain` and trust it. Below 0.5 really means below-50% relevance, refuse to answer.

Uncalibrated reranker → that rule misfires. Some queries 0.5 means 80% relevance (modest reranker). Other queries 0.5 means 15% (bluffing reranker). Same number, different meanings. Threshold-based logic breaks.

Looking at our run:
- Query A top score 0.643 (Jina) — feels "moderate." But could be 90% likely or 35% likely real probability. We don't know — Jina isn't calibrated.
- Query C top score 0.043 — feels "very low." On this run it correctly correlates with absent-answer, but we'd need 1000 GIGO-style queries to verify "0.043 reliably means near-zero" across the board.

A calibrated reranker (Cohere Rerank 4 Pro, ZeroEntropy zerank-2) lets you write `if top < 0.3: abstain` and trust it across all queries forever, no domain testing. That's what calibration unlocks. That's what costs $2.40/1k vs Jina's $0.30/1k.

**One-line mental model.** A score is calibrated when "the reranker says 0.7" really means "~70% of the pairs it ever scores at 0.7 are actually relevant" — empirically, in real labeled data. Uncalibrated means the score's absolute value is just a comparator within a query, not a real probability.

**Gloss**

- **calibration** — re-glossed: *literal* — calibrating a thermometer means adjusting it so when it reads 100°C, water actually boils. *Here*: a model is calibrated when score 0.7 means a 70% chance of being right.
- **empirical** — re-glossed: based on observation, not theory. *Here*: "empirical probability" = actual fraction observed in real labeled data.
- **bucket / binning** — grouping things by similar score. *Here*: collect all pairs scored between 0.65 and 0.75 as the "0.7 bucket" to compute a fraction.
- **reliability diagram** — chart with predicted score on x-axis and actual frequency on y-axis. *Here*: the visual tool for spotting where a model is over/under confident.
- **over-confident** — claims more certainty than reality justifies. *Here*: a model that says 0.8 when only 50% of those pairs are actually relevant.
- **under-confident** — claims less certainty than reality justifies. *Here*: a model that says 0.5 when 90% of those pairs are actually relevant.
- **comparator** — something used to rank or compare items relative to each other. *Here*: an uncalibrated score still works as a comparator within one query (rank-1 beats rank-2) but fails as a global probability.
- **long-run frequency** — what happens across many trials. *Here*: "70% chance" is a claim about long-run frequency, not about any single event.

---

### Q6 — How is calibration even possible? Are they trained on every combination of query and doc?

**A.** No, no exhaustive enumeration — that's impossible (infinite query × doc space). Calibration is a **statistical property of a distribution**, not a property requiring full input coverage. A calibrated model says "across the population of pairs I score at 0.7, ~70% are relevant in expectation" — even though it's seen only a tiny labeled fraction of the input space.

**Misconception to clear first.** All supervised ML works this way. An image classifier doesn't see every cat photo — it learns from ~10K cats and generalizes to millions. Calibration extends the same idea: train on a representative sample, hope the score distribution holds on unseen pairs from the same distribution.

**The four-stage production pipeline for a calibrated reranker:**

**Stage 1 — Pretraining (no calibration goal).** Start from a foundation model (BERT, MiniLM, RoBERTa) pretrained unsupervised on web text via masked-language-modeling. Learns general language understanding. Hundreds of GB of text, weeks of GPU time.

**Stage 2 — Relevance fine-tuning.** Add a classification head, train on labeled `(query, doc, label)` data — MS MARCO has ~530K positive pairs + mined negatives. Loss = BCE if you care about calibration, pairwise margin if you only care about ranking accuracy. After stage 2 the model has rough calibration if BCE + balanced classes were used; rarely perfectly calibrated.

**Stage 3 — Post-hoc calibration on a held-out set.** THE stage that delivers honest scores.

Take 10,000 labeled `(query, doc, was_relevant)` triples that the model never saw during training. Run through the trained model → get raw logits. Pair each with the true label. Fit a tiny correction:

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

- **Isotonic regression** (non-parametric): non-decreasing step function. Most flexible, needs more data.

**Stage 4 — Continual recalibration.** Re-validate quarterly. If domain drifts (medical → legal, English → multilingual), refit the calibrator. This is what Cohere does internally to keep Rerank 4 Pro calibrated long-term.

**Why generalization works (no memorization needed).**

The model learns **patterns**, not pairs. Example training data:
- ("how do I bake a cake", "Preheat to 350. Mix flour, sugar, eggs...") → 1
- ("how do I make bread", "Combine yeast, water, flour. Knead...") → 1
- ("how do I bake a cake", "The Great Wall of China was built in...") → 0

The 22M parameters extract features like "imperative cooking voice + how-to-cook query → relevant." At inference, a never-seen pair ("how do I roast chicken", "Preheat oven to 425. Pat chicken dry...") triggers the same pattern → high score. Calibration holds because the new pair is **statistically drawn from the same distribution** as training, not because the model saw it.

**Why stage 3 is the magic part.**

You might ask: if BCE in stage 2 pushes toward calibration, why need stage 3?

Because stage 2 has biases:
- Hard negative mining distorts training distribution.
- Class imbalance shifts logits.
- Multi-task training bends the score scale.

Stage 3 is where the model meets reality. The held-out set is a mirror of production. By fitting a calibrator on unseen labeled pairs, you measure exactly how much stage-2 outputs deviate from honest probabilities, then bolt on a 1-2-parameter correction.

Beauty: even though you only have 10K calibration pairs, the calibrator has only 1-2 parameters — 10K is plenty. Compare to 22M model parameters where 10K would be wildly insufficient.

**Tiny worked Platt example.**

Calibration pairs:

| raw_logit | label |
|---|---|
| -2.1 | 0 |
| -0.5 | 0 |
| 0.8 | 1 |
| 1.6 | 1 |
| 3.2 | 1 |

Fit logistic regression → say it converges to `a=0.7, b=-0.2`.

At inference, a new pair scores raw_logit=1.0. Calibrated score:
```
sigmoid(0.7 * 1.0 - 0.2) = sigmoid(0.5) = 0.622
```

That 0.622 means "in our held-out set, raw logits like this came back ~62% relevant on average" — a real probability you can threshold.

Without stage 3, you'd read the raw logit directly, and its meaning would shift query by query.

**One-line answer.** No exhaustive coverage. Calibration comes from training on a representative distribution + running a labeled held-out set through the trained model + fitting a 1-2-parameter correction (temperature/Platt/isotonic) that squashes raw outputs into honest probabilities. The pipeline assumes the held-out set looks like production, which is why calibrated rerankers need recalibration when domains shift.

**Gloss**

- **representative sample** — a small labeled set drawn from the same distribution as deployment data. *Here*: 10K calibration pairs must look like real production queries.
- **distribution (stats)** — the pattern of frequencies of inputs/outputs. *Here*: "training distribution" = the kinds of queries/docs in the training data; "production distribution" = what shows up at deployment.
- **generalization** — model's ability to handle unseen inputs. *Here*: how the reranker scores pairs it never saw using patterns learned from training pairs.
- **held-out / validation set** — labeled data deliberately excluded from training to fairly measure unseen-input performance. *Here*: the calibration set in stage 3.
- **continual learning** — re-training or re-tuning periodically as new data arrives. *Here*: Cohere recalibrates quarterly to keep stage-3 corrections honest.
- **drift** — data distribution slowly changing over time. *Here*: a 2024-medical-query-calibrated reranker can go uncalibrated on 2026 medical queries as terminology evolves.
- **logistic regression** — simple statistical model predicting a probability via `sigmoid(weighted sum)`. *Here*: the engine behind Platt scaling.
- **squash function** — a function mapping any real number into a bounded range like (0, 1). *Here*: sigmoid is the squash; temperature scaling adjusts how aggressively it squashes.
- **post-hoc** — re-glossed: Latin "after this." *Here*: stage 3 happens AFTER stages 1-2 and is bolted on.

---

### Q7 — Explain BCE (binary cross-entropy) in detail.

**A.** Binary cross-entropy is the workhorse loss for binary classification — and the reason calibration is even theoretically possible.

**What it measures.** A single number representing "how wrong was your predicted probability?"
- `y` — true label, either 0 or 1.
- `p` — model's predicted probability that label is 1. Real number in (0, 1).
- Output — non-negative. Zero when perfect, grows fast as wrongness grows.

**Formula.**
```
BCE(y, p) = -[ y · log(p) + (1 - y) · log(1 - p) ]
```

Two cases bolted together:
- y = 1 → second term zeros → `-log(p)` → reward p close to 1.
- y = 0 → first term zeros → `-log(1 - p)` → reward p close to 0.

In one line: **penalty = -log(your confidence in the correct answer).**

**Why log? Three angles converging on the same answer.**

**(1) Steepness at zero.** `-log(p) → ∞` as p → 0:

| p | -log(p) |
|---|---|
| 0.99 | 0.01 |
| 0.50 | 0.69 |
| 0.10 | 2.30 |
| 0.01 | 4.61 |
| 0.001 | 6.91 |
| → 0 | → ∞ |

Confidently-wrong predictions are catastrophic. Forces the model to **hedge** — never fully commit to 0 or 1 unless training evidence overwhelmingly supports it. That hedging is what makes BCE-trained outputs meaningful probabilities, not hard 0/1 labels. A linear penalty like `(1 - p)` would lack this — capped at 1.0 even at p = 0, no fear of extreme confidence.

**(2) Information theory.** `-log(p)` is the **self-information** or **surprise** of an event with probability p. Weather analogy: weatherman says 1% chance of rain → it rains → you're shocked, surprise ≈ 4.6 units. Says 99% → rain → unsurprising, ≈ 0.01 units. BCE is **expected surprise** under the model's predicted distribution given true labels. Minimizing surprise = matching true distribution = optimal coding. Shannon 1948.

**(3) Maximum likelihood.** Bernoulli distribution: `P(y=1) = p`, `P(y=0) = 1-p`. Likelihood of observing label y given prediction p:
```
P(y | p) = p^y · (1-p)^(1-y)
```
Log it:
```
log P(y | p) = y · log(p) + (1-y) · log(1-p)
```
Negate:
```
-log P(y | p) = BCE(y, p)
```

**BCE is exactly the negative log-likelihood of Bernoulli.** Minimizing BCE = maximum likelihood estimation. Provably optimal asymptotic properties.

**Why BCE produces calibrated outputs (gradient argument).**

Derivative:
```
dBCE/dp = (p - y) / (p · (1 - p))
```

Zero **exactly when p = y**.

Over a population: 1M pairs with identical features, 70% relevant (y=1). The loss-minimizing p across this population is exactly **0.7**. The model is mathematically incentivized to output empirical probability — calibration emerging straight from the loss. Distribution shifts and hard-negative mining bend this in practice (hence Q6's stage 3), but the theoretical pull is real.

Contrast pairwise margin loss: gradient is zero whenever `p_pos > p_neg + margin`, regardless of absolute values. Optimizes order, ignores absolute calibration.

**Worked examples.**

| y | p | BCE | interpretation |
|---|---|---|---|
| 1 | 0.99 | 0.01 | confidently right |
| 1 | 0.80 | 0.22 | mostly right |
| 1 | 0.50 | 0.69 | uncertain |
| 1 | 0.20 | 1.61 | wrong |
| 1 | 0.01 | 4.61 | confidently wrong |
| 0 | 0.01 | 0.01 | confidently right |
| 0 | 0.99 | 4.61 | confidently wrong |

Asymmetry: confidently-wrong is ~3× the cost of moderately-wrong. That's the calibration-forcing pressure.

**Training loop mechanics.**

```python
import torch.nn as nn
loss_fn = nn.BCEWithLogitsLoss()        # combines sigmoid + BCE
logits = model(query_doc_batch)         # raw outputs, not sigmoid'd
loss = loss_fn(logits, labels)          # labels 0.0 or 1.0
loss.backward()
optimizer.step()
```

`BCEWithLogitsLoss` over `BCELoss + sigmoid` for **numerical stability** — uses log-sum-exp trick to avoid float32 blowup at extreme logits.

**Why not MSE?**
1. **Vanishing gradient.** MSE+sigmoid has `dMSE/dlogit ∝ (p-y) · p · (1-p)`. As p saturates near 0/1, the `p(1-p)` term kills the gradient. BCE+sigmoid is just `(p-y)` — clean, never vanishes.
2. **Wrong probabilistic assumption.** MSE assumes Gaussian errors; binary outcomes are Bernoulli. Mismatched → miscalibrated.
3. **No information-theoretic justification.** MSE is arbitrary; BCE is principled.

**Multi-class generalization.** For >2 classes (e.g., TREC graded relevance 0/1/2/3), BCE → **categorical cross-entropy**:
```
CE(y, p) = -Σ y_i · log(p_i)
```
where y is one-hot and p is softmax distribution. BCE is the 2-class special case (collapse to single p since `p_0 = 1 - p_1`).

**One-line mental model.** BCE is the negative log-likelihood of Bernoulli — `-log(model's confidence in the correct answer)` — chosen because (a) the log shape brutally penalizes confident wrong predictions, (b) it's the maximum-likelihood estimator for binary outcomes, (c) its gradient is zero exactly when prediction equals empirical probability, making it inherently calibration-friendly.

**Gloss**

- **binary cross-entropy (BCE)** — loss function for binary classification. *Here*: the standard reranker training objective when calibrated probabilities matter.
- **entropy (information-theoretic)** — average "surprise" of a probability distribution. *Here*: BCE measures the model's expected surprise on true labels.
- **self-information / surprise** — `-log(p)` of an event with probability p. *Here*: rare events that occur carry high surprise; common events do not.
- **maximum likelihood estimation (MLE)** — pick parameters making observed data most probable. *Here*: minimizing BCE = MLE for Bernoulli.
- **likelihood** — probability of observed data under a model. *Here*: `P(y|p) = p^y(1-p)^(1-y)` is the Bernoulli likelihood.
- **Bernoulli distribution** — math model for one coin flip with bias p. *Here*: the underlying probability model BCE assumes.
- **vanishing gradient** — gradients so small learning stalls. *Here*: a problem MSE+sigmoid suffers from; BCE+sigmoid avoids it.
- **numerical stability** — keeping computations from overflowing/underflowing in floating-point. *Here*: BCEWithLogitsLoss uses log-sum-exp to stay safe at extreme logits.
- **log-sum-exp trick** — numerical technique for computing `log(Σ exp(x))` without overflow. *Here*: how PyTorch keeps BCEWithLogitsLoss stable.
- **one-hot vector** — a vector with exactly one 1 and rest 0s, encoding a class label. *Here*: how multi-class labels are represented in categorical cross-entropy.
- **hedge / hedging** — spread your bet to limit loss. *Here*: BCE forces models to hedge away from 0/1 extremes unless training evidence overwhelms.

---

### Q8 — Plain-English summary of Q3–Q7 (skip the deep dives, read this)

**A.** The simple version, no math.

**Bi-encoder vs cross-encoder.** Bi-encoder processes query and doc **separately**, gives two vectors, compares with cosine. Used in lessons 1–5. Cross-encoder feeds query and doc **together** as one input, gives one score. More accurate (can compare each query word against each doc word). Slower (must run fresh per query, can't pre-compute). Cross-encoder = the reranker layer.

**How the score is produced.** The model is a black box with millions of tiny dials. Feed in `(query, doc)`, the dials process it through layers of attention, one number pops out — the score. The dials were set during training.

**How training works.** Show the model thousands of `(query, doc, relevant?)` examples. Model guesses a score. Compare to truth. Adjust dials slightly. Repeat millions of times. After training, the dials produce reasonable scores even on never-seen pairs.

**What "calibrated" means in one sentence.** A calibrated score is an **honest** score. "0.7 calibrated" = "out of all pairs ever scored 0.7, about 70% are actually relevant." Uncalibrated 0.7 = "higher than 0.6, lower than 0.8" — ranking only, the absolute number is not trustworthy as a probability.

**Why most rerankers are uncalibrated.** They're trained to rank (put best doc first), not to tell you the actual probability. That gives sharp orderings but the score numbers don't reliably mean what they look like.

**How calibrated rerankers get it right.** After normal training, an extra step:
1. Run the model on a few thousand labeled examples it never saw.
2. See where the scores end up vs. truth.
3. Apply a tiny math correction so numbers match reality.

That extra step is why Cohere costs more — paying for the calibration pipeline.

**BCE in one paragraph.** A "how wrong was your guess?" rule used during training. Punishes the model **harder** when it's confident AND wrong than when it's unsure AND wrong. Forces caution on extreme predictions. That caution is what makes BCE-trained scores feel like real probabilities.

**Bottom line for production RAG.** You don't train rerankers. You call an API (Jina, Cohere) or load a pre-trained model (BGE, ms-marco-MiniLM). The mechanics above only matter when:
1. You need calibrated scores for threshold rules ("abstain below 0.5") → pick a calibrated reranker.
2. You're debugging why reranking doesn't help → understand bi/cross-encoder limits and GIGO.
3. You're picking between options → calibrated costs more, raw is cheaper.

For everyday use: **pick a reranker, slot it after hybrid retrieval, measure on your eval set, ship.**

---

### Q9 — What are `[CLS]` and `[SEP]` in `[CLS] query [SEP] doc [SEP]`?

**A.** Two special tokens that BERT-family transformers use as structural anchors. Not real words — placeholder slots the model is trained to recognize.

**`[CLS]` — the summary slot.** Always at position 0. Placeholder where the model packs a learned summary of the whole input by the time it reaches the last layer. The score head only reads from CLS. Analogy: the **executive summary** page of a report — the score head reads page 1, the full report is below.

**`[SEP]` — the boundary marker.** A divider. Goes between different pieces of input and at the end. Tells the model "the thing before this is different in role from the thing after." Analogy: `---` in markdown, or a page break in a book.

**The cross-encoder format:**
```
[CLS] bake a cake [SEP] preheat oven 350, mix flour and sugar [SEP]
```
- `[CLS]` → summary slot.
- `bake a cake` → query tokens.
- `[SEP]` → query ends, doc starts next.
- `preheat oven...` → doc tokens.
- `[SEP]` → input ends.

After the transformer processes this, the CLS vector contains a learned summary of the (query, doc) relationship. That vector goes through the score head → one number → relevance.

**Why needed:**
- CLS gives the model a guaranteed, consistent slot for the summary. Without it, you'd have to pick some arbitrary token's vector as the summary — messy and inconsistent across inputs.
- SEP signals "where does input A end and input B begin." Critical for cross-encoders because the model needs to know which tokens are query (the question) vs. doc (the candidate answer). Attention can then learn role-specific patterns.

**Token IDs.** Real entries in the vocabulary. In BERT/MiniLM:
- `[CLS]` = token ID 101
- `[SEP]` = token ID 102

The tokenizer adds them automatically when you call `tokenizer(query, doc)`. You don't write them by hand.

**Mental model.** `[CLS]` = "summary goes here." `[SEP]` = "boundary, different thing on the other side." Everything else is content.

**Gloss**

- **special token** — a token in the model's vocabulary that's not a real word — used as a structural marker. *Here*: CLS and SEP are the two main ones for BERT-family models.
- **placeholder / slot** — a fixed position reserved for a specific role. *Here*: CLS is the slot reserved for the summary the model produces.
- **boundary marker** — a signal that one section ends and another begins. *Here*: SEP separates query from doc so attention can treat them as different roles.
- **executive summary** — the short overview at the start of a long document. *Here*: how to think of CLS — the model's compact summary the final score-head reads.

---

### Q10 — Calibration clarification: does "uncalibrated" mean the score 0.04 is somehow wrong? And does a calibrated 0.04 mean "definitely terrible"?

**A.** The confusion is reading "uncalibrated" as if the **number itself** were unreliable. It's not. Both calibrated and uncalibrated rerankers compute a real deterministic score. Jina really did output 0.04 for that pair — a true reading.

The actual meaning: **uncalibrated → the number's interpretation shifts between queries**. Same digits, different real-world implications depending on context.

**Thermometer analogy.** Two thermometers, both displaying 30°C:
- **Calibrated** — reads 30°C → it's actually about 30°C. Always.
- **Uncalibrated** — reads 30°C → could be 30°C, 15°C (biased high), or 42°C (biased low). The display is real; you just don't know what it implies about reality.

**For rerankers:**

Jina outputs 0.04. The number is real. The doubt is what 0.04 **means** about relevance.
- Query A (broad query, large corpus): 0.04 might genuinely mean "irrelevant — model correctly low-scored a non-match." → bad, abstain.
- Query B (narrow query, small corpus): 0.04 might be the highest score among candidates — "best I could find, can't tell you absolute relevance." → could be the right answer.

Same 0.04, opposite implications. Why you can't write `if score < 0.1: abstain` and trust it across queries.

**Does calibrated 0.04 = "really terrible"?** Yes — that's exactly what calibration buys.

Calibrated reranker:
- 0.04 → "~4% chance relevant" → trustworthy across queries.
- 0.50 → "~50/50, uncertain."
- 0.85 → "~85% relevant, strong match."

Holds regardless of query/corpus/domain (within the calibration distribution). With Cohere/zerank-2, you can write `if top < 0.3: refuse to answer` and trust it across all queries. That trust is what costs $2.40/1k vs Jina's $0.30/1k.

**Honest caveat.** Even calibrated, "0.04 = 4% relevant" is **statistical**, not deterministic. Across 1M pairs scored 0.04, ~40K (4%) would be relevant. Most aren't, some are. Confident statistical behavior, not single-pair certainty. Still vastly more useful than uncalibrated where 0.04 could mean 4%, 60%, or 80% depending on query.

**One-line answer.** The number 0.04 is real either way. Calibrated → 0.04 reliably means "~4% relevant" across all queries → actionable. Uncalibrated → 0.04 could mean "no match" or "best available" depending on the query → only useful within-query for ranking, not as an absolute threshold.

**Gloss**

- **deterministic** — same input → same output every time. *Here*: model scoring is deterministic; same `(query, doc)` always returns the same number.
- **interpretation** — what a number means in real-world terms. *Here*: calibration is about reliable interpretation, not about whether the computation was correct.
- **bias (statistical)** — a systematic shift away from truth. *Here*: an uncalibrated thermometer's readings systematically deviate from real temperature.
- **statistical guarantee** — a property holding across many samples on average, not on any single sample. *Here*: "0.04 = 4% relevant" holds across thousands of pairs, not as certainty for any one pair.

---

### Q11 — What does "narrow query" mean? Is it narrow for the model?

**A.** "Narrow" is about the **query** (or sometimes the **corpus**), not the model.

**Narrow query** = highly specific, niche, technical, rare vocabulary, few candidate matches. Examples:
- "kubernetes pod autoscaler oscillating during traffic spikes"
- "Cohere Rerank 4 Pro nDCG benchmark on BEIR-fiqa"
- "rate limit retry-after header for Stripe webhook idempotency keys"

**Broad query** = common language, common topic, many matches. Examples:
- "how do I bake a cake"
- "best coffee shop near me"

**Why narrow queries produce confusing scores (uncalibrated reranker):**

1. **Less training data for this shape.** The model has seen fewer queries like this during training — its scores end up systematically lower than they "should" be on these.
2. **Corpus may have only a partially-relevant doc.** Best available is not a great match — model honestly scores it low even though it's useful info.

So 0.04 on a narrow query can be the model's honest "best I found, can't be confident in absolute terms" — NOT "irrelevant garbage." The same 0.04 on a broad query (well-covered shape) usually does mean "irrelevant."

**Narrow corpus** — a small/domain-specific document set. Even normal queries can produce low best-scores because the corpus genuinely lacks great matches. With uncalibrated rerankers, low absolute score is ambiguous between "no match exists" and "corpus is narrow."

**How calibrated rerankers handle this.**

- 0.04 always means "4% relevant" regardless of query type. Interpretation is fixed.
- BUT: for narrow queries where the corpus actually contains the best partial match, the calibrated reranker will honestly score that best-available doc at, say, 0.30 — reflecting genuine relevance probability.
- You can then write `if top > 0.3: show; else: abstain` and trust it across narrow and broad queries equally.

Calibration fixes the **interpretation problem**, not the **availability problem**. If the corpus genuinely lacks the answer, both calibrated and uncalibrated rerankers correctly score everything low — but only the calibrated one tells you that low score is honest.

**One-line answer.** "Narrow" describes the query/corpus, not the model. Narrow queries have rare vocabulary and few candidates; uncalibrated rerankers score them systematically low. Calibrated rerankers fix this: 0.04 always means 4% no matter the query shape.

**Gloss**

- **narrow query** — a highly specific/niche query with rare vocabulary and few candidate matches. *Here*: at the edges of the reranker's training distribution.
- **broad query** — a common, generic query with many candidate matches. *Here*: well-covered by training data.
- **narrow corpus** — a small or domain-specific document set. *Here*: a corpus that may genuinely lack good matches for some queries.
- **comfortable zone (model)** — region of input space where the model has plenty of training data. *Here*: queries similar to MS MARCO's Bing queries are in the comfortable zone for ms-marco-MiniLM.

---

### Q12 — Can we use an LLM for reranking? Can it give calibration? And can we batch all queries in a single rerank call?

**A.** Two questions, full answers below.

**Part 1 — LLMs as rerankers.**

Yes, real production pattern. Two flavors:

- **Pointwise**: call the LLM once per `(query, doc)` pair, ask "is this relevant? Score 0-10." Repeat for every candidate. Slow (N calls).
- **Listwise** (the smart way): one call for whole top-N batch — "rank these 10 docs by relevance." Production names: **RankGPT**, **RankZephyr**, **RankLlama**.

Common LLM rerankers: GPT-4/4-mini, Claude Sonnet/Haiku, Cohere Command R+, Qwen3, RankLlama (open-source).

**Why LLMs win:**
- More accurate on nuanced/reasoning queries ("doc that explains X without contradicting Y").
- Can produce reasoning/explanations along with the ranking.
- Multilingual without extra setup.

**Why LLMs lose:**
- **Latency**: 500-2000ms vs 50-200ms for dedicated rerankers (~10x slower).
- **Cost**: $1-$10 per 1k queries vs $0.30-$2.40 for Jina/Cohere (~5-30x more expensive).
- **Non-determinism**: temperature > 0 → different ranks on retry.
- **Token limits**: large doc batches may not fit in context.
- **Score quality**: "0-10 scores" from prompts are noisy and inconsistent.

**Calibration with LLMs.** Default LLM-as-judge scores are **NOT calibrated**. LLMs prompted "give a relevance score" reflect training/prompt biases more than real probabilities. They're famously over-confident — tend to say "9/10" for almost anything vaguely relevant.

You CAN get more calibrated outputs via tricks:
1. **Logprob-based scoring.** Ask "Is this relevant? Yes/No," extract the logprob of the "Yes" token. Closer to a probability, still over-confident, needs post-hoc calibration.
2. **Calibration training.** Some research trains LLMs to output well-calibrated confidence. Claude in 2026 has improved here.
3. **Post-hoc calibration on LLM outputs.** Same Platt/isotonic trick from Q6 — bolt a calibrator on top of LLM scores.

**2026 reality.** Dedicated rerankers (Cohere Rerank 4 Pro, ZeroEntropy zerank-2) are still **better-calibrated** than LLM-as-judge. But LLM rerankers are often **more accurate on hard queries**. Production sweet spot:
1. Cheap retriever (hybrid) → top 50.
2. Mid-cost dedicated reranker (Jina, BGE) → top 10.
3. Expensive LLM reranker (only if quality demands) → top 3.

LLM costs only paid on final ~10 candidates, not whole corpus.

**Part 2 — Can we batch all queries with their docs in a single call?**

Three interpretations, three answers:

**(A) One query + all candidate docs in one call.** Yes — already what we do. Both Jina and Cohere APIs accept one query + a list of docs per request. Local rerankers batch all pairs in one forward pass. Optimal default.

**(B) Multiple queries + respective docs in one call (multi-query batch).**
- **Dedicated APIs (Jina, Cohere)**: NO. One query per call by design. For 100 queries, fire 100 concurrent API calls.
- **Local rerankers** (sentence-transformers, BGE, ms-marco-MiniLM): YES — model accepts any list of `(query, doc)` pairs in a single forward pass. So `[(q1, d1), (q1, d2), (q2, d3), (q2, d4)]` works.
- **LLMs**: technically yes (stuff multiple queries in prompt), but quality degrades fast — model mixes up which doc belongs to which query. Almost no one does this; they parallelize via concurrent calls instead.

**(C) Listwise** (one query + N docs, model ranks the list as a whole): yes, the smart pattern for LLMs. Just a fancier version of (A).

**Why APIs don't support multi-query batching:**
- Cross-encoder is per-pair anyway. No architectural advantage to mixing queries.
- API simplicity — "one query, N candidates → ranked" is natural shape.
- Per-call billing maps cleanly to per-query.
- Concurrent calls handle throughput easily.

**Practical recommendations for 100 queries:**
- **Jina/Cohere**: 100 concurrent API calls. ~200-300ms wall-clock if parallelized.
- **Local**: one big batch of all `(query, doc)` pairs in one or two forward passes. Fastest on a GPU.
- **LLM**: 100 concurrent API calls. Don't stuff into one prompt.

**One-line answers:**
- LLMs for rerank: yes, real technique, sometimes more accurate but slower/more expensive; default uncalibrated, can be made calibrated; dedicated rerankers still win on calibration in 2026.
- Multi-query batching: API rerankers are one-query-at-a-time (parallelize concurrently); local rerankers can batch any combination; LLMs can technically batch but quality degrades.

**Gloss**

- **listwise reranking** — give the model the whole list at once and ask for a ranked output. *Here*: RankGPT-style pattern; one LLM call replaces N pointwise calls.
- **pointwise reranking** — score each `(query, doc)` pair independently. *Here*: one call per pair; what dedicated cross-encoders do.
- **logprob** — the log of a probability. LLMs internally compute these for every possible next token. *Here*: extracting `logprob("Yes")` gives a closer-to-calibrated relevance signal than asking for a 0-1 score.
- **non-deterministic** — gives different outputs on the same input. *Here*: LLMs at temperature > 0 can rank docs differently on retry.
- **concurrent calls** — multiple API requests fired in parallel. *Here*: how production systems handle "many queries to rerank" without multi-query batching.
- **temperature (LLM)** — a parameter controlling output randomness. *Here*: temperature 0 = deterministic; > 0 = sampling, different runs differ.

---

### Q13 — What is a "forward pass"?

**A.** One trip of an input through the model from start to finish — all the math from input layer to output layer, producing one prediction. The model "thinking once" about an input.

Cost of one forward pass is roughly fixed — depends on model size and input length, not on what task you're using it for.

For the cross-encoder reranker:
- Input: one `(query, doc)` pair.
- Forward pass: pair flows through 6 transformer layers.
- Output: one relevance score.

**One `(query, doc)` pair = one forward pass.** Reranking 15 candidates = 15 forward passes (typically batched into one GPU call).

**Why `O(N_candidates × forward_pass)` matters.** Reranker total cost = number of candidates × fixed cost per pass. Scales linearly with candidates. Crucially, this cost is **bounded** — does NOT depend on corpus size. Reranker cost is the same whether your corpus is 30 tickets or 30 million docs, because you only forward-pass the candidate set, not the whole corpus.

That's why two-stage retrieval works: the slow cross-encoder is only paid on the top-N candidates the fast retriever already shortlisted.

**Gloss**

- **forward pass** — one full trip through a neural network from input to output. *Here*: the unit of compute cost — one pair scored = one forward pass.
- **bounded cost** — a cost that doesn't grow with the size of some other thing. *Here*: reranker cost grows with N_candidates, NOT with corpus size, so reranking stays cheap on huge corpora.

---

### Q14 — Why does the tuning playbook say "add reranker BEFORE hybrid"? Doesn't reranker come AFTER hybrid?

**A.** Two different orderings — both correct, answering different questions.

**Pipeline order** (what runs at query time):
```
query → retriever (hybrid: dense + BM25 + RRF) → top-15 → reranker → top-5 → LLM
```
Reranker is **after** hybrid in data flow. It refines whatever candidates the retriever shortlists.

**Tuning order** (which layer to ADD next when improving a RAG):
```
1. Chunk well.
2. Add reranker.
3. Add hybrid.
4. Swap embeddings last.
```
This is the playbook for "which lever to pull next?" — not runtime execution.

**Why add reranker before adding hybrid (the ROI argument):**

Starting from a working dense-only RAG:

| | Add reranker | Add hybrid |
|---|---|---|
| Quality lift | +25-40% on hard queries | +5-15% depending on corpus |
| Effort | ~1 hour (one API call, sort) | ~half a day (BM25 index, RRF, over-fetch, RRF dilution checks) |
| Tuning knobs | Minimal (top-N size) | Many (k1, b, RRF k, over-fetch) |
| Failure modes | GIGO only | RRF dilution on prose-heavy corpora |
| Universal? | Helps any retriever | Conditional — helps when queries have rare keywords/codes |

Reranker = bigger lift, less work, fewer failure modes, universal benefit. So add it first. Then add hybrid as the next ~10% improvement.

**Why "swap embeddings last":** Re-embedding the entire corpus is expensive (compute, time, money) and uncertain — a new model might be marginally better or worse. Only worthwhile after steps 1-3 are exhausted.

**Summary table:**

| | Pipeline order (runtime) | Tuning order (build) |
|---|---|---|
| Describes | Data flow at query time | Order of improvements |
| Where reranker | After hybrid | Before hybrid |
| Why | Reranker refines retriever output | Reranker has bigger ROI |

**One-line answer.** Pipeline order at runtime: hybrid → rerank → LLM (reranker after hybrid). Tuning order when adding layers: chunk → rerank → hybrid (reranker before hybrid). The playbook is about what to add next — reranker first because it's bigger lift for less effort. Both orderings are correct; they answer different questions.

**Gloss**

- **pipeline order** — sequence of stages at runtime when handling a query. *Here*: how data flows through the system in production.
- **tuning order** — sequence of layers added when building/improving a system. *Here*: playbook for "what to do next" when iterating on RAG quality.
- **bang for buck / ROI** — return on investment; improvement per unit of effort. *Here*: reranker delivers more quality lift per hour than hybrid does.
- **lever** — a control you can pull to change a system's behavior. *Here*: chunking, reranking, hybrid, embeddings are the four main RAG quality levers.

---

### Q15 — Live demo run analysis (all 4 retrieval modes, 3 engineered queries)

**A.** Salman's actual run output and the patterns it reveals — the empirical anchor for everything in this lesson.

**Run output:**

```
Query: "users see freeze but not crash when opening attachments"
Dense  [648 ms]         Hybrid (RRF)  [503 ms]  Hybrid+Rerank API  [1620 ms]Hybrid+Rerank Local  [1527 ms]
1. ticket-21 (0.612)    1. ticket-03 (0.0931)   1. ticket-21 (0.643)      1. ticket-21 (+4.66)
2. ticket-03 (0.547)    2. ticket-21 (0.0911)   2. ticket-03 (0.293)      2. ticket-28 (+2.11)
3. ticket-17 (0.452)    3. ticket-05 (0.0825)   3. ticket-28 (0.286)      3. ticket-03 (-2.60)
4. ticket-28 (0.428)    4. ticket-17 (0.0805)   4. ticket-05 (0.076)      4. ticket-05 (-6.04)
5. ticket-24 (0.370)    5. ticket-07 (0.0761)   5. ticket-17 (0.065)      5. ticket-15 (-8.39)

Query: "ATLAS-7700 unit takes two minutes to reach ready state on cold power-on"
Dense  [698 ms]         Hybrid (RRF)  [828 ms]  Hybrid+Rerank API  [1404 ms]Hybrid+Rerank Local  [586 ms]
1. ticket-11 (0.755)    1. ticket-11 (0.0952)   1. ticket-11 (0.931)      1. ticket-11 (+8.57)
2. ticket-27 (0.463)    2. ticket-27 (0.0909)   2. ticket-27 (0.161)      2. ticket-27 (-4.90)
3. ticket-15 (0.311)    3. ticket-15 (0.0851)   3. ticket-09 (0.104)      3. ticket-15 (-9.42)
4. ticket-29 (0.265)    4. ticket-29 (0.0787)   4. ticket-24 (0.088)      4. ticket-09 (-9.93)
5. ticket-28 (0.252)    5. ticket-19 (0.0785)   5. ticket-15 (0.080)      5. ticket-19 (-11.17)

Query: "kubernetes pod autoscaler oscillating during traffic spikes"
Dense  [553 ms]         Hybrid (RRF)  [995 ms]  Hybrid+Rerank API  [1144 ms]Hybrid+Rerank Local  [580 ms]
1. ticket-18 (0.323)    1. ticket-02 (0.0792)   1. ticket-06 (0.043)      1. ticket-11 (-11.41)
2. ticket-26 (0.320)    2. ticket-11 (0.0789)   2. ticket-22 (0.043)      2. ticket-26 (-11.42)
3. ticket-22 (0.277)    3. ticket-06 (0.0755)   3. ticket-04 (0.036)      3. ticket-06 (-11.43)
4. ticket-23 (0.268)    4. ticket-09 (0.0656)   4. ticket-26 (0.034)      4. ticket-09 (-11.43)
5. ticket-27 (0.259)    5. ticket-07 (0.0643)   5. ticket-11 (0.029)      5. ticket-27 (-11.43)
```

**Query A — "freeze but not crash" (RERANKER WIN)**

- Dense correctly puts ticket-21 at rank 1.
- Hybrid (RRF) WRONGLY puts ticket-03 (crash) at rank 1 — BM25 over-weighted the keyword "crash" in the query, even though it's negated. Classic hybrid failure mode: lexical retrieval can't read "but not."
- Both rerankers fix it — ticket-21 promoted to rank 1 by both API and local.
- API and local **agree on the winner** (ticket-21) but **disagree at rank 2-3**: API picks ticket-03 second, local picks ticket-28. Different rerankers, different margin judgments — don't treat any one as gospel.

This is the cleanest "reranker beats hybrid" demo in the lesson. The negation polarity ("but not crash") is exactly the kind of signal only joint cross-attention can catch.

**Query B — "ATLAS-7700 cold power-on" (RERANKER NEUTRAL)**

- All 4 modes agree: ticket-11 at rank 1.
- Local reranker scores ticket-11 at **+8.57** with a big gap to rank 2 (-4.90). Wide spread = high cross-encoder confidence in the winner.
- Reranker doesn't change the answer here, but ADDS confidence. Teaching moment: reranking isn't a universal boost — measure per-query or you'll pay latency with no gain.

**Query C — "kubernetes pod autoscaler" (GIGO)**

- Local rerank scores: **-11.41, -11.42, -11.43, -11.43, -11.43** — all clustered at the floor.
- Textbook GIGO signature. The model is flat-lining: every candidate is near-zero relevance.
- After sigmoid, -11.43 ≈ 0.00001 — basically zero probability.
- If this reranker were CALIBRATED, the rule `if top_score < 0.3: abstain` would correctly refuse to answer. Currently you can't trust absolute numbers, but the cluster pattern (everything tied at the floor) is itself a useful diagnostic signal — flat distribution = "no good answer in candidate set."

**Score format observation.**

- Local reranker (ms-marco-MiniLM): **raw logits** — signed numbers like +8.57, -11.43. Unbounded.
- Jina API: **sigmoid-squashed** [0, 1] scores. Bounded but still uncalibrated.

Same cross-encoder family, different output conventions. Apply sigmoid to local logits and they'd be in [0, 1] but still uncalibrated. Connects directly to Q3's calibrated-vs-raw distinction.

**Latency observations.**

| Mode | Latency | Where the time goes |
|---|---|---|
| Dense | ~600 ms | Chroma + Jina query embedding (network round-trip) |
| Hybrid | ~500-1000 ms | Chroma + BM25 + RRF fusion |
| Hybrid + API rerank | ~1100-1600 ms | + Jina rerank network round-trip |
| Hybrid + local rerank | ~580-1500 ms | + CPU forward pass on 15 pairs (first call cold-cache, subsequent ~580 ms) |

Local rerank is free of network latency but pays in CPU. On a GPU it'd be 5-10× faster than CPU. On API the network round-trip dominates and stays roughly constant regardless of corpus size.

**Mental model for this run.**

- **Reranker WIN demo (A)**: hybrid's BM25 gets fooled by surface keywords + negation → reranker fixes it via joint attention.
- **Reranker NEUTRAL demo (B)**: hybrid already nails it → reranker doesn't change ordering but adds confidence (wide score spread).
- **GIGO demo (C)**: corpus genuinely doesn't contain the answer → reranker scores all candidates at the floor → flat distribution itself is a diagnostic.

These three queries cover the three real-world reranker outcomes you'll encounter in production.

**Gloss**

- **negation polarity** — whether a statement asserts (positive) or denies (negative). *Here*: "freeze but NOT crash" — BM25 sees "crash" but can't read the "not."
- **flat distribution** — many values clustered close together with no clear winner. *Here*: Query C's local scores all bunched at -11.4 — diagnostic signal that the model has no real preference.
- **diagnostic signal** — an observable pattern that tells you something about system state. *Here*: a flat reranker output pattern signals "no good answer exists, abstain."
- **margin (in ranking)** — the gap between adjacent ranks' scores. *Here*: ticket-11 at +8.57 vs ticket-27 at -4.90 is a wide margin = high confidence; tightly bunched scores = low confidence.

---

## Comprehension check (4/4 with depth)

**CQ1 — Why doesn't pre-computing all `(query, doc)` reranker scores work, while pre-computing doc embeddings DOES work for bi-encoder retrieval?**

Salman's answer: We can't enumerate all future queries, so per-pair pre-computation is impossible regardless. The actual asymmetry is that **bi-encoder doc embeddings are independent of the query** — embed once at indexing time, store, reuse for every future query. Only the query gets fresh-embedded at runtime, then cosine-compared. Cross-encoder is different: the score depends on **both** inputs jointly. There's nothing reusable to cache between queries — `rerank((query, chunk1), (query, chunk2), ...)` is fresh forward passes per pair, every time.

Verdict: Correct. Nailed the asymmetry between query-independent doc embeddings (bi-encoder, pre-indexable) and query-dependent joint scoring (cross-encoder, not pre-indexable).

**CQ2 — Retriever's top-15 are all off-topic for a class of queries. Does adding a reranker fix the problem?**

Salman's answer: No — GIGO. Reranker only reorders what's in the candidate set; if all candidates are garbage, the output is reordered garbage. Bonus connection: a **calibrated** reranker can DETECT this by giving uniformly low scores (top < 0.5), which lets you build an abstention rule. So while reranker can't FIX bad retrieval, calibrated reranker scores can SIGNAL that retrieval is bad.

Verdict: Correct + bonus cross-lesson connection. Bridges lesson 4 abstention with lesson 6 calibration as a unified production pattern. Excellent.

**CQ3 — Need an "I don't know" abstention feature. Stay with uncalibrated Jina v2 or switch to calibrated Cohere?**

Salman's answer: Switch to Cohere (path a). Uncalibrated 0.02 doesn't reliably mean "2% relevant" — could be the model's best on a narrow query where it's just systematically low-confidence. Calibrated 0.02 always means ~2% relevant, regardless of query, so threshold rules like `if top < 0.3: abstain` actually work.

Verdict: Correct production call. Workaround (b) is technically possible if budget-constrained — per-query relative rules like `if top1 - top2 < 0.05: abstain` (no clear winner) or `if top1 < 2 * median(scores): abstain` (top isn't above noise). These work without calibration but lose cross-query meaning. For a real product feature, switch to calibrated; workarounds are duct tape.

**CQ4 — Corpus heavy on error codes (ERR_4021) and SKUs (ATLAS-7700). Default playbook says "rerank before hybrid." Follow it or break?**

Salman's answer: Break from it. Add hybrid first. If dense-only can't surface codes/SKUs, the retriever's top-15 won't contain the right docs, and reranker can't fix that (GIGO). Hybrid (BM25) addresses the exact-match failure directly — surfaces the codes/SKUs into the candidate set. Reranker comes after hybrid, refining the now-correct candidate set.

Verdict: Correct conclusion AND correct reasoning. Small precision: it's not really a "chunking issue" — it's that **dense embeddings systematically struggle with rare exact-match tokens** because codes/SKUs lack semantic neighbors in the embedding space. Same end result, different root cause. The deeper meta-lesson: **playbooks are defaults, not rules — diagnose the failure pattern first, then pick the lever that addresses that specific pattern.**

**Mental model gained from this comprehension check:**
- Cross-encoder's value comes from joint attention, which is also why it can't be pre-indexed.
- Reranker is a refiner, not a fixer. It needs the retriever to do its job first.
- Calibrated scores unlock abstention features; uncalibrated scores require workarounds or just within-query ranking.
- Tuning playbooks are corpus-dependent. When the corpus has a specific failure pattern, prioritize the technique that addresses it.

---

## Challenge outcome — reranker REGRESSED on the cooking corpus (the eval did its job)

**Result:** rerank MRR=0.611 vs hybrid MRR=0.708 on the 6-question hard eval set. Delta = −0.097. The +0.15 lift target FAILED.

**Three queries diverged:**

| Query type | Expected | Hybrid MRR | Rerank MRR | Outcome |
|---|---|---|---|---|
| multi-recipe ambiguity ("longest start-to-finish") | chicken-tikka-masala | 0.00 | 0.33 | small improvement |
| negation polarity ("baked recipe NOT use garlic") | chocolate-chip-cookies | 0.25 | 0.00 | regression — cookies fell out of top-5 |
| cross-cutting comparison ("longest single hands-off step") | miso-ramen | 1.00 | 0.33 | major regression — miso-ramen demoted rank 1 → 3 |

The other 3 queries (paraphrase, mid-chunk detail, implicit inference) tied at MRR=1.0 — no room for reranker to add value because hybrid already nailed them.

**Why each divergent query went the way it did:**

1. **Multi-recipe ambiguity (small win).** Reranker's joint attention helped surface chicken-tikka-masala into top-5 where hybrid had it lower. The expected answer is debatable (multiple recipes claim ~1.5 hours total), but rerank moved in the right direction.

2. **Negation polarity (regression).** Both hybrid and rerank match on "garlic" and ignore "NOT." Cross-encoders trained on MS MARCO inherit MS MARCO's negation weakness — there's no special signal in their training to handle "NOT X" semantics. Rerank actually pushed cookies further down because it scored caesar-salad and lasagna higher (both contain "garlic" prominently, both are bread-adjacent → "baked"-ish). Production fix: query rewriting via LLM, or a dedicated NLI (natural language inference) step that reasons about negation.

3. **Cross-cutting comparison (major regression).** Cross-encoders score `(query, doc)` pairs **independently**. They cannot "compare across documents." The query "which recipe has the longest hands-off step" requires reading multiple recipes, extracting durations, and comparing — that's LLM-level reasoning. The cross-encoder just scores each recipe's likelihood of being relevant to "longest hands-off cooking step" as a phrase, and apparently caesar-salad (chilling overnight?) and lasagna (resting?) match the surface-level "hands-off" vibe better than miso-ramen's explicit "simmer for 1 hour."

**Three meta-lessons stacked in this failure:**

**Meta-lesson 1 — Reranker is NOT a universal upgrade.** Tour Query B already showed "rerank neutral." This challenge proved it can also **regress**. The eval is what catches this. Without the eval, you'd have shipped reranker assuming it helped, paid the +1.5s/query latency, and made some queries worse. **Always run the eval before shipping a "should-help" intervention.**

**Meta-lesson 2 — Corpus shape determines reranker ROI.**
- **Agent-1 (30 support tickets)**: engineered near-duplicates with semantic ambiguity → reranker shines (Query A flipped hybrid's wrong top-1).
- **User-1 (5 cooking recipes)**: clear domain boundaries between recipes, less semantic tangling → reranker has little room to add value, and where it does try, it regresses.

The wins from agent-1 don't transfer to user-1. **Reranker effectiveness is corpus-dependent. Test on YOUR corpus before deploying.**

**Meta-lesson 3 — Eval set design matters as much as system design.** The hard set bundled three question types with very different expected outcomes:
- Paraphrase + mid-chunk detail + implicit inference → reranker zone of strength.
- Multi-recipe ambiguity → reranker can help if the right doc is in the candidate pool.
- Negation + cross-cutting comparison → outside reranker's mechanical capability entirely.

Mixing failure-mode queries into a "does reranker help" eval muddied the signal. If you're testing whether reranker helps, only use queries where reranker mechanically CAN help. Test negation and cross-cutting separately — those need different solutions (query rewriting / LLM reranker / NLI).

**Production decision for this RAG:**
- Don't ship the cross-encoder reranker. Hybrid+overfetch already solves the easy cases; reranker doesn't earn its latency on this corpus.
- For cross-cutting / multi-doc reasoning queries, add an **LLM reranker** (Q12) — RankGPT or Claude as judge. Pay the latency where it actually earns its keep.
- For negation queries, add a query-rewriting step where an LLM rephrases "NOT X" into an explicit exclusion (post-retrieval filter or pre-retrieval reformulation).
- For everything else, hybrid is fine.

**The biggest insight from this challenge:** the 0.15 lift target was a **hypothesis**, not a goal. The eval falsified the hypothesis on this corpus. **That's the eval working.** Failed hypotheses are not failures of the work — they're successes of the measurement. Treating eval results as decisions, not as scores, is the production-grade mindset.

> **Evaluation isn't a vibe, it's a scorecard. And sometimes the scorecard says "don't ship."**

---

### Q16 — How does rerank "mess up" the order on the longest-hands-off-step query? Would calibration fix it?

**A.** Two questions, two answers.

**Part 1 — How rerank actually messes up cross-cutting queries.**

The mechanism is **pointwise scoring**. The reranker takes each `(query, doc)` pair INDEPENDENTLY and asks "is this doc relevant to this query phrase?" It never sees other docs at the same time → can't compare.

For 15 candidate chunks against query "longest single hands-off cooking step," the reranker runs 15 separate forward passes:
- `score(query, miso-ramen-simmer-chunk)` → some number
- `score(query, caesar-salad-chill-chunk)` → some number
- ... etc

Each score independent. **No mechanism to think "miso-ramen says 1 hour, caesar-salad says 30 min, miso-ramen wins on LONGEST."** It just scores surface-level relevance to the query phrase.

What does "surface-level relevance to 'longest single hands-off cooking step'" mean to a cross-encoder?
- "hands-off" semantically matches: rest, let it sit, chill, wait, without stirring
- "cooking step" semantically matches: instruction, step, phase
- "longest" — knows the WORD, doesn't reason about actual durations

So:
- Caesar-salad chunk uses "let it chill" / "rest" → high match to "hands-off" → rank 1
- Lasagna chunk uses "let it rest for 15 minutes" → matches "hands-off" → rank 2
- Miso-ramen chunk uses "simmer the broth for 1 hour" → "simmer" is ACTIVE not "hands-off" at surface → rank 3

**The reranker is answering "which doc is ABOUT hands-off cooking?" — NOT "which doc has the LONGEST hands-off step?"** Two different questions. Cross-encoder only handles the first.

**Why hybrid got it right by accident.** Dense embeddings capture the CONCEPT of "long cooking time" — miso-ramen's "1 hour simmer" embeds close to "long cooking" in vector space because the dense model has seen "1 hour" and "long" co-occurring in training. Reranker, being more literal about query-phrase match, threw away the conceptual win.

**Part 2 — Would calibration fix it?**

**No.** (Your intuition was right.)

Calibration changes the **absolute meaning** of the score (does 0.7 really mean ~70% relevant?). Does NOT change the **order**.

Uncalibrated Jina output:
```
caesar-salad:  0.62
lasagna:       0.55
miso-ramen:    0.41
```

After Platt scaling for calibration:
```
caesar-salad:  0.71  (now means ~71% relevant)
lasagna:       0.60  (now means ~60% relevant)
miso-ramen:    0.48  (now means ~48% relevant)
```

Same order. Caesar-salad still ranks first. Calibration relabels with honest probabilities — doesn't re-evaluate which doc is most relevant.

**Calibration's scope is score interpretation, not ranking quality.** Orthogonal axes:
- Better RANKING ← better model architecture, more training data, smarter loss, or a more capable reranker (LLM).
- Better CALIBRATION ← post-hoc Platt scaling / temperature tuning on held-out data.

A reranker can be:
- Calibrated + wrong-ordering (Cohere on this query)
- Uncalibrated + right-ordering (Jina on some queries)
- Calibrated + right-ordering (Cohere on most queries — what you pay for)
- Uncalibrated + wrong-ordering (Jina on negation/cross-cutting)

**Calibration only helps you decide WHEN TO ABSTAIN — doesn't help you pick a better top-1.**

**Part 3 — What WOULD fix this query.**

Different mechanism entirely:

1. **LLM reranker** (Q12). RankGPT-style — give the LLM all 5 candidates, ask "which has the longest hands-off step? Output recipe + duration." The LLM reads all 5 docs, extracts durations, compares numerically, outputs the right answer. This IS what cross-cutting comparisons need.

2. **Query understanding / decomposition.** Parse "longest single hands-off cooking step" into structured intent: `{aggregate: max, attribute: hands_off_duration}`. Query metadata directly OR run 2-step pipeline (retrieve duration phrases → numerical comparison step).

3. **Multi-hop retrieval.** Retrieve N candidates per recipe, extract duration mentions, build a small comparison table, then answer.

All three add **LLM-level reasoning** that a pointwise cross-encoder fundamentally lacks. The reranker isn't "broken" on this query — it's being asked to do something its architecture cannot do.

**One-line mental models:**
- **How rerank messes up cross-cutting**: pointwise scoring matches surface vocabulary to the query phrase, can't compare across docs, picks the doc most semantically similar to the WORDS instead of the doc that ACTUALLY ANSWERS the question.
- **Would calibration fix it**: no. Calibration relabels scores with honest probabilities but doesn't change order. Wrong order stays wrong, calibrated or not. To fix order you need a smarter reranker (LLM) or query decomposition.

**Gloss**

- **pointwise scoring** — scoring each `(query, doc)` pair independently, with no awareness of other candidates. *Here*: the cross-encoder's fundamental architecture; explains why it can't compare across docs.
- **cross-cutting query** — a query that requires synthesizing or comparing information across multiple documents. *Here*: "longest hands-off step" — needs to look at all recipes' durations and pick the max.
- **surface-level / surface vocabulary** — the literal words used in the text. *Here*: cross-encoders match surface vocabulary; doesn't reason about implicit relationships like "1 hour > 30 min."
- **orthogonal axes** — independent dimensions; changing one doesn't affect the other. *Here*: calibration and ranking quality are orthogonal — fixing one doesn't fix the other.
- **decomposition (query)** — breaking a complex query into simpler structured parts. *Here*: turning "longest hands-off step" into `{aggregate: max, attribute: hands_off_duration}`.
- **multi-hop retrieval** — running multiple rounds of retrieval, where later rounds use results from earlier rounds. *Here*: extract durations first, then compare them.

---

## Quizzes

End-of-lesson check covering the core concepts. Try answering before reading the answer.

### Quiz 1 — Why can't cross-encoder scores be pre-indexed?

**Q.** Bi-encoder doc embeddings can be computed once at ingest time, stored, and reused for any future query. Cross-encoder scores cannot be pre-computed and looked up. What's the architectural reason for this asymmetry?

**A.** Bi-encoder treats query and doc as **independent inputs** — `embed(query)` and `embed(doc)` are separate forward passes that never see each other. The doc vector is a function of the doc alone, so you can compute it whenever and reuse forever. Only the query needs fresh embedding at runtime, then cosine-compares against pre-stored doc vectors.

Cross-encoder fundamentally **takes both query and doc together** as a single concatenated input `[CLS] query [SEP] doc [SEP]`. The score depends on JOINT attention between query tokens and doc tokens. There is no "doc representation alone" that you could pre-compute — the score doesn't exist until you have both inputs at the same time. Hence: per-pair, per-query, no caching across queries.

### Quiz 2 — Why is Cohere Rerank 4 Pro 8× more expensive than Jina v2?

**Q.** Jina v2 is $0.30/1k queries, Cohere Rerank 4 Pro is $2.40/1k queries — same task (cross-encoder reranking), 8× price gap. Both are commercial APIs from established companies. What's behind the cost difference?

**A.** Two main drivers:
1. **Calibrated scores.** Cohere runs an explicit post-hoc calibration pipeline (likely temperature scaling + isotonic on a held-out labeled set, refreshed quarterly). That pipeline costs them ongoing labeling + ML ops. Jina's scores are uncalibrated raw model outputs — cheaper to produce.
2. **Model size + accuracy ceiling.** Cohere Rerank 4 Pro sits at 1627 ELO on public reranker benchmarks (vs Jina v2's lower position). Bigger models, more compute per query, more expensive infrastructure, more careful training curation.

You pay 8× for **trustable thresholds** (so you can write `if top < 0.3: abstain` and trust it across queries), plus a quality bump on hard queries. If you don't need calibration and the quality bump doesn't matter for your corpus, Jina is the rational pick.

### Quiz 3 — Negation queries failing — diagnose and propose

**Q.** Your hybrid+rerank RAG produces wrong answers on queries containing negation ("show me docs that do NOT mention X"). The reranker doesn't help — it might even hurt. What's the diagnosis, and what would you propose to fix it?

**A.** Diagnosis: cross-encoders trained on MS MARCO inherit MS MARCO's negation weakness. The training data has very few "NOT X" queries, so the model has not learned to invert relevance based on negation tokens. Both BM25 (no notion of polarity) and bi-encoders (negation-blind) compound the problem — the retriever surfaces docs that DO mention X (because they keyword-match), and the reranker ranks them by surface relevance to the query phrase, ignoring "NOT."

Three fixes, in order of effort:
1. **Query rewriting via LLM.** Pre-process: ask an LLM to convert "docs that do NOT mention X" into structured intent — retrieve normally, then post-filter to drop chunks containing X. Cheapest fix.
2. **NLI step (Natural Language Inference).** Add a small NLI model after retrieval that scores whether each doc CONTRADICTS or ENTAILS the query. Use the contradiction score as a re-ranking signal for negated queries.
3. **LLM reranker (RankGPT-style).** For negation-heavy use cases, a capable LLM can read the query and the doc and reason about polarity directly. Expensive but architecturally fits.

The shared insight: **you cannot fix a negation gap with a better cross-encoder. The architectural fix is a different type of model in the pipeline.**

### Quiz 4 — GIGO and over-fetch sizing

**Q.** What does "GIGO" mean for a two-stage retrieval pipeline, and how should it inform your decision about RERANK_OVERFETCH (the number of candidates the retriever passes to the reranker)?

**A.** GIGO = Garbage In, Garbage Out. The reranker can only reorder what's in the candidate set — if the right doc isn't in the top-N from the retriever, the reranker can't pull it in. Reranking is a refinement operation, not a recovery operation.

How this shapes RERANK_OVERFETCH:
- **Too small** (e.g., top-5): high risk of GIGO. Right doc might be at rank 8 in the retriever output and never reach the reranker. Reranker effectively gets bypassed for hard queries.
- **Too big** (e.g., top-100): cost grows linearly with N. Reranker has diminishing returns past ~20 candidates on small corpora — the marginal gain on candidates 21-100 is near zero, you're paying for nothing.
- **Sweet spot for most production**: top-15 to top-50, depending on corpus size and query difficulty. Lesson 5's HYBRID_OVERFETCH=3 (over-fetching 3× from each retriever before fusion) addresses the same problem one stage earlier.

The deeper rule: each stage in a multi-stage pipeline must over-fetch enough to give the next stage room to recover. Under-fetching is worse than over-fetching for cost-conscious systems because it silently destroys recall.

### Quiz 5 — The hard eval failed. Ship anyway?

**Q.** You added a reranker to your RAG, expecting +25-40% quality lift. You ran a 6-question hard eval, and the reranker LOST by 0.097 MRR vs hybrid alone. The +0.15 lift target failed. Should you ship the reranker anyway "because rerankers are supposed to help"? Why or why not?

**A.** No. Don't ship.

The eval did its job — it falsified the hypothesis "this reranker helps this corpus on these queries." The +0.15 target was a HYPOTHESIS to test, not a goal to push toward. A failed hypothesis is not a failure of the work; it is a successful measurement.

The honest production reasoning:
- Reranker effectiveness is corpus-dependent. Wins from a different corpus (e.g., support tickets with engineered near-duplicates) don't transfer. Reranker shines where retrieval has SEMANTIC ambiguity to resolve. If your corpus has clear domain boundaries (cooking recipes, distinct topics), there's nothing for reranker to disambiguate.
- The eval surfaced specific regression patterns: negation queries (architectural mismatch — fix with query rewriting or NLI), cross-cutting comparison (architectural mismatch — fix with LLM reranker or query decomposition).
- Shipping reranker anyway costs you: +1.5s/query latency, ~$0.30 per 1k queries, AND on this corpus, slightly worse aggregate MRR. Pure downside.

**The mindset that matters**: treat eval results as decisions, not as scores. If the scorecard says "don't ship," don't ship. Trust the measurement over the prior.

> **A failed hypothesis is data. Treat it that way.**

