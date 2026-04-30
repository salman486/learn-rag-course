# Lesson 9 — LLM Reranking and Eval-Driven Development with RAGAS

This file collects everything we discuss in chat during the lesson — questions you ask, answers that go beyond the tour, and end-of-lesson quizzes.

## QA

### Q1 — What is a RAG loop?

The **retrieve-then-generate cycle** that runs every time a user asks a question. Six steps:

1. **Embed the question** — turn the text into a vector (Jina, OpenAI, etc.).
2. **Retrieve** — search the vector DB for the top-K nearest chunks. Add BM25 + RRF fusion if hybrid (lesson 5). Add cross-encoder rerank if you want better ordering (lesson 6). Add LLM listwise rerank for the hardest queries (lesson 9).
3. **Build the prompt** — wrap retrieved chunks as context, sandwich the system rules around them, append the question.
4. **Generate** — send to an LLM. The model writes an answer **grounded** in the chunks you retrieved.
5. **Cite + abstain** — extract citations from chunk metadata; if no good chunk, refuse with the "outside scope" phrase instead of hallucinating.
6. **Return** — the answer goes back to the user with sources.

The "loop" framing matters because steps 2-5 happen for **every single query**, not once. Indexing is one-time; the loop runs forever.

**Key mental model**: retrieval gives the LLM the facts; generation phrases them. The LLM doesn't know your corpus from training — it only knows what step 2 hands it. That's why every previous lesson focused on step 2 (better chunks, better embeddings, better retrieval, better rerank). Steps 3-5 are mostly prompt engineering.

**Where lesson 9's RAGAS metrics fit**: `faithfulness` measures step 4 (did the answer stick to the retrieved context?). `answer_relevancy` measures whether the response actually addresses the question. `context_precision` / `context_recall` measure step 2 (did retrieval put the right chunks at the top, did it cover everything the gold answer needs?). RAGAS grades the **whole loop end-to-end**, not just retrieval — that's the upgrade over chunk_hit@k and MRR.

**Gloss**

- **loop** — something that repeats over and over (programming term). *Here*: the same 6-step cycle runs on every query, not just at startup.
- **grounded** — connected to a real source. *Here*: an answer is grounded when every claim it makes traces back to a retrieved chunk, not the LLM's training data.
- **abstain** — to deliberately not act (Latin: *abstinere*, "hold back"). *Here*: refusing to answer when retrieval came back weak — better than hallucinating.

### Q2 — Sliding-window listwise rerank: a worked trace + how do we know "worsts are at the end" on iteration 1?

**The trace.** 10 candidates from cross-encoder, `window_size=5`, `stride=2`:

```
[A, B, C, D, E, F, G, H, I, J]   ← positions 1..10, A is cross-encoder's #1
```

**Iteration 1** — window at positions 6-10:
```
window:  [F, G, H, I, J]
permute: [F, H, J, G, I]   ← LLM reorders this slice
list:    [A, B, C, D, E, F, H, J, G, I]
slide back by 2 → next end = 8
```

**Iteration 2** — window at positions 4-8 (overlap with previous includes F, H, J):
```
window:  [D, E, F, H, J]
permute: [F, D, H, E, J]   ← F survives, D promoted over H, J still last
list:    [A, B, C, F, D, H, E, J, G, I]
slide back by 2 → next end = 6
```

**Iteration 3** — window at positions 2-6 (F stays in play):
```
window:  [B, C, F, D, H]
permute: [C, F, B, H, D]   ← C beats F on this overlap, B holds, H promoted
list:    [A, C, F, B, H, D, E, J, G, I]
slide back by 2 → next end = 5
end <= window_size, hit the front-window special case
```

**Iteration 4** — front pass at positions 1-5:
```
window:  [A, C, F, B, H]
permute: [F, C, A, H, B]   ← F finally takes #1; A demoted from 1 to 3
break
```

**Final list:**
```
[F, C, A, H, B, D, E, J, G, I]
top-5: F, C, A, H, B
```

**The story.** `F` started at position 6 (cross-encoder thought it was middling) and bubbled all the way to #1 because three different windows all judged it strongest. `H` rose 8 → 4. `A` got demoted 1 → 3 because the LLM saw it next to `F` in the final window and changed its mind. That's exactly the cross-document comparison pointwise scoring can't do — the LLM saw all 5 candidates side-by-side at each step and could *contrast* them.

---

**How do we know the list is already sorted (worsts at the end) on iteration 1?**

Because of the **previous stage's contract**. In `pipeline.py` the cross-encoder runs first and sorts descending by relevance score:

```python
ranked = sorted(zip(candidates, scores), key=lambda pair: pair[1], reverse=True)
```

So when those candidates reach `listwise_rerank()`, they arrive **best-first by cross-encoder's judgment** — which means worst-first when read from the end. The bubble-forward intuition only works because RankGPT trusts that contract.

If the contract were broken (e.g., shuffled the input randomly before listwise), the end-to-front sliding direction would no longer mean "rerank the worst first." You'd need a different traversal — or just one big window if the input fits.

Three places this contract is enforced:
1. **Hybrid (RRF) output** — `reciprocal_rank_fusion` → `sorted(..., reverse=True)` by RRF score.
2. **Cross-encoder rerank output** — sorted descending by CE score.
3. **Listwise input** — the top-N slice of the CE-sorted list.

Best-first in, best-first out at every stage.

**The deeper assumption.** RankGPT works because the upstream ranker has *some* signal but is imperfect. If upstream were already perfect, you wouldn't need rerank. If upstream were random, listwise alone wouldn't fix it because the LLM can only judge the candidates that reach it — the GIGO floor again (lesson 6). Calibration story (lesson 6) also matters: even when CE *scores* are uncalibrated, the *order* generally still tracks relevance well enough for the bubble-forward to work.

**Gloss**

- **stride** — literally the length of one walking step. *Here*: how far the window moves each iteration. Smaller stride = more overlap = more LLM calls; larger stride = faster but coarser. Stride < window-size is the rule (otherwise no overlap, no bubbling).
- **bubble forward** — to rise toward the top, like bubbles in water. *Here*: a strong doc survives multiple windows by being kept high inside each one. Aggregate effect = same as one giant permutation, decomposed into windows the LLM can fit.
- **contract** — an agreement two parties uphold (legal/programming term). *Here*: each pipeline stage promises "I sort my output best-first" so the next stage can rely on it.
- **traversal** — the order in which you visit elements of a structure (CS term — graph/tree traversal). *Here*: end-to-front vs front-to-end vs random — RankGPT picks end-to-front because of the best-first contract.

### Q3 — Sliding-window failure modes: what if a good candidate is at the back? Can it get stuck out of the window?

Real worry. Layered answer.

**(a) At our scale (n=10, w=5, s=2) the worry doesn't bite.** Every candidate ends up in **2-3 different windows**, and windows overlap. A doc that the cross-encoder mistakenly buried at position 10 still gets seen in window 1, gets a chance to rise in window 2, again in window 3 if it bubbled into the front. The math:

```
window 1: positions 6-10  ← position 10 is here
window 2: positions 4-8   ← if doc bubbled to 6, here too
window 3: positions 2-6   ← if doc kept rising, here too
window 4: positions 1-5   ← finally
```

If the LLM correctly identifies the genuine winner inside each window, a doc at position 10 bubbles all the way to position 1 across these 4 windows. The bubble-forward design is built to recover from cross-encoder mistakes at the back.

**(b) The failure mode that DOES bite is bubble depth.** With `stride=2`, a doc rises at most `stride` positions per iteration (plus extra from being top-of-window). At our scale that's enough. Scale up:

- 100 candidates, `w=5`, `s=2` → ~48 sliding iterations needed to lift a doc from position 100 to position 1. ~48 LLM calls per query — economically broken.
- This is why production never feeds listwise more than ~20 candidates. Past that the bubble depth needed exceeds the latency budget.

**(c) The real failure is GIGO at the cross-encoder layer.** If the cross-encoder is mostly noise (badly calibrated, wrong domain), even a perfect listwise LLM is judging windows of mostly-bad candidates and can't anchor its decisions. The genuine winner being misplaced is one local mistake; the cross-encoder having no signal is a global problem. Lesson 6 calibration story said exactly this — *"the reranker can only reorder what the retriever found,"* and listwise can only re-judge what the cross-encoder ordered.

**(d) The "stuck at the boundary" failure.** Imagine a 10-candidate list where 4 of the 5 docs in window 1 (positions 6-9) are also strong, and the LLM ranks the genuine winner X at position 3 *within* window 1. Now X sits at position 8 in the full list. Window 2 covers positions 4-8 — X is there, gets re-judged. If the LLM still ranks X in the middle, window 3 (positions 2-6) won't include X anymore. **X is stuck at position 7-8 forever.**

Mitigation: stride < window-size + 3-4 iterations gives the LLM multiple chances. But it's not a guarantee — it's a probabilistic bet. RankGPT's NDCG numbers reflect that bet paying off most of the time, not always.

**(e) Production answer.** If you suspect your CE is putting genuine winners at the back, the right fix is **wider over-fetch + larger window**, not more sliding. Feed the LLM 30 candidates with `w=15, s=5` if budget allows. Each candidate gets seen with more context. That's also why the 2026 industry default is "cross-encoder narrows to ~10-20" and not "to 100" — keep N small enough that one window IS the full list and there's no boundary problem at all.

In our pipeline (`pipeline.py:128`) we feed exactly 10 candidates with `w=10, s=5` — meaning **the full list fits in one window** and the sliding logic never triggers. We never hit the boundary problem because we never have a boundary. The sliding logic is there as a safety net for edge cases, not the main path.

**Gloss**

- **bubble depth** — how many positions a doc can rise across all sliding iterations. *Here*: a function of stride × number-of-iterations.
- **boundary problem** — the failure that happens when a candidate falls between two non-overlapping windows. *Here*: the reason `stride < window-size` is mandatory and why most production setups keep N small enough to fit in one window.
- **probabilistic bet** — a strategy that works most of the time but isn't guaranteed. *Here*: the bubble-forward design assumes the LLM correctly identifies winners in *most* windows; it can fail on edge cases.
- **safety net** — literally a net under acrobats; idiomatically, a backup mechanism for unlikely failures. *Here*: the sliding logic in `listwise_rerank` is a safety net for when N exceeds window-size, not the main path.

### Q4 — Do we feed ALL candidates to listwise, or pointwise narrows first then listwise refines?

Second one — we narrow at **every** stage. The pipeline's funnel ratios:

```
hybrid (RRF over dense + BM25)  → 30 candidates  (over-fetch wide)
  ↓
cross-encoder pointwise rerank  → top 20         (cheap & local, drops 10)
  ↓
listwise LLM rerank             → top 5          (input: 10, output: 5)
  ↓
answer generation               sees those 5 chunks
```

Funnel: **30 → 20 → 10 → 5**. Each stage trims the previous stage's noise. In `pipeline.py:127-128` the listwise call slices `ce_pairs[:10]` so listwise gets the cross-encoder's top-10 (the bottom 10 from CE are dropped before listwise even sees them). With `window_size=10`, those 10 fit in **one LLM call** — the sliding-window logic never actually triggers in this pipeline. It's there for safety if you scale up.

**Why not feed all 30 (or all corpus chunks) to listwise?**

1. **Context window cost.** 30 chunks × 300 chars ≈ 9000 chars in the prompt. Doable but each extra candidate burns tokens you pay for.
2. **Latency.** 10-candidate listwise = ~4-6s. 30 candidates = 2-3 sliding iterations = 12-18s/query. Past user-abandonment thresholds.
3. **LLM judgment degrades with too many candidates.** RankGPT papers show listwise quality drops as N grows — the LLM can confidently rank 10 candidates side-by-side, but 30 starts losing track (attention-dilution similar to long-context generation problems).
4. **The cross-encoder is FREE and FAST.** Running 30 (query, doc) pairs through ms-marco-MiniLM takes ~100ms locally and costs $0. Skipping it to dump everything into the LLM is wasteful.
5. **Cost stack discipline.** Each stage does what it's best at — hybrid for wide recall, cross-encoder for cheap topic-matching, LLM listwise for cross-document comparison and nuance.

**The top-5 at the end isn't a "quality threshold"** — it's the **context budget for the answer-generation LLM**. 5 chunks is enough to ground a good answer without diluting the prompt with noise the LLM might cherry-pick the wrong fact from. If you fed the answer-gen 10 chunks instead, faithfulness would likely drop (more confusion) but context_recall might rise (more chance the right fact is in there). 5 is a tunable knob — production teams pick based on generator model and answer style.

**Gloss**

- **funnel** — narrow at the bottom, wide at the top, like a kitchen funnel. *Here*: each pipeline stage takes more candidates and outputs fewer — 30 → 20 → 10 → 5.
- **trim** — to cut away excess. *Here*: each stage trims candidates the previous stage was unsure about, narrowing toward the most relevant.
- **dilute / dilution** — make weaker by adding more (chemistry term — adding water to a strong solution). *Here*: too many chunks in the answer prompt weaken grounding because the LLM might pick the wrong fact. Same effect on listwise — too many candidates dilute the LLM's ability to rank cleanly.
- **cherry-pick** — to selectively choose what supports your point and ignore the rest (idiom from cherry harvesting — only picking the ripe ones). *Here*: when an LLM has too many chunks, it might grab one that "looks right" but is from the wrong recipe.
- **knob** — a control you can turn (literal: a round handle). *Here*: a tunable parameter — top-K is one of several knobs you adjust per use case.

### Q5 — How is NDCG@k calculated?

Built from three smaller pieces.

**1. CG (Cumulative Gain)** — sum the relevance scores of the top-k results:
```
CG@k = rel_1 + rel_2 + ... + rel_k
```
Problem: position doesn't matter. `[good, bad, bad, bad, good]` and `[good, good, bad, bad, bad]` score the same.

**2. DCG (Discounted Cumulative Gain)** — fix CG by dividing by `log2(position + 1)` so deeper positions count less:
```
DCG@k = Σ  rel_i / log2(i + 1)         (linear-gain form, i = 1..k)
DCG@k = Σ  (2^rel_i - 1) / log2(i + 1) (exponential-gain form, used with graded relevance)
```
The log discount mimics how users care about position — position 1 matters way more than position 5, but not infinitely more (1/i would be too harsh).

**3. IDCG (Ideal DCG)** — the DCG you'd get if your top-k were sorted in the perfect relevance order. The ceiling for normalization.

**4. NDCG@k = DCG@k / IDCG@k** — divide actual by best-case. Score is in [0, 1].

---

**Worked example.** Query retrieves 5 results with graded relevance (0 = irrelevant, 3 = perfect):
```
your ranking:   [3, 2, 0, 1, 2]   ← what your retriever returned
ideal ranking:  [3, 2, 2, 1, 0]   ← sorted by relevance
```

Compute DCG@5 with `rel / log2(i+1)`:
```
DCG@5  = 3/log2(2) + 2/log2(3) + 0/log2(4) + 1/log2(5) + 2/log2(6)
       = 3.000     + 1.262     + 0         + 0.431     + 0.774
       = 5.467

IDCG@5 = 3/log2(2) + 2/log2(3) + 2/log2(4) + 1/log2(5) + 0/log2(6)
       = 3.000     + 1.262     + 1.000     + 0.431     + 0
       = 5.693

NDCG@5 = 5.467 / 5.693 = 0.960
```

The retrieval scored 96% of ideal — system did well, but lost ~4 points because position 3 (rated 0) should have been a 2.

---

**Intuition for why each piece matters.**
- **Gain** answers "how relevant is this doc?" Graded relevance (0-3) catches the difference between "kinda useful" and "exactly what I needed." Binary (yes/no) loses that detail.
- **Discount** answers "how much does position matter?" Log discount: position 1 ≈ 2× position 4, ≈ 3× position 8. Roughly matches click-through curves on real search.
- **Normalize** answers "how close to perfect?" Without normalization, `DCG@5` and `DCG@10` aren't comparable. NDCG always lives in [0, 1] so you can compare across queries, across k, across systems.

**RAG connection.** RAGAS's `context_precision` is a precision-style metric, not NDCG, but the spirit is identical: reward "relevant chunks high in the ranking, irrelevant chunks low." The reranker benchmarks ("NDCG@10 = 0.74 → 0.79") use the formula above with binary relevance from human-annotated test sets. So a "5 NDCG points of lift" claim is `0.05` on the [0, 1] scale.

**Gloss**

- **graded relevance** — relevance scored as integers 0-3 or 0-4, not just yes/no. *Here*: the IR community standard for human-annotated test sets — "perfect / very relevant / relevant / not relevant" maps to 3/2/1/0.
- **discount** — to reduce the weight of something (financial term — discounting future cash flows). *Here*: dividing by log of position so deeper ranks count less.
- **click-through curve** — the empirical drop-off in user click rate as position increases. *Here*: actual user behavior — position 1 gets ~30% of clicks, position 5 gets ~5%, position 10 gets ~2%. Log discount approximates this curve.
- **normalize** — divide by a reference value to fit a fixed scale (math/stats term). *Here*: divide by IDCG so all NDCG scores live in [0, 1] regardless of k or relevance scale.

### Q6 — If retrieval metrics confirm the right chunks were retrieved and ranked at the top, isn't that enough? Why also measure the answer?

The kernel of truth: retrieval IS necessary — if the right chunk isn't in the top-k, the answer can't be right. But **necessary ≠ sufficient.** Three reasons retrieval-only eval is dangerous.

**1. LLMs hallucinate even from perfect context.** Given the perfect chunk verbatim, an LLM can still:
- Misread a number ("bake at 375°F" → answer says "450°F")
- Combine facts from two chunks into a wrong fusion ("lasagna bakes at 375°F for 12 minutes" — temp from one recipe, time from another)
- Insert prior-knowledge claims not in any chunk ("…and serve with garlic bread" — never mentioned)
- Refuse to answer despite having the answer in context (over-cautious abstention)

Faithfulness catches all four. Retrieval metrics catch zero. **The retriever did its job; the LLM still failed.** From the user's perspective the system is broken either way.

**2. We just watched this happen in our eval.** q04 — *"which baked recipe does NOT use any garlic at all?"* Faithfulness scored **0.00 across all three configs.** Retrieval likely surfaced the cookies recipe near the top (the right chunk). But the answer was either an incorrect garlic-recipe answer or got NaN'd from the abstention path. A retrieval-only eval would have shown q04 as a success — chunk hit, MRR=1, recall=1. It would have been silently broken in production.

q05 (cross-cutting comparison): baseline faithfulness `0.50` → llm_rerank `1.00`. Retrieval ordering didn't change much; what changed is the LLM had a cleaner top-5 and produced a more grounded answer. Retrieval-only would have shown a flat metric and missed the entire lesson about why LLM rerank helps on this query type.

**3. Different metrics catch different failure modes.**

| Failure | Surfaces in |
|---|---|
| Right chunk not retrieved | `context_recall` |
| Right chunk retrieved but ranked low | `context_precision` |
| Right chunk in top-K, LLM picked wrong fact | `faithfulness` |
| LLM gave off-topic answer | `answer_relevancy` |
| LLM hallucinated extra "helpful" info | `faithfulness` |

If you only have retrieval metrics, the bottom three failures look like green builds. They land in production untested.

**The blunt version.** The user sees the **answer**, not the retrieved chunks. Retrieval quality is an intermediate signal; answer quality is the terminal signal. If your eval only measures intermediate signals, the part the user touches is unmeasured.

Sharper framing: **retrieval metrics tell you whether the retriever is doing its job. Answer metrics tell you whether the SYSTEM is doing its job.** Those are different things, and only one of them is what your customer cares about.

**Gloss**

- **necessary vs sufficient** — math/logic terms. *Necessary* = without it the conclusion can't be true. *Sufficient* = with it alone the conclusion must be true. *Here*: good retrieval is necessary for a correct answer, but not sufficient — the LLM still has to use the chunk correctly.
- **terminal signal** — the final, user-visible outcome (vs. intermediate signals along the way). *Here*: the answer is terminal because that's what the user reads. Retrieval is intermediate plumbing.
- **silently broken** — failing in a way that produces no visible error or alert (vs. loudly broken: stack trace, 500 error). *Here*: a system that returns wrong answers but passes all retrieval-side metrics — the worst kind of bug because nobody notices until a user complains.
- **green build** — CI passes, tests are happy. *Here*: with only retrieval metrics, a build that's secretly hallucinating answers can be "green" — that's the danger.

### Q7 — Why is faithfulness so strict that it penalizes a "true but ungrounded" claim?

**The scenario.** User asks: *"How should I store the cookies?"* Retrieved chunks contain ingredients, baking instructions, "cool on a wire rack" — but **no storage advice at all**.

LLM answers: *"Let the cookies cool fully on a rack, then store them in an airtight container at room temperature for up to 5 days."*

A human reader: great answer. Faithfulness reader: claim extraction →

```
1. "Cookies should cool fully on a rack"            ← in chunks?  YES  ✓
2. "Cookies should be stored in an airtight container"  ← in chunks?  NO   ✗
3. "Cookies should be stored at room temperature"   ← in chunks?  NO   ✗
4. "Cookies last up to 5 days"                      ← in chunks?  NO   ✗
```

`faithfulness = grounded / total = 1/4 = 0.25`

The LLM filled in storage from training data. The fact is correct, the answer feels right — but it's ungrounded. **Faithfulness can't distinguish "true training-data fact" from "made-up training-data fact."** From outside the model both look identical: a claim with no traceable source.

---

**Why the strictness is the point.**

**1. Can't selectively allow "good" hallucinations.** Today the model helpfully fills in "airtight container, 5 days" — true. Swap to a different generator tomorrow and it might confidently say "wrap in foil, 14 days" — wrong. Same mechanism, different fact. Faithfulness flags both because both are ungrounded. A metric that tolerated "true-but-ungrounded" claims would silently let the wrong version ship.

**2. Citation integrity.** If your RAG product shows source citations, users trust those citations. If half the answer came from training data with no citation, users can't tell what's sourced and what isn't. Faithfulness penalizes the part with no source.

**3. Auditability.** Regulated domains (medical, legal, financial) require every claim to trace to a specific source. The 0.25 answer fails audit even though "the answer is correct," because the audit isn't asking "is this true" — it's asking "where did this claim come from."

**4. Catches drift you can't see.** When the LLM vendor updates the model, retrieval doesn't change but generation does. If faithfulness drops from 0.85 → 0.72 after an upgrade with no retrieval changes, the new model is leaking more training-data claims. Detect *before* users complain. Without faithfulness, drift is invisible until someone hits a wrong-but-confident answer.

**5. Tracer, not quality grade.** Faithfulness doesn't say "this answer is bad." It says "this answer leaked claims past the grounding boundary." YOU choose the threshold:
- Recipe-search bot: 0.85 fine, ship.
- Customer support over financial docs: 0.85 is a deploy-blocker; need 0.95+.
- Medical reference: 0.99 minimum.

Same metric, different policies, different stakes. **Strictness gives you a uniform measurement; the threshold is where domain context comes in.**

---

**Mental model.** Faithfulness measures *grounding*, not *correctness*. Correctness = "is the claim true?" — needs an external oracle. Grounding = "is the claim in the retrieved context?" — can be automated every PR. RAGAS gives you grounding because grounding is automatable. Correctness needs humans, and you can't run that on every commit.

**Gloss**

- **grounded** — connected to a real source. *Here*: a claim is grounded when it traces back to a retrieved chunk; ungrounded means it came from training data with no citation path.
- **tracer** — a substance/marker used to track a process (medical: tracers in scans; idiomatically, a probe). *Here*: faithfulness is a probe that detects ungrounded claims, not a verdict on answer quality.
- **oracle** — an authoritative source of truth (originally an ancient priest channeling a god; in CS: a perfect answer source). *Here*: a "correctness oracle" would be a human or super-model that knows ground truth — too expensive to run on every commit, which is why we measure grounding instead.
- **drift** — slow, unintended change over time (originally nautical). *Here*: a model that gradually leaks more ungrounded claims as its training data ages or its provider updates the underlying weights.
- **uniform measurement** — one consistent way of measuring across many cases. *Here*: faithfulness is uniform; the deploy threshold is where domain-specific judgment kicks in.

### Q8 — Why can faithfulness be 1.0 even when the answer is wrong?

The mirror image of Q7. Q7: faithfulness penalizes correct-but-ungrounded. Q8: faithfulness rewards **wrong-but-grounded**.

**The scenario.** Cookies actually need 350°F. Someone wrote the recipe wrong — your indexed chunk says *"Bake at 375°F."* User asks: *"What temperature do I bake the cookies at?"*

```
retrieval  → returns the chunk: "Bake at 375°F" ✓ (most relevant)
LLM        → answers: "Bake the cookies at 375°F" ✓ (faithful to context)
RAGAS      → claim "bake at 375°F" → present in chunk → faithfulness = 1.0
```

Every stage did its job perfectly. The answer is wrong. Faithfulness 1.0 anyway — because faithfulness asks *"did the LLM stick to what we retrieved?"*, not *"is what we retrieved actually true?"* Bad data was upstream; RAGAS only checks that the LLM didn't make things worse.

This is **GIGO at the data layer** — different from lesson 6's GIGO at the retriever layer. Lesson 6: "the reranker can only reorder what the retriever found." This one: "the retriever can only return what the indexer indexed, and the indexer can only index what the source said." Each upstream stage is a trust contract; RAG doesn't audit those contracts, it executes them.

---

**What faithfulness actually means, restated.**

- ✅ Faithfulness 1.0 = "the LLM didn't add anything beyond what we retrieved."
- ❌ Faithfulness 1.0 ≠ "the answer is correct."
- ❌ Faithfulness 1.0 ≠ "the source was right."
- ❌ Faithfulness 1.0 ≠ "the user's problem is solved."

It's a single specific check. Knowing if the answer is correct needs different signals.

---

**The four-metric anatomy from step 10 exists exactly because of this.**

| Failure | Caught by |
|---|---|
| Right chunk wasn't retrieved | `context_recall` |
| Right chunk retrieved but ranked low | `context_precision` |
| Right chunk in top-K, LLM ignored it | `faithfulness` low |
| LLM faithfully repeated wrong source | **none of the four — needs reference comparison** |
| LLM gave off-topic answer | `answer_relevancy` |

That fourth row — "wrong source faithfully repeated" — none of RAGAS's standard four metrics catch it. You'd catch it with `answer_correctness` (separate RAGAS metric comparing answer to `reference_answer`), human review, or multi-source cross-checking.

`reference_answer` enters the story here. Each entry in `golden_set.json` has a human-written reference. RAGAS uses it for `context_recall` (does retrieval cover what the gold says?) AND `answer_correctness` if enabled. **Reference is the only oracle for "what's actually true" — without it RAGAS grades consistency, not truth.**

---

**Production implications.**

1. **Source curation is its own discipline.** RAG is a faithful messenger of whatever you indexed. If your corpus has errors, RAG amplifies them with confidence. Pre-RAG quality processes (editorial review, structured-data cross-checks, freshness audits) matter more than tuning the retriever.
2. **Stale data is a silent failure.** Recipe corrected 375°F → 350°F in CMS but not re-indexed → RAG serves old wrong answer with faithfulness 1.0. Need re-indexing pipelines + change detection.
3. **High-stakes domains: ground + fact-check pattern.** RAG produces a grounded answer; a secondary checker (different model, structured-data lookup, expert review) validates correctness before serving.
4. **Reference-required metrics are the bridge.** `answer_correctness` and `context_recall` need the gold answer. More expensive — run on a strict subset weekly, not on every PR — but they're what catches wrong-source-faithfully-repeated.

---

**One-line summary.** Faithfulness alone tells you the LLM is honest. It doesn't tell you the system is right. **Honesty about a wrong fact is still wrong.** That's why RAGAS ships four metrics, not one — and why production pairs RAG with source curation and reference-based eval, not just runtime grounding checks.

**Q7 + Q8 together.** Faithfulness is **orthogonal** to correctness. It can be low when the answer is right (Q7: training-data fact slips in) and high when the answer is wrong (Q8: faithful to a bad source). It measures one specific thing — grounding — and that's a feature, not a limitation. Combine it with retrieval metrics + reference-based metrics to triangulate.

**Gloss**

- **GIGO at the data layer** — "garbage in, garbage out" at the source/index layer (vs lesson 6's GIGO at the retriever layer). *Here*: if your indexed source is wrong, RAG faithfully repeats the wrong fact. Different layer, same principle.
- **trust contract** — an implicit promise upstream stages make to downstream ones (programming term). *Here*: indexer trusts source, retriever trusts index, generator trusts retrieval. RAG doesn't re-validate any of these.
- **oracle** — see Q7. The authoritative source of truth. *Here*: without a reference answer, you have no oracle — RAGAS can grade consistency but not correctness.
- **silent failure** — a bug that produces wrong output with no visible alarm (vs loud failure: stack trace). *Here*: stale data is silent because every metric except `answer_correctness` looks green.
- **fact-check pattern** — production architecture where a separate check validates the LLM's claims before serving. *Here*: the high-stakes-domain pattern — RAG grounds, fact-checker validates, then ship.
- **orthogonal** — at right angles, independent (geometry → metaphor for "varies independently"). *Here*: faithfulness varies independently from correctness — knowing one tells you nothing about the other.

### Q9 — What does faithfulness use as the "ideal answer" / source of truth?

It doesn't use any. Faithfulness is **reference-free**.

The algorithm, exact:

1. Take the **generated answer**.
2. LLM-as-judge extracts atomic claims from it.
3. For each claim, send `(claim, retrieved_contexts)` to LLM-as-judge: *"Is this claim supported by the contexts?"* Yes/no.
4. Count yeses. Divide by total claims.

That's it. **Retrieved contexts are the only ground-truth substitute.** No reference answer, no real-world fact comparison, no oracle. Faithfulness *treats the retrieved contexts as if they were correct* — which is why a wrong source faithfully repeated still scores 1.0 (Q8). The metric has no idea the source is wrong; it has nothing to compare against.

This is by design. Reference-free metrics run on **every PR for every query** with no human in the loop — cheap and automatable. Reference-based metrics need a gold answer, cost more, require human-curated references.

**Which metrics use `reference_answer`:**

| Metric | Inputs | Uses `reference_answer`? |
|---|---|---|
| `faithfulness` | answer + contexts | ❌ no |
| `answer_relevancy` | question + answer | ❌ no |
| `context_precision` (no-ref variant) | question + contexts | ❌ no |
| `context_precision` (with-ref variant) | question + contexts + reference | ✅ yes |
| `context_recall` | reference + contexts | ✅ yes |
| `answer_correctness` | answer + reference | ✅ yes |
| `answer_similarity` | answer + reference | ✅ yes (embedding) |

Faithfulness's reference-free property is what makes it cheap enough to gate every CI build. It's also why it can't catch "wrong source faithfully repeated" — that needs `answer_correctness`.

**Two-tier production strategy:**
- **Per-PR (cheap, every commit):** `faithfulness`, `answer_relevancy`, `context_precision` (no-ref). Catches LLM hallucinations + ranking regressions.
- **Per-week (expensive, curated reference set):** `context_recall`, `answer_correctness`. Catches source/index/data-layer correctness drift.

**Gloss**

- **reference-free** — a metric that needs no human-curated gold answer. *Here*: faithfulness only needs the answer and the retrieved contexts — both already produced by the pipeline — so it's free to run on every commit.
- **reference-based** — a metric that compares to a human-written gold answer. *Here*: more expensive (needs the curated reference) but the only kind that can grade truth, not just consistency.
- **two-tier** — two layers of testing run at different cadences. *Here*: cheap-and-fast checks every PR, expensive-and-thorough checks on a slower cadence (weekly, nightly).
- **CI gate** — a check in continuous-integration that blocks merging if it fails. *Here*: faithfulness threshold (≥0.85) is the gate; reference-based metrics live outside the gate due to cost.
- **truth-substitute** — something used in place of ground truth (mathematical idea: a proxy variable). *Here*: faithfulness uses retrieved contexts as the truth-substitute — which is fine for grounding but not for correctness.

### Q10 — The 4 RAGAS metrics: what does each one actually do, and what does it miss?

The four metrics carve up RAG quality into independent failure modes. **Two work on the answer side** (`answer_relevancy`, `faithfulness`), **two work on the retrieval side** (`context_precision`, `context_recall`). Each uses a different combination of inputs, so each catches a different bug.

**Input matrix** (this is the cheat sheet):

```
                  | uses query | uses answer | uses chunks | uses reference
------------------|------------|-------------|-------------|---------------
answer_relevancy  |     ✓      |      ✓      |             |
faithfulness      |            |      ✓      |      ✓      |
context_precision |     ✓      |             |      ✓      |   optional
context_recall    |            |             |      ✓      |      ✓
```

---

#### 1. `answer_relevancy` — does the answer ADDRESS the question?

**Inputs**: question + answer. No chunks, no reference.

**Mechanism**: reverse-engineer the question from the answer.
1. LLM-judge generates **N hypothetical questions** that the answer would be a reasonable response to.
2. Embed each hypothetical + the original question.
3. Compute **cosine similarity** between original and each hypothetical.
4. `answer_relevancy = mean(similarities)`.

So a perfect score means: every hypothetical question the answer "implies" is very close to the actual question asked.

**Catches**: off-topic answers, drift to unrelated topics, vague non-answers (LLM can't extract clear hypotheticals).

**Misses**:
- **Completeness.** A half-answer can still strongly imply the same question. If the user asked "what color AND what size is Tom's bike?" and the answer only addresses color, answer_relevancy might still be 0.9 — the hypotheticals from the (partial) answer match the (broader) question's color part. The size half is invisible to the metric.
- **Correctness.** Doesn't grade if the answer is true.

---

#### 2. `faithfulness` — does the answer STICK TO THE RETRIEVED CHUNKS?

**Inputs**: answer + retrieved_contexts. **No query**, no reference.

**Mechanism**: extract claims from the answer, verify each against the chunks.
1. LLM-judge extracts atomic claims from the **answer**.
2. For each claim, ask: "Is this supported by the contexts?" Yes/no.
3. `faithfulness = (claims supported by chunks) / (total claims in answer)`.

The retrieved chunks are the **only ground-truth substitute** — there's no comparison to a reference answer or to real-world facts.

**Catches**: hallucinations (LLM adding ungrounded facts), training-data leakage into the answer.

**Misses**:
- **Wrong-source-faithfully-repeated** (Q8). If your indexed chunk is wrong ("bake at 375°F" when the truth is 350°F) and the LLM faithfully repeats it, faithfulness scores 1.0 even though the answer is wrong. The metric grades grounding, not truth.
- **Completeness.** It never reads the query, so it can't tell if the answer covered everything asked. An answer of "Tom has a bike" gets faithfulness 1.0 even when the user asked about color too.
- **Bad retrieval.** If the wrong chunks were retrieved, faithfulness still grades against THOSE wrong chunks. High faithfulness on wrong-chunks-faithfully-used is a real failure mode — that's why you need the retrieval-side metrics too.

---

#### 3. `context_precision` — are the RELEVANT CHUNKS ranked at the TOP?

**Inputs**: query + retrieved_contexts. Reference answer is optional (with-ref variant uses it for the relevance judgment; no-ref variant uses just the query).

**Mechanism**: per-chunk relevance + position-weighted average (MAP-style).
1. For each retrieved chunk, LLM-judge marks "relevant to query: yes (1) / no (0)".
2. Compute **precision@k at each position where a relevant chunk lands**.
3. `context_precision = mean of those precision@k values`.

The metric does NOT stop at the first match — it evaluates all top-K and rewards "all relevant chunks at the top," not "at least one is there."

**Worked example** with 5 retrieved chunks, relevance pattern `[1, 0, 1, 0, 0]`:
```
precision@1 = 1/1 = 1.000   ← relevant chunk at rank 1
precision@3 = 2/3 = 0.667   ← second relevant chunk at rank 3

context_precision = (1.0 + 0.667) / 2 = 0.834
```

Same 2-out-of-5 ratio scores differently depending on position:
- `[1, 1, 0, 0, 0]` → 1.000 (perfect — both at top)
- `[1, 0, 1, 0, 0]` → 0.834 (one slipped to rank 3)
- `[0, 0, 1, 0, 1]` → 0.367 (relevant chunks buried)

**Catches**: reranker putting relevant chunks too low, retriever burying the right answer under noise.

**Misses**:
- **Missing chunks entirely.** If the truly relevant chunk wasn't retrieved at all, context_precision can't see it. That's recall's job.

This is also the **right metric to grade a reranker on** — a reranker's whole job is "promote the relevant ones to the top," and context_precision rewards exactly that.

---

#### 4. `context_recall` — did the chunks COVER what the gold answer needed?

**Inputs**: reference_answer + retrieved_contexts. **Reference-required** — can't run without a curated gold answer.

**Mechanism**: mirror image of faithfulness, with reference instead of answer.
1. LLM-judge extracts atomic claims from the **reference_answer**.
2. For each reference claim, ask: "Is this supported by the retrieved chunks?" Yes/no.
3. `context_recall = (reference claims supported by chunks) / (total reference claims)`.

**Symmetry table** — faithfulness vs context_recall use the same machinery, different inputs:
```
faithfulness    = (claims in ANSWER     supported by chunks) / (total claims in answer)
context_recall  = (claims in REFERENCE  supported by chunks) / (total claims in reference)
```

**Catches**: retrieval missed information the gold answer requires. If the gold says "miso ramen takes 1 hour 30 minutes total and uses 6 ingredients" and your retrieved chunks contain the time but not the ingredient count, context_recall drops because half the gold claims aren't supported.

**Misses**:
- **Ranking quality.** If retrieval found everything but ranked it badly, recall is high. That's precision's job.
- **Generation quality.** Doesn't grade the LLM's answer at all — only the chunks.

---

#### What each metric catches at a glance

| Failure mode | Caught by |
|---|---|
| LLM gave off-topic answer | `answer_relevancy` |
| LLM hallucinated info not in chunks | `faithfulness` |
| LLM added a true-but-ungrounded fact (training data leak) | `faithfulness` (penalty even though the fact is true) |
| Right chunk retrieved but ranked low | `context_precision` |
| Right chunk not retrieved at all | `context_recall` |
| Retrieved chunks are wrong/source had typo, LLM faithfully repeated it | **none of the four** — needs `answer_correctness` (reference-based) |

---

#### The two-tier production strategy

- **Per-PR (cheap, every commit):** `faithfulness`, `answer_relevancy`, `context_precision` (no-ref). Reference-free → automatable. Catches LLM hallucinations + ranking regressions.
- **Per-week (expensive, on a curated reference set):** `context_recall`, `answer_correctness`. Reference-required → expensive. Catches retrieval coverage gaps + source/data-layer correctness drift.

**Gloss**

- **carve up** — divide a single thing into clear sections (literal: cutting a roast). *Here*: the four metrics divide RAG quality into independent failure modes that can be diagnosed separately.
- **MAP** — Mean Average Precision. *Here*: the precision-style metric that powers context_precision; rewards relevant items at the top of the ranking.
- **symmetry** — when two things mirror each other in structure (geometry/math). *Here*: faithfulness and context_recall use the same claim-extraction → grounding-check machinery, just on different inputs.
- **input matrix** — a table showing which inputs each metric uses (matrix = grid). *Here*: the cheat sheet at the top — flipping `query/answer/chunks/reference` columns shows which combination produces which metric.
- **at a glance** — quickly visible without effort (idiom). *Here*: the failure-mode table — pick the bug, find the metric.
- **two-tier** — two layers running at different cadences. *Here*: cheap reference-free metrics on every PR; expensive reference-based metrics on a slower cadence.

### Q11 — When to use HyDE / decomposition (lesson 7) vs LLM listwise reranking (lesson 9)?

They're at **different pipeline stages** and fix different failure modes. Stacked, not alternatives.

```
query → [REWRITE]  → [RETRIEVE]  → [RERANK]  → answer LLM
        ↑                          ↑
        HyDE / multi-query /       LLM listwise (lesson 9)
        decomposition / self-query (lesson 7)
```

Query rewriting runs **before** retrieval — changes WHAT we ask the index. LLM listwise runs **after** retrieval — changes the ORDER of what came back.

---

**Decision rule: match the failure mode to the layer.**

| If your eval shows... | Failure is at... | Fix with... |
|---|---|---|
| Query uses different vocab than docs (paraphrase, jargon) | retrieval **misses** | **HyDE** — embed a hypothetical answer, not the query |
| Query is vague / multi-faceted | retrieval uncertain which direction | **Multi-query expansion** — N rewrites + RRF fuse |
| Query is "compare X and Y" / multi-hop | retrieval can't satisfy sub-needs at once | **Decomposition** — split into sub-questions |
| Query has structured filters in natural language | retrieval doesn't filter by metadata | **Self-query** — LLM extracts `where` filter |
| Right docs ARE in top-N but ranked wrong | retrieval got close, ORDERING is bad | **LLM listwise rerank** |
| Negation | both retrieval AND ordering struggle | **HyDE + LLM listwise** (stack both) |
| Cross-cutting comparison | both layers can help | Either, often both |

**Diagnostic shortcut.** Look at retrieved chunks for a failing query:
- Right chunks NOT in top-N at all → retrieval miss → query rewriting.
- Right chunks ARE in top-N but at rank 4-5 → ordering miss → reranking.
- Right chunks at rank 1-2 but answer wrong → generation problem (not solvable by either).

---

**Concrete examples from our cooking eval:**

- **q04 negation** ("baked recipe NOT using garlic") — lesson 7 HyDE rescued MRR 0.25 → 1.00. Cookies weren't even reaching top-N; HyDE's hypothetical *"Recipe for sweet baked treats, sugar, butter, flour"* embeds close to cookies. **Query rewriting was the right fix.** LLM listwise alone couldn't have helped because cookies wasn't in the candidate set.
- **q05 cross-cutting** ("longest hands-off step") — lesson 9 LLM listwise lifted faithfulness 0.50 → 1.00. Right chunks WERE in top-N, just badly ordered. **Reranking was the right fix.**
- **q19 multi-recipe paraphrase** — lesson 7 multi-query helped. Multiple rewrites pulled each recipe via a different angle.

---

**2026 playbook order — what to add when:**

1. Retrieval working (chunking + embeddings + BM25/RRF + cross-encoder) — lessons 1-6.
2. **Query understanding** (lesson 7) for queries retrieval misses entirely. Cheap, fixes paraphrase/negation/multi-faceted at the front.
3. **LLM listwise rerank** (lesson 9) for queries where retrieval found the right chunks but ranked them poorly. Expensive, precision-targeting.
4. **RAGAS eval-driven dev** to identify which failure modes appear in YOUR golden set.

**They compound.** HyDE recovers 5 queries that were missing the right doc; listwise re-orders the rest. Stack in order of cost (rewriting cheap → first; rerank expensive → last) and route by query shape (cheap classifier picks easy→no rewrite, hard→HyDE+rerank).

---

**Mental model:**
- **Query rewriting fixes "what we ask."**
- **Reranking fixes "what we keep."**
- **Neither fixes "what the LLM says with what it got."** That's a generation / prompt problem.

---

#### The deeper pattern — same failure mode at different layers

The reason both lesson 7 and lesson 9 exist is that **the same fundamental problem — pointwise approaches can't reason across candidates or read polarity — shows up at multiple layers of the pipeline**, because each layer's primary tool happens to be pointwise.

| Layer | Pointwise tool | Can't handle | Fix |
|---|---|---|---|
| **Embedding (retrieval)** | bi-encoder (single vector per text) | negation, cross-cutting comparison | HyDE rewrite — embed a doc-shaped query the bi-encoder CAN match |
| **BM25 (retrieval)** | bag-of-words | semantic paraphrase | hybrid retrieval (RRF with dense) |
| **Cross-encoder (rerank)** | pointwise (query, doc) score | cross-document compare | LLM listwise rerank — read all candidates jointly |

Same root cause in three places: **single-input scoring can't reason about relationships between candidates.** Each layer fixes it differently:

- **At the query layer**, you can't change the retriever, so you change the query → make the bi-encoder's job easier (HyDE writes a doc-shaped query; decomposition writes one query per recipe so each retrieval is unambiguous).
- **At the rerank layer**, you can change the model itself → swap pointwise for listwise that reads candidates jointly.

**Why both layers exist instead of just fixing one** — they handle different STAGES of the failure:
- If pointwise causes you to **miss the right doc entirely** → query rewriting recovers it (HyDE rescue on q04 negation).
- If pointwise gives you the right docs but **orders them wrong** → reranking re-orders them (LLM listwise lift on q05 cross-cutting).

You **cannot substitute one for the other**:
- Listwise rerank can't promote a doc that wasn't retrieved → if the bi-encoder missed it, listwise never sees it. **GIGO floor again** (lesson 6).
- Query rewriting can't fix ordering — once HyDE retrieves the right candidates, if the cross-encoder ranks them poorly, you still need listwise.

**The 2026 mature pipeline applies the right fix at the right layer:**

```
query → [self-query: extract metadata filters]      ← lesson 7: structured-query failure
      → [HyDE / decomposition: rewrite for vocab]   ← lesson 7: vocab failure
      → [hybrid: BM25 + dense + RRF]                ← lesson 5: lexical-vs-semantic failure
      → [cross-encoder: pointwise topic match]      ← lesson 6: cheap topic filter
      → [LLM listwise: cross-doc reasoning]         ← lesson 9: ordering failure
      → answer LLM
```

Each box compensates for the layer below it. **Stack the fixes that match the failures in your eval, in order of cost.** The Q10 input matrix tells you which RAGAS metric catches each layer's failure, so eval-driven dev becomes "which metric is dropping → which layer to add."

**The unification:** lessons 5, 6, 7, 9 are all the same problem (single-input scoring can't reason cross-document) attacked at different points in the pipeline. Once you see the pattern, the playbook stops feeling like a list of tricks and starts feeling like a coherent compensation stack against ONE structural limitation of cheap retrieval primitives.

**Gloss**

- **stacked** — placed one on top of another (literal: stacking blocks). *Here*: query rewriting and reranking sit at different stages of the pipeline; you can use both.
- **routing** — directing along a path (network term). *Here*: a cheap classifier picks per query whether to use HyDE, decomposition, or neither. Lesson 7's adaptive RAG.
- **compound** — combine in a way where the total exceeds the sum (financial term — compound interest). *Here*: HyDE + listwise together fix more queries than either alone, because each handles a different failure mode.
- **precision-targeting** — focused on a specific narrow case (military origin — precision strikes). *Here*: LLM listwise is precision-targeting because it costs a lot but only helps a specific query type (right chunks ranked wrong).
- **structural limitation** — a constraint baked into the architecture itself, not a bug to be patched. *Here*: bi-encoders fundamentally can't compare candidates — that's the architecture, not a tuning problem. Listwise rerank is the architectural escape hatch.
- **compensation stack** — a series of layers that each work around a limitation lower down (engineering term — compensating capacitors, error-correcting codes). *Here*: each RAG layer compensates for the pointwise limitation at the layers below it.

## Comprehension Check

Asked before the user-1 challenge to verify production-ready understanding. **Result: 4/4 with depth.** Salman's answers below + verifier's notes.

### CQ1 — Listwise sliding-window mechanics

**Q:** You feed the LLM listwise reranker 8 candidates with `window_size=5, stride=2`. The cross-encoder put the genuine winner at position 7. Walk through which windows it lands in across the sliding pass, and explain whether it's likely to bubble to the top — what conditions would prevent it?

**Salman's answer:** "after 1st pass it will on position 4th, after 2nd pass it will on position 2 and after 3rd pass it will on position 1 (considering it beats everyone). although the genuine should be on top to be preserved, but if it is really high probability than others that are in last window (last 5) specifically better than at least 2 in that window, it will slide to 4,5,6 any of that position, then again must be better for at least 2 to be in final window in third pass. so it depends on how strong the other candidates are for it to bubble up."

**Verifier note:** Mechanics correct — position 7 → 4 → 2 → 1 across the three passes (last window 4-8, slide-back to 2-6, front pass 1-5). The nuance about "must keep winning each window to bubble" is exactly the "stuck at boundary" failure mode from Q3 — if the genuine winner ranks 3rd inside any window, it gets stuck at that window's edge and never reaches the top.

### CQ2 — Production routing

**Q:** Two queries land in your support-ticket RAG: (a) *"What's the password reset URL?"* and (b) *"Which of our enterprise customers had the longest open ticket last quarter?"* — which one should trigger LLM listwise rerank in production, which should skip it, and why?

**Salman's answer:** "(a) should not use LLM listwise rerank because it is simple question for cross encoder to rank correct chunk at top. simple keywords password reset and URL, both dense and bm25 will help here. no negation, no comparison, no vague. (b) so now here we have comparison and listwise is needed here, which of = comparison, longest = comparison so here listwise can help ranking correct chunks to top which cross encoder failed because of bad at comparison and can rank different tickets at top."

**Verifier note:** Both correct. (a) clear lexical anchors → cross-encoder nails position 1, listwise has no headroom. (b) "longest" + "which" = cross-cutting comparison, the structural failure mode of pointwise reranking. **One bonus catch nearly made:** *"enterprise customers"* and *"last quarter"* are also self-query targets (lesson 7) — a mature stack would extract `where={tier: "enterprise", date: {$gte: ...}}` BEFORE running listwise.

### CQ3 — Metric anatomy

**Q:** RAGAS reports faithfulness 0.95, answer_relevancy 0.88, context_precision 0.40. What's the most likely failure mode and which user-facing problem will show up? (Bonus: predict context_recall.)

**Salman's answer:** "we have correct chunks but they are ranking low. we need to enable llm listwise reranking because we have correct chunks but they are not ranked top. 0.4 means avg at 60% position from top we start getting correct chunks. context_recall checks if we have all required questions got answered by any of these chunks no matter how many wrong we have or at what position. so it depends on if these 40% correct chunks can answer its all questions. I would predict it > 0.66 (2 of 3 questions answered)"

**Verifier note:** Diagnosis correct (relevant chunks ARE retrieved, just ordered low → reranking problem). Fix correct (LLM listwise). Recall prediction reasonable (probably 0.7-0.9). **Sharpening:** the literal `0.40` doesn't mean "60% from top" — it's the mean of `precision@k` at every relevant chunk position. User-facing impact: with relevant chunks buried at rank 4-5, the answer LLM reads through 3-4 noise chunks first, often produces less-detailed answers because the most-relevant chunk doesn't dominate the prompt.

### CQ4 — Cross-lesson routing (the meta-pattern)

**Q:** Failing query: *"Which tickets do NOT involve the billing API?"* — right tickets aren't even in top-10. Engineer A says "add LLM listwise rerank — joint reasoning will catch the negation." Engineer B says "add HyDE rewriting — generate a hypothetical doc, embed that." Who's right, why is the other wrong, and what would a third engineer who suggested *both* be doing differently?

**Salman's answer:** "we need HyDE rewriting because issue is at query level and cross encoder can not make it to top-10 and listwise rerank can not help here because it can only rerank top 10 which is not present (assuming we are passing 10). HyDE will fix negation by putting guessed answers which will rank finally rank at top and then if needed we can use listwise rerank if they can not make it to top-5 in top-10 but remember listwise will add latency so we need to check if need high precision with latency or low precision with good latency"

**Verifier note:** Perfect. Hits every key point — HyDE recovers retrieval-miss; listwise can't help if doc not in candidate set (GIGO floor); after HyDE recovers the docs, listwise CAN refine ordering; stacking both = eval-driven layered fixing; latency tradeoff is the production decision.

### Verdict

**4/4 with depth.** Salman is at production-ready understanding. Mechanics, routing, metric interpretation, and cross-lesson connection all coherent. Cleared to attempt the user-1 challenge.

## Quizzes

End-of-lesson recall — 5 questions covering listwise mechanics, RAGAS metric anatomy, eval-driven dev, cross-lesson routing, and the regression-as-finding meta-lesson.

### LQ1 — Sliding-window listwise rerank: when does bubble-forward break?

**Q:** RankGPT's sliding window assumes a "best-first contract" from the upstream stage. Name three conditions under which a genuine winner buried in the input list **fails to bubble forward** to position 1, and explain why each one breaks the design.

<details>
<summary>Answer</summary>

1. **Multiple strong candidates inside one window.** If the genuine winner ranks 2nd or 3rd inside any window (instead of 1st), it doesn't move forward enough on that pass. With `stride < window_size`, it gets a second chance in the overlap region — but if it loses inside *every* window it appears in, it stays put. (Q3 "stuck at boundary" failure.)
2. **Bubble depth exceeds slide count.** With `n=100, w=5, s=2`, lifting position 100 → 1 takes ~48 sliding iterations. At ~5s per LLM call that's 4 minutes per query. Production keeps `n ≤ 20` so the input fits in one window — bubble depth never has to scale.
3. **GIGO at upstream.** If the cross-encoder's ordering is mostly noise (uncalibrated, wrong domain), every window the LLM sees has bad neighbors, so the LLM can't anchor its judgment. Listwise can only re-judge what reaches it — if the candidate set is randomized garbage, listwise can't recover signal.

</details>

### LQ2 — RAGAS metric anatomy

**Q:** You add LLM listwise rerank to a RAG pipeline. Which RAGAS metric is most likely to MOVE — up or down — and which one are you LEAST likely to see change? Explain.

<details>
<summary>Answer</summary>

**Most likely to move (up): `context_precision`.** Listwise rerank's whole job is "promote the relevant chunks to the top of the candidate set." That's exactly what context_precision measures — the position-weighted average of where relevant chunks land. If listwise works on this corpus, this is where the lift shows up.

**Least likely to change: `answer_relevancy`.** Answer_relevancy uses only `(question, answer)` and grades topic alignment. Reranking changes WHICH chunks the answer LLM sees, but if both rerank-on and rerank-off retrievals contain *some* on-topic chunk, the answer LLM produces a similarly on-topic answer either way. Our cooking-corpus eval saw this exactly — answer_relevancy stayed flat at ~0.31 across all three configs despite faithfulness regressing.

**Faithfulness can move either direction** depending on whether the new top-5 contains better grounding (lift) or pulls in confusing context that triggers refusals/hallucinations (regress). Our eval showed regress.

</details>

### LQ3 — Cost / latency production policy

**Q:** Given LLM listwise rerank costs ~9× more and adds ~35× latency for ~5 NDCG points of average lift, name FOUR signals that should make you ROUTE a specific query to the listwise stage in production (vs skipping to cross-encoder only).

<details>
<summary>Answer</summary>

1. **Cross-cutting comparison** — query contains "which", "longest", "compare", "most", "best", etc. Pointwise cross-encoder structurally can't compare across docs; listwise can. Strongest single signal.
2. **Negation polarity** — query contains "not", "without", "except", "doesn't". Bi-encoders embed negation close to non-negation; listwise can read joint polarity.
3. **High-stakes tier** — enterprise customer, regulated domain, paid plan. Latency tax is acceptable when wrong-answer cost is high.
4. **Cross-encoder confidence is low** — if the cross-encoder's top-1 score is borderline (close to top-2), there's headroom for listwise to add value. If top-1 confidence is high, skipping listwise is free precision.

The general principle: listwise is **precision-targeting** — only worth it when the failure mode listwise actually fixes is present in the query. Route by query shape, not blanket-on.

</details>

### LQ4 — Cross-lesson routing (the meta-pattern)

**Q:** Lessons 5, 6, 7, 9 all attack the same fundamental problem at different pipeline layers. Name that root problem in one sentence, and explain the layer + fix mapping for each lesson.

<details>
<summary>Answer</summary>

**Root problem:** *Single-input scoring (pointwise) can't reason about relationships between candidates — across documents, polarity, multi-hop.*

**Layer + fix map:**

| Lesson | Layer | Pointwise tool that fails | Fix |
|---|---|---|---|
| 5 | Retrieval — lexical | bag-of-words BM25 misses semantic paraphrase | hybrid (BM25 + dense + RRF) |
| 5 | Retrieval — dense | bi-encoder misses exact identifiers (codes, SKUs) | hybrid (same RRF) |
| 6 | Rerank | cross-encoder pointwise can't compare across candidates | (sets up the problem listwise solves) |
| 7 | Query | bi-encoder embeds the query the same way regardless of polarity / shape | HyDE / multi-query / decomposition / self-query |
| 9 | Rerank | cross-encoder pointwise still can't compare | LLM listwise rerank |

The **2026 mature pipeline** stacks these in order of cost: self-query → HyDE/decomposition → hybrid → cross-encoder → LLM listwise → answer LLM. Each layer compensates for a structural limitation of the cheap primitives below it. Once you see the pattern, the playbook stops feeling like a list of tricks and starts feeling like a coherent **compensation stack**.

</details>

### LQ5 — Eval-driven dev: the two-tier gate

**Q:** Your CI eval gate has both an **absolute floor** (`faithfulness >= 0.85`) AND a **relative tolerance** (`drop > 0.02 vs last run` fails). Why both? What failure mode does each catch that the other doesn't?

<details>
<summary>Answer</summary>

- **Absolute floor catches *broken-on-its-own-merits*.** A pipeline that produces 0.50 faithfulness on its first run has nothing to compare against — there's no "last run" — but it's clearly not shippable. Without the floor, the very first deploy could ship anything.
- **Relative tolerance catches *gradual decay invisible against the floor*.** A pipeline that drifts from 0.92 → 0.91 → 0.90 → 0.88 over several PRs never trips the 0.85 floor on any single PR — but the cumulative drop is real. Without the relative gate, slow regression is invisible.

The combination is **defense in depth**. Floor catches one-shot disasters; tolerance catches death-by-thousand-cuts.

**Bonus subtlety:** the relative tolerance must be GENEROUS ENOUGH to absorb LLM-judge stochastic noise (~1-3 points on small golden sets, much less on large ones). If the tolerance is tighter than the noise floor, every PR fails the gate randomly. Two ways to fix: bigger golden set (noise averages out) OR multiple-run averaging (`mean ± stdev` instead of bare numbers).

</details>

### Memorable lines from this lesson (steal-this)

> **Eval is a scorecard, not a vibe.** — Until you have RAGAS numbers, every change to your RAG pipeline is a coin flip. With them, every change is a measurable hypothesis you can ship or roll back on evidence.

> **Rerank is a tool; the eval is the diagnosis; production policy is the prescription.** — Don't ship LLM rerank because it sounds good. Ship it because the eval shows it lifts a real failure mode for a real query type at a latency cost you can pay for the queries you actually serve.

> **Faithfulness is honesty, not correctness.** — A faithful answer to a wrong source is still wrong. That's why source curation, reference-based eval, and runtime grounding checks live in different places.

> **A failed hypothesis is data, not failure.** — When the eval falsifies "this should help," the eval is working. The result is the diagnosis, not the verdict on your skill.

> **Same failure, different layers — stack the fix.** — Pointwise primitives can't reason cross-document. The fix lives at the layer that surfaces the symptom: query rewriting recovers retrieval misses, listwise reranking re-orders what was found.

