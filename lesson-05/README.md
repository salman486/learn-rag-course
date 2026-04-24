# Lesson 5 — Hybrid Retrieval: BM25, Dense Vectors, and RRF Fusion

## The one-sentence takeaway

**Dense finds meaning. BM25 finds exactness. RRF lets you have both without picking.**

That's the mic-drop line from the tour and the whole lesson in fifteen words. Everything below is the mechanics behind it — why each half works, where each half breaks, how RRF stitches them, and where the stitch itself can unravel.

---

## What you built

**The agent project (`lesson-05/agent-1/`)** — a three-retriever demo over a 20-ticket support corpus.

- A 20-ticket support corpus hand-crafted so three query patterns pop out: rare error codes (ERR_4021), SKU identifiers (ATLAS-7700), and paraphrased symptoms ("app won't start").
- Three retrievers sharing one codebase: `search_dense` (Chroma + Jina v3), `search_bm25` (rank_bm25's BM25Okapi with a whitespace tokenizer), `search_hybrid` (RRF fusion of the two).
- Three carefully-chosen demo queries designed to make each retriever win once — BM25 wins on "ERR_4021 keeps crashing", dense wins on "my app won't start after update", hybrid wins on the mixed "ATLAS-7700 freezing on cold boot".
- A three-column printer that shows each retriever's top-5 side by side so you can watch the ranking disagreements with your own eyes.

**The user challenge (`lesson-05/user-1/`)** — retrofitting hybrid onto the lesson-4 cooking RAG.

- Implemented `search_bm25`, `reciprocal_rank_fusion`, and `search_hybrid` over the 5-recipe corpus (lasagna, cookies, tikka-masala, caesar salad, miso-ramen) already chunked from lesson 4.
- Ran the lesson-4 12-question hard eval across three retrievers (dense, bm25, hybrid) to see what hybrid actually does on real failure cases.
- Verified the noodle-soup failure empirically: hybrid lifted MRR from 0.50 to 1.00 on that query because "soup" acted as a lexically-unique signal — ordinary English, but only miso-ramen is a soup in this 5-recipe corpus, so BM25 weighted it heavily on IDF.
- Observed a regression too: the "serves four" multi-recipe query went from recall=0.50 (dense-only) to recall=0.00 (hybrid), and a 3× over-fetch factor in the clean version fixed it back up to recall=1.00, MRR=1.00.
- Clean version adds `HYBRID_OVERFETCH = 3` — pulls `top_k × 3` from each retriever before fusion, truncates to `top_k` after. All 18 tests green.

---

## Core concepts

### Dense vs lexical retrieval — they fail in orthogonal ways

Dense retrieval turns text into a 1024-dimensional vector of floats and finds documents whose vectors point in the same direction. That's incredible for meaning — "my app won't start" and "the client hangs after upgrade" land close together even though they share zero words. But dense has a blind spot: rare tokens like error codes (ERR_4021), SKUs (ATLAS-7700), and acronyms get chopped by the subword tokenizer into fragments and averaged away during mean pooling. The exact match is diluted into nothing.

Lexical retrieval (BM25) is the opposite philosophy. It matches exact words, has no idea what they mean, and gives a sparse score vector — most values zero because a document only contains a small fraction of the vocabulary. BM25 crushes ERR_4021 queries because rare tokens dominate its IDF weighting. But it can't tell that "the app starts" is semantically the opposite of "the app will not start" — it sees surface-word matches.

Two approaches, two orthogonal failure modes. A query that kills one is often handled by the other. That's the whole opening for hybrid.

### BM25 mechanics — what `tf`, `IDF`, `k1`, `b` each do

The BM25 score for a single query term in one document is this single formula:

```
             (k1 + 1) · tf
IDF(q) · ───────────────────────────────
         k1 · (1 − b + b · dl/avg_dl) + tf
```

- `tf` = how often the term appears in this document (term frequency).
- `IDF(q)` = rarity weight of the term across the corpus. Common words ("the") get near-zero weight; rare words ("ERR_4021") get huge weight.
- `dl` = this document's length in tokens; `avg_dl` = corpus average length.
- `k1` = the saturation knob. Controls how fast repeated hits stop adding score. Score ceiling is `(k1 + 1)`. Default 1.5. Lower = more aggressive saturation, higher = more reward for repeated hits.
- `b` = the length normalization knob. Default 0.75. Penalizes long documents so they don't win purely by volume. `b=0` means no length penalty; `b=1` means full normalization.

Sum this score across every query term to get one document's BM25 score. Rare words dominate because IDF multiplies everything; that's why BM25 demolishes rare-token queries.

The defaults `k1 = 1.5`, `b = 0.75` are not arbitrary — they come from decades of TREC benchmark tuning at NIST since 1992. Elasticsearch, Lucene, Solr, and rank_bm25 all ship them. Only tune if you have a labeled eval set and grid-search shows >5-point gains.

Core mental model: **BM25 rewards hit density, not raw hit count.** A short bug report with two mentions of ERR_4021 beats a long forum thread with five mentions — saturation caps the reward and length normalization crushes the thread.

### Sparse vs dense vectors — the storage + meaning distinction

The mental picture: a sparse BM25 vector is a V-slot vector where V is the vocabulary size (tens of thousands, grows with corpus) and each slot corresponds to ONE specific word. Ticket-04 has ~40 unique words → 40 slots carry real weights, the other 4960+ are zero. "Sparse" literally means mostly zeros.

A dense Jina vector is 1024 floats where EVERY slot has a nonzero value and no single slot corresponds to a word. The neural network learned its own invisible axes during training. Only the overall direction in 1024-d space has meaning.

This is the flip people miss: in a sparse vector you can read each slot ("slot 127 = 2.3 means this doc scores 2.3 for 'err'"). In a dense vector you cannot — only the pattern matters.

Production systems don't actually store the zeros. They use an inverted index — a dictionary mapping each word to a list of `(document_id, weight)` pairs. Documents that don't contain a word are simply not in its list. The math is defined over the full V-dimensional space, but the implementation only ever touches the nonzeros. Sparsity is a property you exploit, not a wasteful shape you carry around.

The storage saving is dramatic. A realistic corpus of 1M documents × 500K vocabulary would need ~2 TB as a dense matrix, ~2.4 GB as an inverted index — three orders of magnitude smaller. That's why BM25 scales to web-sized corpora while dense retrieval needs HNSW tricks.

### Reciprocal Rank Fusion — the formula, what `k` controls, why it ignores scores

RRF does exactly one thing: for every document that shows up in any ranked list, sum `1 / (k + rank)` across every list, then sort by the sum. Four lines of real logic. Works astonishingly well.

```python
def rrf(ranked_lists, k=60):
    scores = defaultdict(float)
    for lst in ranked_lists:
        for rank, doc_id in enumerate(lst, start=1):
            scores[doc_id] += 1 / (k + rank)
    return sorted(scores.items(), key=lambda x: -x[1])
```

The reciprocal `1/rank` makes higher ranks contribute more. The `k` in the denominator flattens the curve — without it, the drop-off from rank 1 to rank 2 is too sharp and a single retriever's top-1 would dominate. With `k=60`, rank 1 is only marginally bigger than rank 2, so a doc at rank 2 on BOTH retrievers beats a doc at rank 1 on only ONE. **Agreement wins.** That's what `k` really is: the agreement dial.

Why this is the mic-drop: different retrievers return wildly different score scales. Cosine 0–1, BM25 unbounded. You can't average a 0.71 with a 12.3 meaningfully. RRF sidesteps the entire calibration problem by ignoring scores — rank 1 from list A plus rank 1 from list B is always the biggest combined number in the universe, no matter what the raw scores were. No normalization, no weighted averaging, no tuning.

RRF also generalizes trivially to 3, 4, or 10 retrievers — pass more lists, sum is wider, zero code changes. That's why every major vector DB in 2026 (Qdrant, Elasticsearch, Weaviate, OpenSearch, Milvus, Vespa) ships RRF as the default hybrid fusion method.

The one thing RRF gives up: confidence. A retriever's rank 1 with score 0.95 ("very strong") and rank 1 with score 0.20 ("nothing confident") look identical. If you need confidence-weighted fusion, look up CombSUM, CombMNZ, or Learning-to-Rank — more setup, rarely beats RRF enough to justify.

### The four different "k"s in hybrid retrieval

One letter, four jobs. This is a genuine naming-collision hazard when writing or reading hybrid retrieval code.

| Name | Lives in | Controls |
|---|---|---|
| BM25 `k1` | BM25 scoring formula | Saturation — how fast repeated occurrences stop adding score |
| BM25 `b` | BM25 scoring formula | Length normalization — penalty for long documents |
| RRF `k` | `1/(k + rank)` fusion formula | Sharpness of rank gap in fusion (the agreement dial) |
| top-`k` | API parameter on every retriever | How many results to return |

BM25's k1/b shape the ranking INPUT to RRF. RRF's k shapes the OUTPUT of fusion. top-k is result size, independent of both.

The upstream/downstream principle: when you have a pipeline, tuning the upstream component affects everything downstream — even if the downstream component (RRF) doesn't directly use upstream outputs (scores). BM25 scores produced the ranks. RRF consumes the ranks. Bad scores → bad ranks → bad fusion. Garbage in, garbage out.

---

## Key mechanics tables

### RRF `k` behavior — rank → `1/(k + rank)`

How the `k` parameter flattens or sharpens the rank-contribution curve. Same rank positions, two different `k` settings.

| rank | 1/(20 + rank) | 1/(60 + rank) |
|------|---|---|
| 1 | 0.04762 | 0.01639 |
| 2 | 0.04545 | 0.01613 |
| 3 | 0.04348 | 0.01587 |
| 5 | 0.04000 | 0.01538 |
| 10 | 0.03333 | 0.01429 |
| 20 | 0.02500 | 0.01250 |

With `k=20`: rank 1 to rank 5 gap ≈ 0.008.
With `k=60`: rank 1 to rank 5 gap ≈ 0.001 (8× smaller).

Rule of thumb: `k` should scale with how many rank positions you're fusing. Few ranks (top-5) → smaller k (20). Many ranks (top-100) → larger k (60 is standard, per the original Cormack 2009 paper).

### BM25 `k1` saturation — `tf` → contribution (with `k1=1.5`, `b=0`)

The TF half of the BM25 formula, isolating saturation. Watch each additional hit add less than the previous.

| tf | contribution | delta vs previous |
|----|---|---|
| 0 | 0.00 | — |
| 1 | 1.00 | +1.00 |
| 2 | 1.43 | +0.43 |
| 3 | 1.67 | +0.24 |
| 5 | 1.92 | +0.25 (over 2 steps) |
| 10 | 2.17 | +0.25 (over 5 steps) |
| ∞ | 2.50 | asymptote at `k1 + 1` |

First hit gives 1.0. Tenth hit adds almost nothing. Score ceiling is exactly `k1 + 1`. That's saturation — the sponge can't absorb more water.

### MRR (Mean Reciprocal Rank) cheatsheet

Per query, find the rank of the first correct answer, compute `1/rank`, then mean across all queries. Memorize these so you can eyeball per-query metrics without a calculator.

| Rank of first correct | Reciprocal rank |
|---|---|
| 1 | 1.000 |
| 2 | 0.500 |
| 3 | 0.333 |
| 4 | 0.250 |
| 5 | 0.200 |
| 6 | 0.167 |
| 7 | 0.143 |
| 8 | 0.125 |
| 9 | 0.111 |
| 10 | 0.100 |
| Not in top-k | 0.000 |

MRR differs from recall. Recall@5 is yes/no ("did the right answer appear somewhere in top-5?"). MRR is graded ("where did it appear?"). A correct answer at rank 4 gives recall@5 = 1.0 but MRR = 0.25 for that query. The LLM reads documents in rank order and may generate an answer grounded in the 3 wrong ones above — recall looks fine, MRR catches this.

### The four "k"s — naming collision

Already in the concepts section above; repeating as a standalone table because you will re-read this one every time you tune hybrid retrieval.

| Name | Lives in | Controls |
|---|---|---|
| BM25 `k1` | BM25 formula | Saturation — how fast repeated occurrences stop adding score |
| BM25 `b` | BM25 formula | Length normalization — penalty for long documents |
| RRF `k` | RRF formula `1/(k + rank)` | Sharpness of rank gap in fusion |
| top-`k` | API parameter | How many results to return |

---

## When hybrid wins / loses / can hurt

Three query-shape patterns to diagnose. The playbook below assumes you already know which one you're dealing with.

**Rare-token queries → hybrid wins cleanly.** Queries containing error codes, SKUs, proper nouns, version strings, acronyms, quoted substrings, anything the dense embedder's subword tokenizer would slice up and average away. Dense dilutes the rare token; BM25 crushes it; RRF takes both voices and the right answer surfaces. This is the hybrid sweet spot — "ERR_4021 keeps crashing" in the agent demo, "how long should the noodle soup base simmer?" in the challenge (where "soup" was lexically unique to miso-ramen in a 5-recipe corpus).

**Pure paraphrase queries → dense wins; hybrid may add no value.** Queries where the user describes the same thing with different words and no rare tokens — "my app won't start after update" matching "Client application hangs after version 5.4 upgrade" in the demo. Dense understands the intent. BM25 chases surface words into unrelated tickets (dark mode containing "starts"). Hybrid keeps dense's signal but may dilute it with BM25's noise.

**Pure-prose corpora with no rare tokens → hybrid CAN HURT via RRF dilution.** This is the Q6 insight the tour underplayed. On news articles, essays, chat transcripts — corpora where BM25 has nothing unique to contribute — BM25's false-positive enthusiasm for lexically-matching-but-semantically-wrong docs gets summed into the RRF score. Mechanism:

```
1/(60+1) + 1/(60+15) = 0.0164 + 0.0133 = 0.0297
```

That's enough to push a wrong doc (BM25 rank 1, dense rank 15) into the fused top-5 when correct dense-top-3 docs absent from BM25's top-5 sit at ~0.0161 each. One bad strong vote outweighs a good weak vote. The `k` parameter is supposed to smooth this but on pure prose where BM25 is frequently wrong at rank 1, no `k` saves you. ALWAYS A/B test dense-only vs hybrid on your eval set before shipping.

**Under-fetching — the separate failure mode exposed in the challenge.** Even on corpora where hybrid should win, if you only fetch top-5 from each retriever, docs that are deep in one retriever's ranking but highly-ranked in the other never reach the fuser. The serves-four regression (recall 0.50 → 0.00 under hybrid) was exactly this shape. Fix: over-fetch by 3×–10× before fusing, then truncate to top_k after. Fully fixed the regression (recall → 1.00, MRR → 1.00) on the clean challenge version.

Two different failure modes with two different fixes. Corpus-type mismatch (pure prose) → route queries or skip hybrid; over-fetching doesn't help because the BM25 ranking itself is bad. Under-fetching (any corpus) → over-fetch cheaply and ship. The first needs an eval-driven decision. The second is a free no-brainer default.

---

## Production playbook

The 2026 tuning playbook, in priority order. This is the answer to "my RAG quality is bad, what do I do?"

1. **Chunking first.** Recursive chunking with 512-character chunks and 80-character overlap (the lesson-3 default) solves most retrieval problems. Chunks too big dilute the embedding; chunks too small lose context. Highest-leverage fix by a wide margin — cheap, requires zero new infrastructure, typically lifts recall@5 by 10–25 points if chunks were wrong.

2. **Reranker second.** A cross-encoder reranker (Cohere Rerank, Jina Reranker, bge-reranker-v2) takes the top-20 and re-scores them by reading query and document together. Catches nuance the bi-encoder embedder missed. One function call per query, 100–300 ms latency, very high-quality improvements. Lesson 6 territory.

3. **Hybrid third (BM25 + RRF, over-fetch 3×).** If the corpus contains identifiers, codes, SKUs, product names, abbreviations — any rare-token content — hybrid is a nearly free win. Cost is ~1.5–2× query latency (one extra call to the inverted index) and maybe 10–20% extra RAM for the BM25 index. Ship with a 3× over-fetch factor as the safe default. Always A/B test on pure-prose corpora before shipping.

4. **NEVER swap embeddings first.** Rookie mistake. Expensive (re-embed the entire corpus), rarely helps more than 2–5 points, and makes ablation impossible — once the embedder changed, you can't tell if the fix came from the new model or from chunking changes along the way. Save the embedder swap for last.

Important nuance from the comprehension check: for rare-token queries specifically, rerank can't rescue a missed retrieval — it only reorders what's already in the candidate set. If dense dropped the v2.3.1 chunk at rank 50 due to subword dilution, rerank never sees it. For rare-token failures, **hybrid is the right tool and rerank's role is limited.** The playbook is a priority ORDER, not a required strict pipeline. Diagnose the failure mode, apply the matching fix.

Production reality: every major vector DB ships hybrid retrieval with RRF out of the box. Rolling your own (like this lesson) is for learning. When you ship to production, you'll most likely flip a flag.

---

## Empirical results from the challenge

Ran dense, bm25, and hybrid against the 12-question lesson-4 hard eval. Aggregate metrics on 11 scored questions, top-5:

**First version (no over-fetch):**

| Retriever | Recall | Precision | MRR | Chunk hit |
|---|---|---|---|---|
| dense | 0.955 | 0.709 | 0.773 | 0.857 |
| bm25 | 0.955 | 0.618 | 0.939 | 0.714 |
| hybrid (top-5 each) | 0.864 | 0.673 | 0.909 | 0.857 |

Aggregate MRR jumped 0.773 → 0.909 (meaningful improvement in ranking quality) but recall DROPPED from 0.955 → 0.864. Hybrid gained top-1 precision at the cost of losing one document somewhere.

Per-query breakdown of the three lesson-4 failures:
- **Noodle-soup** — FIXED. Dense MRR 0.50 → hybrid MRR 1.00. BM25 caught "soup" (lexically unique in a 5-recipe corpus), RRF promoted miso-ramen to rank 1.
- **Raw-egg distractor** — FIXED. Dense MRR 0.25 → hybrid MRR 1.00. BM25 weighted "raw" heavily; caesar salad surfaced at rank 1.
- **Serves-four** — REGRESSED. Dense recall 0.50 → hybrid recall 0.00. Neither retriever had caesar or tikka in their top-5, so fusing their candidate pools had zero support for the correct answers. This is Q6's RRF dilution in action, live.

**Clean version (3× over-fetch):**

| Retriever | Recall | Precision | MRR | Chunk hit |
|---|---|---|---|---|
| dense | 0.955 | 0.709 | 0.773 | 0.857 |
| bm25 | 0.955 | 0.618 | 0.939 | 0.714 |
| hybrid (3× over-fetch) | **1.000** | **0.727** | **1.000** | 0.857 |

Serves-four specifically: recall 0.00 → 1.00, MRR 0.00 → 1.00. Hybrid returned `[caesar, lasagna, caesar, tikka, caesar]` — both expected recipes present, caesar at rank 1. The regression was entirely a fetching problem, not a fusion problem.

Two truths to internalize side by side. **Hybrid is powerful** — 12-question MRR went from 0.773 to 1.000 with a one-line change. **Hybrid has failure modes** — RRF dilution on pure-prose corpora (untested here but mechanistically demonstrable), under-fetching on any corpus. The aggregate win hides real regressions on specific query types until you inspect per-query failures. Always eval per-query, not just globally, before shipping.

---

## Consolidated glossary (ESL-friendly)

Literal meaning first, technical meaning second. This is your dictionary for re-reading any sentence above without Googling.

- **lexical** — literally "about words," from Greek *lexis*. Retrieval that matches exact character sequences with zero understanding of meaning.
- **sparse** — thinly scattered, not crowded, like a sparse forest. A vector where most positions are zero because a document only contains a small fraction of the vocabulary.
- **dense** — closely packed together, like a dense forest. A vector where every position carries a meaningful nonzero value.
- **fusion** — melting two things into one, like welding two pieces of metal. Combining two or more ranked lists into a single combined ranking.
- **reciprocal** — flipped around; `1/x` is the reciprocal of `x`. In RRF, `1/(k + rank)` means rank 1 produces a big number and rank 100 produces a tiny one.
- **corpus** — Latin for "body." Here: the body of documents being searched.
- **recall** — bringing back to mind. In retrieval: of all the truly-relevant documents, how many did your top-k actually bring back?
- **precision** — being on-target, hitting exactly what you aim at. Of the documents in your top-k, how many were actually relevant?
- **tradeoff** — trading one thing for another when you can't have both. Hybrid trades a bit of query latency for better recall; RRF trades confidence information for calibration-free fusion.
- **acronym** — a short name pronounced as a word (NASA, SKU), from Greek *akros* (tip) + *onym* (name). Matters here because acronyms look like noise to a dense embedder's subword tokenizer.
- **playbook** — from American football, literally the book of planned plays a team studies before a game. Here: the recommended priority ORDER of RAG fixes (chunking → rerank → hybrid, never swap embeddings first).
- **orthogonal** — at right angles, independent of each other, from Greek *orthos* (straight) + *gonia* (angle). Two retrievers are orthogonal when their failures don't overlap — which is exactly what makes fusion productive.
- **mic drop** — a stage expression. After a performer delivers a killer line, they drop the microphone to signal "nothing can top that." The technical mic-drop here: RRF sidesteps all score-calibration problems by using only rank positions.
- **footgun** — a tool that lets you "shoot yourself in the foot" by accident. Hybrid retrieval on pure-prose corpora is a footgun — looks free, quietly degrades quality via RRF dilution.
- **false positive** — a result flagged as relevant that isn't actually relevant. BM25's enthusiasm for lexically-matching-but-semantically-wrong documents produces false positives.
- **garbage in, garbage out (GIGO)** — old CS saying. Bad inputs produce bad outputs, no matter how good the processing. RRF can't rescue dirty input rankings; if BM25's ranks are wrong, fusion will be wrong too.
- **upstream / downstream** — from rivers. Upstream = earlier in the pipeline; downstream = later. BM25 scoring is upstream of RRF fusion — even though RRF doesn't directly consume scores, tuning upstream k1/b still changes the ranks RRF does consume.
- **naming collision** — when two different things share the same name. BM25 k1, RRF k, and top-k are all called "k"; always disambiguate when writing or reading.
- **over-fetch** — fetch more than you need. In hybrid retrieval: pull top_k × 3 (or × 10) from each retriever before fusing, then truncate to top_k after. Gives RRF a wider candidate pool to work with.
- **plateau** — a flat level reached after a climb. Hybrid retrieval quality plateaus around 3–4 retrievers; adding more rarely helps because retrievers fail in limited independent dimensions.
- **saturation** — fullness, like a sponge that can't absorb more water. In BM25: the point where additional occurrences of a term stop adding meaningful score. Score ceiling is `k1 + 1`.
- **diminishing returns** — economics term. Each additional unit of input produces less additional output than the previous one. BM25's TF saturation models diminishing returns on repeated term hits; fusing more than ~4 retrievers shows diminishing returns on quality.
- **asymptote** — a line a curve approaches forever without quite touching, from Greek *asymptotos* (not falling together). BM25's TF contribution asymptotes at `k1 + 1` as tf → ∞.
- **hit density** — hits per unit of document length. BM25 rewards density, not absolute hit count. Two hits in a 30-word doc beat five hits in a 600-word doc.
- **grid search** — testing every combination in a grid of parameter values. Exhaustive but thorough. Used to tune k1/b when you have a labeled eval set.
- **scale-free** — describing a quantity whose meaning doesn't depend on the unit or range of measurement. Ranks are scale-free — "rank 1" means the same thing whether the underlying scores were cosine similarities or unbounded BM25 scores.
- **CSR / sparse matrix** — Compressed Sparse Row. A storage format that holds only the nonzero values, their column positions, and row boundaries. Used by SciPy and sklearn for sparse numerical data like BM25 term-document matrices.
- **dictionary (CS)** — a data structure mapping keys to values with constant-time lookup (Python `dict`, Java `HashMap`). The inverted index is a dictionary mapping words → lists of documents.
- **inverted index** — "inverted" = flipped. Raw documents are stored `document → words`; an inverted index flips this to `word → list of documents`. Core data structure of search engines since the 1970s; how every real BM25 implementation actually stores sparse vectors.
- **order of magnitude** — a factor of 10. Three orders of magnitude = a factor of 1000. An inverted index is three orders of magnitude smaller than storing the full V-dimensional sparse matrix.
- **calibration** — adjusting measurements so they mean the same thing on a common scale. Dense cosine and BM25 scores aren't calibrated to each other; RRF's trick is to skip calibration entirely by using only ranks.
- **ensemble (in ML)** — combining several weaker predictors into a stronger combined predictor. RRF is an ensemble method where retrievers are the predictors and RRF is the combiner.
- **smoothing constant** — a value added to a formula to dampen sharp changes. `k` in `1/(k + rank)` is a smoothing constant — larger k flattens rank differences.
- **distractor** — a wrong answer that looks tempting. In the lesson-4 raw-egg failure, miso-ramen was a distractor for caesar salad because it mentioned raw egg as a garnish option.
- **aggregate metric** — a single summary number across many queries. Hides individual failures. Always inspect per-query scores alongside aggregates before trusting an aggregate win.
- **materialize** — to cause to appear in physical form; in CS, to actually construct a value in memory rather than leaving it implicit. Real BM25 implementations never materialize the zeros of a sparse vector.

---

## What to review

- **Lesson tour (interactive):** `open localhost:5391/tour/778e8fa7-e3b6-4420-bfdd-bdf6c9c43d71` — 13 steps, intro + each concept with code pointers.
- **Tour content (markdown form):** `/Users/muhammadsalman/sites/diffity-learnings/learn-rag/lesson-05/lesson.md`
- **QA depth and mechanics:** `/Users/muhammadsalman/sites/diffity-learnings/learn-rag/lesson-05/learnings.md` — Q1 through Q8, comprehension check CQ1–CQ4, challenge results, and end-of-lesson quizzes. Richest source for the mechanics the tour glossed over.
- **Agent teaching project:**
  - `/Users/muhammadsalman/sites/diffity-learnings/learn-rag/lesson-05/agent-1/main.py` — 20-ticket support corpus, three retrievers, three demo queries.
  - `/Users/muhammadsalman/sites/diffity-learnings/learn-rag/lesson-05/agent-1/data/tickets.json` — the 20 hand-crafted tickets with error codes, SKUs, and paraphrased symptoms.
- **User challenge:**
  - `/Users/muhammadsalman/sites/diffity-learnings/learn-rag/lesson-05/user-1/main.py` — hybrid retrofitted onto the lesson-4 cooking RAG, with both the original "My Solution" and the "Clean Version" with 3× over-fetch side by side.
  - `/Users/muhammadsalman/sites/diffity-learnings/learn-rag/lesson-05/user-1/REVIEW.md` — PASS verdict, the serves-four regression post-mortem, the over-fetching nudge that the clean version implemented.

---

## Next lesson preview

Lesson 6 is reranking — the cross-encoder layer that sits on top of hybrid retrieval and completes the 2026 quality stack. A cross-encoder takes the top-20 documents that hybrid produced and re-scores each one by feeding the full `query + document` pair through a single transformer that attends across both at once. Unlike the bi-encoder embedder from lessons 1–5 (which encodes query and document independently and then compares vectors), a cross-encoder sees every token of the query simultaneously with every token of the document, so it catches nuance, negation, and context that vector similarity misses. Cost: one model call per candidate (100–300 ms for 20 candidates). Payoff: meaningful jumps in MRR and precision@5 on queries where hybrid put the right answer at rank 3 or 4 instead of rank 1. Important carry-over from lesson 5: rerank can only reorder what's already in the candidate set, so for rare-token queries where hybrid missed the correct doc entirely, rerank won't rescue you. Chunking → hybrid → rerank is the priority order; applying them in the right places completes the quality stack for production-grade RAG.
