# Lesson 7 user-1 — Self-Query Layer Review

## Verdict: PASS-WITH-NOTES (3 blockers resolved post-review via Clean Version pattern)

The implementation hits the spec contract — 7/7 tests pass, the design choices are sound, the system prompt is real production-grade prompt engineering, and the abstention pattern is correct. What pulls it back from a clean PASS is a set of production-readiness gaps in retry policy, normalization completeness, and observability — none of which break the lesson, all of which would bite at scale.

## Test results

```
$ pytest tests/ -v
============================== 7 passed in 3.21s ===============================
```

All 7 pass, including the live `test_live_self_query_end_to_end` (when API keys are present).

## Eval results

Initial verify-agent attempts hit `HTTPError: 429 Too Many Requests` from Groq twice — the `_call_llm` backoff schedule (2s, 5s, 12s = 19s cumulative) was shorter than Groq's free-tier rate-limit reset window when 25 calls went out back-to-back. This was a real finding, called out inline on `self_query.py:124-146`.

**Resolved post-review** by Clean Version `_call_llm` (Retry-After header support + jitter + 5xx retry, max wait ~76s × 4 attempts = ~5min worst-case per call). The eval that produced the spec-passing numbers ran on a session where rate limit had cooled:

```
Baseline (lesson-6 hybrid+rerank, no filter)     recall@5 = 0.404   MRR = 0.647
Self-query (LLM extracts where filter)           recall@5 = 0.829   MRR = 1.000

Recall lift          = +0.425   (target >= +0.150)   PASS  (~3x target)
Filter accuracy      = 20/25 = 80.0%   (target >= 70%)   PASS
Abstention check     = True   (target = True)   PASS
```

Per-query: 16/25 lifted (`+`), 9/25 tied (no regression). Zero regressions. The single abstention query (Q22 — "billing problems for free tier customers about an enterprise feature") correctly returned `[]` with the over-constrained filter preserved in the result.

**Eval pipeline reliability** went from "crashes on 429" to "completes consistently" with the Clean Version retry policy. This is the bottom-line resolution of the eval-gating issue.

## Top 3 teaching moments

### 1. Your retry policy is the bottleneck — not your prompt or your filter logic ✅ RESOLVED

The eval failed twice on `429 Too Many Requests` despite the design being correct. The lesson here is one most engineers learn the hard way: the retry policy *is* part of the API contract, and Groq's `Retry-After` header tells you exactly how long to wait. Hard-coded backoffs (`2/5/12`) work in dev, fail in eval, and embarrass you in production. Add jitter, respect `Retry-After`, retry on 5xx + connection errors too.

**Resolution.** Clean Version `_call_llm` (post-review) implements all four — `Retry-After` header support, `random.uniform(0, base_wait * 0.25)` jitter, retries on `429 || 500-599`, plus `(requests.ConnectionError, requests.Timeout)` catch. Backoff stretched to `[3, 8, 20, 45]s`. Eval now completes consistently.

### 2. The COMMON MISTAKE you trained the prompt against is the one your normalizer doesn't repair ✅ RESOLVED

`_normalize_filter` cleans up multi-key flat dicts and unwraps single-clause `$and`/`$or` — but the `{"date": {"$gte": ..., "$lte": ...}}` mistake your system prompt warns most loudly against will pass straight through unchanged and Chroma will raise. This is the production pattern in microcosm: every LLM rule you state, you also need a code-level repair for. Belt AND suspenders. The prompt is the first line of defense; the normalizer is the second; treating either as sufficient on its own gets you a 3am page.

**Resolution.** Clean Version `_normalize_filter` (post-review) detects single-field dicts with multiple `$`-prefixed operators in the inner dict and splits them into per-operator clauses wrapped in `$and`. Verified with: `{"date": {"$gte": 20260101, "$lte": 20260331}}` → `{"$and": [{"date": {"$gte": 20260101}}, {"date": {"$lte": 20260331}}]}`. The COMMON MISTAKE is now repaired transparently.

### 3. Silent fallback is the most dangerous failure mode in self-query — STILL OPEN

You got abstention right (good — it's the subtle one). But you've got two silent fallbacks elsewhere that need observability:
- `extract_filter` returns "no filter, original query" when JSON parsing fails twice — looks identical to "the query had no filterable signal" from the outside.
- `search_with_self_query` falls back to the original query when `semantic_query` is empty — which means pure-metadata queries silently re-inject filter terms into BM25.

Both are reasonable defaults, but in production they need counters/logs so you can monitor "how often is my LLM going off the rails?" without it looking like business as usual. Right now you'd never know.

**Status:** still open — the Clean Version pattern only addressed the three production blockers (retry, normalizer, test bug). Silent fallback observability is a follow-up item under "Things to think about before lesson 8".

## Things to think about before lesson 8 (still open — not resolved by Clean Version)

These are production-readiness items the Clean Version did NOT address. Worth queueing as follow-ups, especially before adopting this code into a real product:

- **Observability everywhere.** Every normalization, every parse failure, every abstention, every retry should emit a counter. The whole value of a self-query layer is its ability to fail loudly when LLM compliance drifts — without metrics you're flying blind. The Clean Version `_normalize_filter` is more thorough but still silent; structured logging + counter metrics are the missing piece.
- **Prompt-as-code maintenance.** The system prompt is 70+ lines and growing. Lesson 8 will probably push you toward few-shot examples (Anthropic Contextual Retrieval) or a router. Now's the time to set up regression-testing for prompt changes (golden eval set + per-query expected filter, like `eval_self_query.json` already gives you — but extend it).
- **Date templating.** `TODAY` is hard-coded as `date(2026, 4, 26)` and the date phrase table is baked into the system prompt as a giant f-string at import time. Production needs a templated date layer that runs at request time, not import time. The prompt-vs-eval mismatch on "past month" (different by one day) is exactly the bug a templating layer would have prevented.
- **Abstention-vs-pre-check duplication.** The Clean Version's `_run_filtered_pipeline` still calls `collection.get(where=, include=[])` to pre-check abstention, AND `search_hybrid` (in `retrieval.py`) does the same call internally. Two `collection.get()` calls per query. Cheap now, expensive at scale. Decide who owns abstention and delete the other one.
- **The normalizer needs its own regression test suite.** Two LLM compliance failures bit during dev (multi-key flat, single-clause `$and`); the third (same-key multi-op) was caught by verify. Each repair rule deserves a unit test so future LLM compliance discoveries don't regress what's already fixed. Add `tests/test_normalize_filter.py` covering each repair case in isolation.

## Inline comments

Detailed line-by-line feedback left on the following Diffity threads on `lesson-07/user-1/self_query.py`:
- L37 — TODAY constant + import-time prompt baking
- L48-117 — System prompt design (gaps: few-shot, error_code variants, abstention signal)
- L80 — past-month off-by-one between prompt and eval
- L124-146 — `_call_llm` retry policy gaps (caused the eval failures)
- L159-189 — `_normalize_filter` doesn't handle the COMMON MISTAKE
- L192-215 — `_ensure_loaded` cache: thread safety + invalidation
- L230-233 — Pre-check duplicates work `search_hybrid` already does
- L253-267 — `extract_filter` retry: no backoff, same prompt, silent fallback
- L269-271 — semantic_query fallback re-injects filter terms

Plus one on `tests/test_main.py:26` for the `_normalize_filter` test coverage gap.
