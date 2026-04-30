# Lesson 8 user-1 — Review

**Verdict: PASS**

- Tests: 1 passed, 3 skipped (key-gated). Zero failures.
- Eval delta: baseline failure_rate 0.067 → contextual 0.033 (**50% relative reduction** vs the 20% target).
- Anaphora subset: 0.286 → 0.143 failure rate (the queries the technique was designed for moved the most — exactly what you want to see).
- Direct subset: unchanged at 0.0 doc_hit failure (good — contextual didn't break anything that already worked).

## What worked

- **Prompt shape is tight.** Plain instructions + one-shot, with a constrained output schema (`[product area] issue; [tier]-tier customer; [status].`). The model produced uniform, parseable blurbs across all 35 tickets — no preamble, no hallucinated tiers, no "Sure! Here's the summary" garbage. That's the whole game with cheap LLMs.
- **Caching strategy is solid.** Save-every-5 protects against 429 storms, total_usage tracks only fresh generations (cache hits cost zero — correct accounting), and the final `_save_cache` at the end ensures partial progress survives even with non-multiple-of-5 ticket counts.
- **Metadata carries `prepended_context` and `original_text` separately** — eval can inspect what the LLM actually generated without parsing the document string. Good production hygiene.
- **The few-shot example is genuinely outside the eval set** (no eval query asks about profile-picture uploads) — Salman thought about leakage, not just blindly copying an Anthropic snippet.
- **Cost reporting is honest** — prints prompt/completion/total token counts plus a $-estimate, so you can see the technique's cost per index in absolute terms.

## What's worth a second look

Inline Diffity comments on `lesson-08/user-1/contextual.py`:

- **L92 — Cache has no version key.** Edit `CONTEXTUAL_PROMPT` and every cached blurb is silently stale; `index_contextual` never re-generates because count() > 0. Hash the prompt and invalidate on mismatch.
- **L252 — `count() > 0` is a fragile idempotency guard.** A crash mid-ingest leaves a half-populated collection that subsequent runs skip. Use `count() == len(tickets)` and either delete or raise on partial state.
- **L169-177 — Few-shot example uses a real SKU (`NIMBUS-4012`).** No leakage observed in this eval, but it's free to swap to a synthetic SKU like `EXAMPLE-0000` and remove the entire class of risk.
- **L199 — Empty-SKU path isn't reflected in the prompt.** The docstring claims the LLM will "infer product area from body content" but the prompt never instructs it to do so. All 35 corpus tickets have non-empty SKUs today, so the path is exercised zero times — but the contract is implicit, not explicit.

## Eval sanity check

Per-query inspection turned up two patterns:

- **Q21 regressed** (rank 1 → rank 2 for ticket-17, "version 5.4 client crashes after upgrade"). Both ticket-17 and ticket-28 are PHOENIX-X1 5.4 issues; the contextual blurbs make them look more similar (both `Phoenix ... issue; ...-tier customer; ...`), and the rerank lost the tie-break. Aggregate still wins, but be aware: contextual blurbs can homogenize neighbors when the differentiator is in the body, not the metadata.
- **Q28 still fails in both pipelines.** Expected ticket-23 (Atlas data-export, business, pending). Contextual blurb for ticket-23: `Atlas data-export issue; business-tier customer; pending.` — has "pending" but not "billing". The query says "pending billing issue", and the body of ticket-23 is about an export, not billing. This is a corpus/labeling issue, not a contextual failure — the technique can't fix queries whose ground-truth ticket genuinely doesn't match the user's framing.

## Production note

I'd ship this with two changes before turning it loose on a real corpus: **(1) add a prompt-version key to the cache** so prompt edits don't quietly serve stale blurbs, and **(2) tighten the idempotency check to `count() == len(tickets)`** so a crashed ingest doesn't poison every subsequent query. Everything else is solid — the prompt design, the metadata strategy, the cost accounting are all production-shape. The one thing I'd internalize from this review: **"idempotent" means "produces the right state when re-run", not "skips work when re-run"** — those two diverge the moment something crashes mid-write.
