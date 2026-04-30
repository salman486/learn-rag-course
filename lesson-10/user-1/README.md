# Lesson 10 user-1 — Production RAG Operations (Capstone Challenge)

Turn the support-ticket RAG you built in lesson 7 (and reranked in lesson 9)
into a deployable service: caching, observability, a CI eval gate, and a
200-query replay log that proves the cache is doing real work without serving
wrong answers.

This is the capstone. Estimate: **60–90 minutes**. The "10–30 minute" sticker
on earlier lessons is a lie this time — there are five components and a
postmortem.

---

## What you're building

1. **`observe.py`** — JSONL trace logger in OpenInference style. Each pipeline
   stage emits a span; spans nest. Phoenix and LangSmith both ingest this
   schema.
2. **`cache.py`** — semantic cache. A Chroma collection of past `(query, answer)`
   pairs, cosine-matched against incoming embeddings. Threshold is configurable.
3. **`ci_eval.py`** *(implemented for you, with a new flag)* — the regression
   gate from lesson 9, evolved with `--cache-aware` to score cached responses
   separately. Read it; tweak it if you want.
4. **A 200-query replay** — `data/traffic_replay_200.json`. 60 near-dups,
   130 novel support queries, 10 OOD. The replay driver (`traffic.py`) is
   implemented; you wire it into `main.py`.
5. **`postmortem.md`** — one page on which threshold you shipped and why.
   Numbers, not vibes.

---

## Hard requirements (what "done" means)

- **Hit rate >= 25%** at threshold **0.93** on the 200-query replay.
- **Wrong-answer rate < 1%** on cached responses (RAGAS faithfulness or
  claim_overlap >= 0.85 on the cached-response sample).
- The CI eval workflow (`.github/workflows/eval.yml`) blocks the build when:
  - faithfulness aggregate drops below 0.85, OR
  - faithfulness regresses >5% from the last passing run.
- Every test in `tests/test_main.py` passes.
- `postmortem.md` is filled in.

---

## Setup

```bash
source ../../.venv/bin/activate
pip install -r requirements.txt

# Keys: this repo's working .env lives at lesson-04/agent-1/.env and is loaded
# automatically by pipeline.py. You don't usually need a .env in this folder.
# Copy .env.example only if you want to override one of JINA / GROQ / ANTHROPIC.
```

The corpus is `data/tickets.json` (copied from lesson-09 user-1) — you don't
need to re-embed or re-index it. The first call to the pipeline rebuilds the
Chroma collection if one doesn't exist already.

---

## Where to start (the playbook)

> **Open `tests/test_main.py` FIRST.** Read every `from X import Y` line. The
> import block IS the contract — every name that block expects must exist as
> a stub before pytest can even collect the file. The stubs already live in
> `cache.py` and `observe.py`; they raise `NotImplementedError` so you see
> loud failures, not silent passes.

Recommended order:

1. Run `pytest tests/ -x -q`. Watch the stubs fail. That's your TODO list.
2. Implement `cache.py` first — it's the smallest, and the tests for it are
   the most concrete (`test_cache_hit_above_threshold`,
   `test_cache_threshold_is_configurable`, etc.).
3. Implement `observe.py` next — `start_span` returning a context manager,
   nested spans recording `parent_id` correctly. Two tests pin this.
4. Smoke-run with `python main.py --mock --limit 20` once both are green.
5. Run the full replay: `python main.py --limit 200`. If hit rate is way off
   target, tune the threshold (start at 0.85, 0.90, 0.95 — see Hint 2).
6. Fill in `postmortem.md`.
7. Re-run the full test suite: `pytest tests/ -q`. Should be all green.

### Pseudo-then-code

You've done pseudo-then-code for seven lessons. Keep doing it — write the
pseudo for each TODO inline as a comment, then translate. Ask for help on
any individual TODO if the translation feels rough.

---

## Hints (open in order, only when stuck)

<details>
<summary>Hint 1 — vague (try this first)</summary>

The cache is a single Chroma collection. `lookup` calls
`collection.query(query_embeddings=[q_emb], n_results=1)`. `insert` calls
`collection.add(ids=[id], embeddings=[q_emb], documents=[query], metadatas=[{...}])`.

The trace logger is a stack of span ids. `start_span` looks at the top of the
stack to find the current parent. The `__enter__` of a Span pushes itself
onto the stack; `__exit__` pops itself off and writes a JSONL line.

</details>

<details>
<summary>Hint 2 — specific (after you've tried)</summary>

For threshold tuning, sweep three values:

```bash
python main.py --threshold 0.85 --limit 200
python main.py --threshold 0.90 --limit 200
python main.py --threshold 0.95 --limit 200
```

Compare hit rate vs the OOD-hit count (any non-zero OOD hits at a given
threshold are false positives). Salman's pick should land around 0.90–0.93;
your numbers may differ depending on how Jina embeds your specific queries.

For the false-positive sanity check, run with
`--measure-false-positives` — this re-runs `claim_overlap` on the cached
samples to estimate the wrong-answer rate.

</details>

<details>
<summary>Hint 3 — near-solution (last resort)</summary>

If your hit rate is **0%** even at threshold 0.85, you're probably comparing
**distance** instead of **similarity**. Chroma returns DISTANCE in cosine
space, not similarity. Convert with:

```python
score = 1.0 - distance
if score >= self.threshold:
    return CacheHit(...)
```

For nested spans in `observe.py`: the `TraceLogger` keeps a `_stack: list[str]`.
`Span.__enter__` does `self.logger._stack.append(self.span_id)`; `__exit__`
pops only if the top of the stack is `self.span_id` (don't blindly pop —
exception paths can interleave). And `start_span` does:

```python
if parent_id is None and self._stack:
    parent_id = self._stack[-1]
```

Reference implementations live in `lesson-10/agent-1/cache.py` and
`lesson-10/agent-1/trace.py`. Read them only after your own draft fails.

</details>

---

## Verify checklist

- [ ] `pytest tests/ -x -q` is green.
- [ ] `python main.py --limit 20 --mock` runs end-to-end and prints metrics.
- [ ] `python main.py --limit 200 --threshold 0.93` runs against real keys.
- [ ] Hit rate at threshold 0.93 is **>=25%** on the 200-query replay.
- [ ] OOD queries (`kind == "ood"`) have a hit rate near 0%.
- [ ] `python main.py --limit 200 --measure-false-positives` reports a
       wrong-answer rate < 1% on cached responses.
- [ ] `postmortem.md` is filled in with numbers.
- [ ] `python ci_eval.py` returns exit 0 on golden_set_5.json.

---

## Salman's recurring struggle reminders (read these — they bite every time)

- **`argparse` goes inside `main()`, not at module top.** Module-level
  `parser.parse_args()` runs at import time and breaks `pytest`. Lesson 1 / 2
  scaffolds. `main.py` here already follows the rule — match it.
- **`tests/test_main.py` IS the spec.** When pytest fails at import, you're
  missing a stub — add it. Don't write logic to make a test pass that didn't
  even import.
- **Delete left-over scaffolds.** This challenge keeps `pipeline.py` lean —
  if you copy bits from lesson-9 user-1, drop the imports / helpers you
  aren't using. A scaffold full of dead imports is a smell.
- **Runtime debugging discipline.** When something breaks, your first move
  is `print(type(x), repr(x))` on the suspicious value — NOT reaching for
  pdb. The Chroma return type (dict-of-lists) bites here often. Confirm you
  know what `result["ids"]`, `result["distances"]`, `result["documents"]`
  actually look like before assuming.

---

## What postmortem.md must answer

1. **Threshold I shipped** — single number, plus one sentence on why.
2. **How I measured false-positive rate** — what cached-response sample,
   what scorer (claim_overlap or RAGAS), what threshold for "wrong".
3. **Hit rate at the chosen threshold** — overall plus per-kind
   (near_dup / novel / ood).
4. **What I'd change if I had another week** — 2–3 concrete next steps.

---

## Layout

```
lesson-10/user-1/
├── README.md                       (this file)
├── requirements.txt
├── .env.example
├── data/
│   ├── tickets.json                (copy of lesson-09 user-1's corpus)
│   ├── golden_set_5.json           (5 queries — CI gate subset)
│   └── traffic_replay_200.json     (130 novel + 60 near_dup + 10 OOD)
├── observe.py                      STUB (you implement)
├── cache.py                        STUB (you implement)
├── pipeline.py                     IMPLEMENTED (slim wrapper around lesson-09)
├── ci_eval.py                      IMPLEMENTED (RAGAS gate + --cache-aware)
├── traffic.py                      IMPLEMENTED (replay driver, instrumented)
├── main.py                         IMPLEMENTED (CLI: --threshold, --limit, --mock, ...)
├── postmortem.md                   STUB (you fill in)
├── .github/workflows/eval.yml      IMPLEMENTED (CI gate workflow)
└── tests/test_main.py              IMPLEMENTED (the spec)
```

---

**This is the final lesson.** When the tests are green and the postmortem
is filled in, the support-ticket RAG is officially deployable. Ship it.
