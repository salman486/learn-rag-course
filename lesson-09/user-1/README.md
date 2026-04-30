# Lesson 9 user-1 — Regression-Gated RAGAS Eval Harness

Build an eval harness that runs RAGAS over the support-ticket RAG, gates regressions, and produces an A/B comparison between cross-encoder-only and cross-encoder + LLM listwise rerank.

## What you're building

`ragas_eval.py` is a CLI you run via `python ragas_eval.py`. On every invocation it:

1. Loads the 30-query golden set from `data/support_golden_set.json`.
2. Runs the support-ticket pipeline in TWO modes — `baseline` (hybrid + cross-encoder) and `rerank` (hybrid + cross-encoder + LLM listwise).
3. Computes RAGAS `faithfulness` and `context_precision` for each (query, mode).
4. Writes per-run results to `evals/{date}_{mode}.json`.
5. **Compares modes**: produces deltas per metric per query.
6. **Finds rerank-winning queries** where LLM rerank lifted `context_precision` but added >2s of latency.
7. **Diffs against the previous run** stored in `evals/last_run_summary.json`.
8. **Decides pass/fail** based on:
   - Absolute floor: `faithfulness >= 0.85` AND `context_precision >= 0.70`.
   - Relative tolerance: no metric dropped >2 points vs last run.
9. Prints a clear pass/fail report with the reasons.
10. Updates `evals/last_run_summary.json` for next time.

After running, write `policy_decision.md` documenting your production routing decision.

## Acceptance

- All tests in `test_main.py` pass: `pytest test_main.py -v`.
- A live `python ragas_eval.py` run completes end-to-end without crashes.
- `evals/last_run_summary.json` exists.
- `policy_decision.md` is filled out with answers to the four questions, grounded in YOUR eval results.
- Find at least one query where LLM rerank wins on `context_precision` AND adds >2s of latency. Document it in `policy_decision.md`.

## Setup

```bash
# from repo root
source .venv/bin/activate
pip install -r lesson-09/user-1/requirements.txt
```

Make sure `GROQ_API_KEY` and `JINA_API_KEY` are exported (or in `lesson-04/agent-1/.env` — `retrieval.py` falls back to that path).

## Workflow

The lesson 9 chat workflow is **pseudo-then-code**: write Python-style pseudocode for each function (signature + 3-5 step plan), share it in the chat, and the assistant translates to working Python. Don't try to write working Python first — the test file defines the contract; pseudocode lets you align before implementation.

## Hints (open if stuck)

<details>
<summary>Hint 1 — Where to start</summary>

Open `test_main.py` first. The `from ragas_eval import (...)` list at the top names every function you need to write. Stub each one with `def name(...): raise NotImplementedError` before writing any logic. That gives you a clean import surface to build against.

</details>

<details>
<summary>Hint 2 — RAGAS sample shape</summary>

For each (query, mode), build a `SingleTurnSample` with:

```python
SingleTurnSample(
    user_input=q,
    response=pipeline_result.answer,
    retrieved_contexts=pipeline_result.contexts,
    reference=item["reference_answer"],
)
```

Then pass a list of samples + the metrics list to `ragas.evaluate(...)` with the judge config from `lesson-09/agent-1/ragas_eval.py:_make_judge`. Mirror that judge setup — different judge family from generator (the agent-1 harness uses `openai/gpt-oss-20b` for the judge and `llama-3.1-8b-instant` for answer generation).

</details>

<details>
<summary>Hint 3 — Diff + gate logic</summary>

Diff is a dict subtraction:

```python
diff = {m: this_run[m] - last_run[m] for m in this_run if m in last_run}
```

Gate logic returns `(passed: bool, reasons: list[str])`. Reasons accumulate so the user sees ALL failures in one report, not just the first. Pseudocode:

```
reasons = []
if this_run["faithfulness"] < THRESHOLD_FAITHFULNESS:
    reasons.append(f"faithfulness {this_run['faithfulness']:.3f} < {THRESHOLD_FAITHFULNESS}")
if this_run["context_precision"] < THRESHOLD_CONTEXT_PRECISION:
    reasons.append(...)
for metric, delta in diff.items():
    if delta < -REGRESSION_TOLERANCE:
        reasons.append(f"{metric} regressed by {-delta:.3f} (tolerance {REGRESSION_TOLERANCE})")
return (len(reasons) == 0, reasons)
```

</details>
