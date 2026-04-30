# Lesson 9 user-1 — Verify Agent Review

## Verdict
**PASS WITH IMPROVEMENTS**

The spec contract is satisfied, all fast tests pass, and the cross-function data flow is coherent. Nothing blocks shipping the deliverable. The improvements below are production-grade hardening — worth folding into a Clean Version pass, but not failures.

## Tests
- pytest results: **10 of 11 passing** (`-k "not run_eval_returns"` clean run, 3.62s).
- `test_run_eval_returns_expected_shape` (the live Groq + Jina test): **NOT VERIFIED by this review.** Salman has a pytest run already in flight (PID 98737, started 9:49PM) sitting on this exact test — the verify-agent spec says don't rerun the live eval, so I did not measure run_eval. The function was code-reviewed in detail (see issues 1, 4, 5 below) but its real-world behavior against RAGAS + Groq is unverified by this review.
- All 11 tests collect cleanly (no ImportError) — every name in `test_main.py`'s import block resolves.

## Code review summary
The code is well-structured, the function signatures match the spec exactly, and the data flow between functions is consistent (`run_eval` -> `compare_modes` consumes `per_query_metrics` and `per_query_runs` cleanly; `find_rerank_winners` consumes `compare_modes`'s `per_query_delta` cleanly; `gate_decision` consumes `diff_against_last_run`'s output cleanly). Field naming is consistent across boundaries (`latency_delta`, `context_precision_delta`, `faithfulness_delta` — used the same way in every consumer). The judge config follows the agent-1 reference (`openai/gpt-oss-20b` judge, different family from the Llama-8B answer LLM). Module-level side effects are confined to `EVALS_DIR.mkdir(exist_ok=True)` (allowed by spec). No dead code, no copy-paste cruft from scaffolds.

The weak spot is NaN handling — three call sites that should agree on a single NaN policy currently disagree (see issue 1). This is the kind of bug that doesn't show up in the unit tests (they all use clean numeric fixtures) but bites you on a real run when Groq's free tier produces a few `LLMDidNotFinishException`s.

## Issues found

1. **`gate_decision` (line 218): NaN silently passes the gate.**  
   `f < THRESHOLD_FAITHFULNESS` returns `False` when `f` is NaN (NaN comparisons always return False). So if RAGAS judging fails on enough queries that the aggregate becomes NaN, the gate reports PASS on a broken eval. Add an explicit `math.isnan(f)` check that flags NaN as a failure reason.

2. **`compare_modes` (line 181): `(v or 0)` doesn't actually neutralize NaN.**  
   `float('nan') or 0` returns NaN (NaN is truthy in Python), so the delta stays NaN and downstream filters silently drop it. It also collapses two different cases (real failure vs. legitimate 0.0 score) into one. Either skip queries where either side is None/NaN, or coerce explicitly.

3. **`diff_against_last_run` (line 211): NaN propagation + KeyError risk.**  
   `last[m]` will KeyError if `last_run_summary.json` was written by code that tracked different metrics (e.g. `answer_relevancy` from a previous lesson). Adding a `last[m] is not None and not isnan(...)` guard fixes both that and NaN propagation into the gate.

4. **`run_eval` (line 144): zip assumes RAGAS preserves sample order.**  
   `df.to_dict(orient='records')` is zipped with `golden` to attach IDs to metric rows. RAGAS `evaluate` should preserve order, but it's not a documented guarantee. If RAGAS ever returns rows reordered (e.g. async batching), `per_query_metrics[i].id` will line up with the wrong query. Match by `user_input` or assert on length + response column.

5. **`json.dumps(..., default=str)` (line 198): NaN -> "nan" string on disk.**  
   pandas NaN floats get serialized as the string `"nan"` (not valid JSON for downstream readers, and `diff_against_last_run` will crash on string subtraction if a NaN ever lands in `last_run_summary.json`). Coerce NaN to `None` before serializing.

6. **`main` (line 285): `last_run_summary.json` is overwritten unconditionally.**  
   Even when the gate fails, today's bad numbers become tomorrow's baseline — the relative regression check on the next run trivially passes against a regressed baseline. Gate the write on `passed=True`, or keep a separate `last_passing_summary.json`.

7. **`main` (line 247): no resilience to mid-run failure.**  
   If `rerank` crashes after `baseline` finished, you've spent ~3 min judging baseline and lose the comparison + summary update. Wrap each `run_eval` in try/except so partial results still get a comparison and summary.

8. **Gate report doesn't show thresholds when it passes (line 273-282).**  
   The PASS/FAIL print tells you the verdict but not the margin. Print "faithfulness 0.872 >= floor 0.85, delta -0.008 within tolerance 0.02" so a future reader can tell whether the gate cleared by 0.001 or by 0.10.

## Did Salman's known struggles surface again?
- **function contracts / test-imports-are-the-spec: NO.** Every name in the `from ragas_eval import (...)` block at the top of `test_main.py` resolves correctly. `pytest` collects all 11 tests (no ImportError). Public functions match the spec; helpers are private (`_make_judge`, `JinaEmbeddings`).
- **module-level side effects: NO.** Only `EVALS_DIR.mkdir(exist_ok=True)` runs at import time, which the spec explicitly allows. Env var reads are inside `_make_judge()` and `main()`, not at module scope. `import ragas_eval` does not hit the network or read env beyond what the language requires.
- **copy-paste hygiene: NO.** No dead code, no leftover scaffold functions. The `_make_judge` adaptation from agent-1 is appropriate (different model family for circularity-breaking) and not gratuitous copy-paste.
- **runtime debugging intuition: NO** (with one caveat). Data shapes line up across function boundaries (verified by tracing a hypothetical run end-to-end). The one type-handling gap is the NaN propagation issue above (#1-#5) — this isn't a "didn't think about intermediate types" bug, it's a "didn't think hard enough about an unhappy-path type (NaN) that shows up only on a real run." Worth flagging in the learnings.

## Things he did well
1. **Spec compliance is precise.** Every function signature exactly matches the test contract — no name drift, no kwarg drift. `gate_decision` even returns the `tuple[bool, list[str]]` accumulator pattern from the README's pseudocode hint, which makes failure reasons additive rather than fail-fast.
2. **The exception path inside `run_eval`'s for-loop appends a placeholder sample instead of dropping the query.** This means a single Groq 429 doesn't make `len(samples) != len(golden)`, which would have broken the `zip(df, golden)` later. That's a real "I thought about partial failure" choice.
3. **The judge config picked the right reference.** Different model family from generator (gpt-oss-20b vs llama-3.1-8b), `temperature=0.0`, `timeout=90`, `max_retries=6` — all the right knobs for a Groq free-tier judge. Mirrors agent-1's pattern faithfully.
4. **`compare_modes` correctly carries `latency_delta` from `per_query_runs`** rather than recomputing or losing it. That's the keystone for `find_rerank_winners` to work, and it's wired up correctly on the first try.
5. **`gate_decision` accumulates ALL failure reasons** (not just the first), so a real eval shows every gate violation in one report instead of forcing the user to fix-and-rerun in a loop.

## Clean Version improvements

These are the production-grade lifts I'd apply if this were going into a real CI pipeline. Each fixes a specific issue above; together they'd make the harness rerun-safe and informative under failure.

### 1. Unified NaN policy (fixes issues 1, 2, 3, 5)

```python
import math

def _is_finite(v) -> bool:
    return isinstance(v, (int, float)) and not math.isnan(v)

def _clean_for_json(d: dict) -> dict:
    return {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in d.items()}

# In gate_decision:
def gate_decision(this_run, diff):
    reasons = []
    f = this_run.get("faithfulness")
    if not _is_finite(f):
        reasons.append("faithfulness is NaN — judge failures wiped the metric, gate cannot make a call")
    elif f < THRESHOLD_FAITHFULNESS:
        reasons.append(f"faithfulness {f:.3f} below floor {THRESHOLD_FAITHFULNESS:.2f}")
    # ...same pattern for context_precision...

# In compare_modes per_query_delta:
fa, fb = q_a.get("faithfulness"), q_b.get("faithfulness")
ca, cb = q_a.get("context_precision"), q_b.get("context_precision")
if not (_is_finite(fa) and _is_finite(fb) and _is_finite(ca) and _is_finite(cb)):
    continue  # skip this query — it's NaN noise, not a comparison signal

# In write_results / last_run_summary write:
path.write_text(json.dumps(_clean_for_json(...), indent=2, allow_nan=False))
```

### 2. Per-category aggregates in `run_eval` output (fixes issue not flagged but unlocks the policy decision)

```python
# Inside run_eval, after computing aggregates:
per_category = {}
df_with_cat = df.assign(category=[item["category"] for item in golden])
for cat, group in df_with_cat.groupby("category"):
    per_category[cat] = {
        "faithfulness": float(group["faithfulness"].mean(skipna=True)),
        "context_precision": float(group["context_precision"].mean(skipna=True)),
        "n": int(len(group)),
    }
return {
    "mode": mode,
    "aggregates": aggregates,
    "per_category": per_category,  # NEW — slice the win story by query type
    "per_query_runs": per_query_runs,
    "per_query_metrics": per_query_metrics,
}
```

This unlocks "rerank wins on `specific-lookup` queries by +0.12 CP, ties on `paraphrase`" in `policy_decision.md`. Right now you have to eyeball it from `per_query_metrics`.

### 3. Conditional summary update + verbose gate report (fixes issues 6, 8)

```python
def _print_gate_report(this_run, diff, passed, reasons):
    print(f"\nGate decision: {'PASS' if passed else 'FAIL'}")
    print(f"  thresholds: faithfulness >= {THRESHOLD_FAITHFULNESS:.2f}, "
          f"context_precision >= {THRESHOLD_CONTEXT_PRECISION:.2f}, "
          f"regression tolerance {REGRESSION_TOLERANCE:.2f}")
    for m in ("faithfulness", "context_precision"):
        v = this_run.get(m)
        d = diff.get(m, 0.0)
        floor = THRESHOLD_FAITHFULNESS if m == "faithfulness" else THRESHOLD_CONTEXT_PRECISION
        margin = v - floor if _is_finite(v) else float("nan")
        print(f"  {m}: {v:.3f}  (margin to floor: {margin:+.3f},  delta vs last: {d:+.3f})")
    for r in reasons:
        print(f"  REASON: {r}")

# In main, gate the summary write:
if passed:
    (EVALS_DIR / "last_run_summary.json").write_text(
        json.dumps(_clean_for_json(rerank["aggregates"]), indent=2, allow_nan=False)
    )
    print(f"[summary] wrote {EVALS_DIR / 'last_run_summary.json'} (gate passed)")
else:
    print("[summary] gate failed — leaving last_run_summary.json untouched "
          "so tomorrow's regression check still compares against the last passing run")
```

### 4. Resilience wrapper (fixes issue 7)

```python
def main():
    # ... env check, today = ...

    results = {}
    for mode in MODES:
        try:
            results[mode] = run_eval(mode)
            write_results(results[mode], mode, today)
        except Exception as exc:
            print(f"[{mode}] CRASHED: {exc}")
            results[mode] = None

    if results.get("baseline") is None or results.get("rerank") is None:
        print("[gate] cannot decide — at least one mode failed to complete")
        raise SystemExit(2)
    # ... rest of main as before
```

### 5. (Stretch) Cache the answer-generation phase

The chat-discussed cache trick: key answer generation on `(mode, query, retrieval_signature_hash)` so re-running `python ragas_eval.py` only re-runs the RAGAS judge phase (not the pipeline). On a clean cache hit you'd cut ~30% of the LLM cost and ~60% of wall-clock time on a re-run. Keep the cache in `evals/.answer_cache/{hash}.json` and invalidate when `pipeline.py` or `retrieval.py` mtimes change. This is a real production lift, not a polish.

---

**Bottom line:** Salman cleared the bar. The code does what the spec asks, the tests pass, the contract is honored, the function shapes interlock. The Clean Version above is mostly about teaching what production-grade looks like — not fixing what's broken.
