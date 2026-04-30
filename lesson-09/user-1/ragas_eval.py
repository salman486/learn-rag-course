"""Lesson 9 user-1 — regression-gated RAGAS eval for the support-ticket RAG.

Implements the harness spec from test_main.py:

    load_golden_set()                                        -> list[dict]
    run_eval(mode: str)                                      -> dict
    compare_modes(a, b)                                      -> dict
    find_rerank_winners(comparison, latency_threshold_s=2.0) -> list[dict]
    write_results(results, mode, date)                       -> Path
    diff_against_last_run(this_run)                          -> dict
    gate_decision(this_run, diff)                            -> tuple[bool, list[str]]

The CLI runs both modes (baseline + rerank), compares, gates, and updates
evals/last_run_summary.json.

# ============================================================================
# Clean Version notes — what changed vs My Solution (preserved at file bottom)
# ============================================================================
# 1. Unified NaN policy. NaN is now treated as a missing measurement everywhere
#    instead of silently passing comparisons. `_is_finite` guards every numeric
#    check; `_clean_for_json` coerces NaN -> None before any JSON write.
#    Fixes: gate_decision could PASS when faithfulness was NaN; compare_modes'
#    `(v or 0)` did NOT actually neutralize NaN (NaN is truthy); JSON files
#    writing "nan" as a literal string would crash diff_against_last_run on
#    the next run.
# 2. last_run_summary.json is gated on PASS. A failed gate today no longer
#    becomes tomorrow's baseline (which would let regressions trivially clear
#    the relative tolerance check against an already-regressed baseline).
# 3. Mid-run resilience. Each run_eval() is wrapped in try/except so a crash
#    on one mode still produces a comparison + summary update from the other.
# 4. Verbose gate report. Prints margin to floor + delta vs last for every
#    metric, so a future reader can tell whether the gate cleared by 0.001
#    or by 0.10. Threshold values are echoed too.
# 5. Per-category aggregates in run_eval output. Adds `per_category` to the
#    return dict, sliced by the golden-set `category` field. Unlocks the
#    policy_decision.md "rerank wins on cross-cutting, ties on lookup" story.
# ============================================================================
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

from langchain_core.embeddings import Embeddings
from langchain_openai import ChatOpenAI
from ragas import EvaluationDataset, evaluate
from ragas.dataset_schema import SingleTurnSample
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import context_precision, faithfulness

from pipeline import (
    MODES,
    REGRESSION_TOLERANCE,
    THRESHOLD_CONTEXT_PRECISION,
    THRESHOLD_FAITHFULNESS,
    run_pipeline,
)
from retrieval import _jina_embed

HERE = Path(__file__).parent
GOLDEN_PATH = HERE / "data" / "support_golden_set.json"
EVALS_DIR = HERE / "evals"
EVALS_DIR.mkdir(exist_ok=True)


# ----------------------------------------------------------------------------
# NaN policy helpers (Clean Version improvement #1)
# ----------------------------------------------------------------------------

def _is_finite(v) -> bool:
    """True only for real numeric values — rejects None and NaN."""
    return isinstance(v, (int, float)) and not math.isnan(v)


def _clean_for_json(d: dict) -> dict:
    """Coerce NaN floats to None so json.dumps(allow_nan=False) doesn't crash."""
    return {
        k: (None if isinstance(v, float) and math.isnan(v) else v)
        for k, v in d.items()
    }


class JinaEmbeddings(Embeddings):
    """Bridge Jina v3 to RAGAS via the langchain Embeddings interface."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return _jina_embed(texts, task="retrieval.passage")

    def embed_query(self, text: str) -> list[float]:
        return _jina_embed([text], task="retrieval.query")[0]


def _make_judge():
    """Different family from generator (Llama 8B) → breaks same-family circularity."""
    judge_llm = ChatOpenAI(
        model="openai/gpt-oss-20b",
        api_key=os.environ["GROQ_API_KEY"],
        base_url="https://api.groq.com/openai/v1",
        temperature=0.0,
        timeout=90,
        max_retries=6,
    )
    return LangchainLLMWrapper(judge_llm), LangchainEmbeddingsWrapper(JinaEmbeddings())


def load_golden_set() -> list[dict]:
    return json.loads(GOLDEN_PATH.read_text())


def run_eval(mode: str) -> dict:
    golden = load_golden_set()
    judge_llm, judge_emb = _make_judge()

    samples: list[SingleTurnSample] = []
    per_query_runs: list[dict] = []
    n = len(golden)
    print(f"\n[{mode}] running pipeline + answer gen for {n} queries...")
    t_start = time.perf_counter()

    for i, item in enumerate(golden, start=1):
        q = item["question"]
        ref = item["reference_answer"]
        try:
            r = run_pipeline(q, mode, top_k=5)
            samples.append(SingleTurnSample(
                user_input=q,
                response=r.answer,
                retrieved_contexts=r.contexts,
                reference=ref,
            ))
            per_query_runs.append({
                "id": item["id"],
                "question": q,
                "category": item.get("category"),
                "reference": ref,
                "retrieved_chunk_ids": r.chunk_ids,
                "answer": r.answer,
                "retrieval_latency_s": r.latency_s,
            })
            print(f"  [{i:02d}/{n}] {item['id']} done — {r.latency_s * 1000:.0f} ms retrieval")
            time.sleep(0.4)
        except Exception as exc:
            print(f"  [{i:02d}/{n}] {item['id']} FAILED: {exc}")
            samples.append(SingleTurnSample(
                user_input=q, response="(pipeline error)",
                retrieved_contexts=[], reference=ref,
            ))
            per_query_runs.append({
                "id": item["id"], "question": q, "category": item.get("category"),
                "reference": ref, "retrieved_chunk_ids": [],
                "answer": "(pipeline error)", "retrieval_latency_s": 0.0,
                "error": str(exc),
            })

    print(f"[{mode}] pipeline phase: {time.perf_counter() - t_start:.1f}s "
          f"({(time.perf_counter() - t_start)/n:.1f}s/query)")

    print(f"  [ragas] judging {len(samples)} samples on 2 metrics...")
    t0 = time.perf_counter()
    result = evaluate(
        dataset=EvaluationDataset(samples=samples),
        metrics=[faithfulness, context_precision],
        llm=judge_llm,
        embeddings=judge_emb,
        show_progress=True,
    )
    print(f"  [ragas] done in {time.perf_counter() - t0:.1f}s")

    df = result.to_pandas()
    aggregates = {}
    for m in ("faithfulness", "context_precision"):
        if m in df.columns:
            aggregates[m] = float(df[m].mean(skipna=True))
        else:
            aggregates[m] = float("nan")

    per_query_metrics = []
    for row, item in zip(df.to_dict(orient="records"), golden):
        per_query_metrics.append({
            "id": item["id"],
            "category": item.get("category"),
            "faithfulness": row.get("faithfulness"),
            "context_precision": row.get("context_precision"),
        })

    # Per-category aggregates (Clean Version improvement #5).
    per_category: dict[str, dict] = {}
    for item, row in zip(golden, df.to_dict(orient="records")):
        cat = item.get("category", "uncategorized")
        bucket = per_category.setdefault(cat, {"f_vals": [], "cp_vals": []})
        if _is_finite(row.get("faithfulness")):
            bucket["f_vals"].append(row["faithfulness"])
        if _is_finite(row.get("context_precision")):
            bucket["cp_vals"].append(row["context_precision"])
    per_category_summary: dict[str, dict] = {}
    for cat, b in per_category.items():
        per_category_summary[cat] = {
            "n": len(b["f_vals"]) + (0 if b["f_vals"] else 0),
            "faithfulness": (sum(b["f_vals"]) / len(b["f_vals"])) if b["f_vals"] else float("nan"),
            "context_precision": (sum(b["cp_vals"]) / len(b["cp_vals"])) if b["cp_vals"] else float("nan"),
        }

    return {
        "mode": mode,
        "aggregates": aggregates,
        "per_category": per_category_summary,
        "per_query_runs": per_query_runs,
        "per_query_metrics": per_query_metrics,
    }


def compare_modes(a: dict, b: dict) -> dict:
    delta = {
        m: b["aggregates"][m] - a["aggregates"][m]
        for m in b["aggregates"]
        if m in a["aggregates"]
    }

    a_metrics = {q["id"]: q for q in a.get("per_query_metrics", [])}
    a_runs = {q["id"]: q for q in a.get("per_query_runs", [])}
    b_runs = {q["id"]: q for q in b.get("per_query_runs", [])}

    per_query_delta = []
    for q_b in b.get("per_query_metrics", []):
        qid = q_b["id"]
        q_a = a_metrics.get(qid)
        if q_a is None:
            continue

        # Clean Version: skip queries where any metric is NaN/None on either side
        # — a NaN delta is noise, not signal, and dragging it through breaks gates.
        fa, fb = q_a.get("faithfulness"), q_b.get("faithfulness")
        ca, cb = q_a.get("context_precision"), q_b.get("context_precision")
        if not (_is_finite(fa) and _is_finite(fb) and _is_finite(ca) and _is_finite(cb)):
            continue

        a_lat = a_runs.get(qid, {}).get("retrieval_latency_s", 0)
        b_lat = b_runs.get(qid, {}).get("retrieval_latency_s", 0)
        per_query_delta.append({
            "id": qid,
            "faithfulness_delta": fb - fa,
            "context_precision_delta": cb - ca,
            "latency_delta": b_lat - a_lat,
        })

    return {"delta": delta, "per_query_delta": per_query_delta}


def find_rerank_winners(comparison: dict, latency_threshold_s: float = 2.0) -> list[dict]:
    return [
        q for q in comparison.get("per_query_delta", [])
        if q.get("context_precision_delta", 0) > 0
        and q.get("latency_delta", 0) > latency_threshold_s
    ]


def write_results(results: dict, mode: str, date: str) -> Path:
    path = EVALS_DIR / f"{date}_{mode}.json"
    # Clean Version: clean NaN -> None before serialization so the file stays
    # parseable on later runs. Leave non-aggregate fields as-is via default=str.
    serializable = dict(results)
    if "aggregates" in serializable:
        serializable["aggregates"] = _clean_for_json(serializable["aggregates"])
    path.write_text(json.dumps(serializable, indent=2, default=str))
    return path


def diff_against_last_run(this_run: dict) -> dict:
    summary_path = EVALS_DIR / "last_run_summary.json"
    if not summary_path.exists():
        return {}
    try:
        last = json.loads(summary_path.read_text())
    except json.JSONDecodeError as exc:
        print(f"[warn] last_run_summary.json malformed ({exc}); treating as no prior run")
        return {}
    # Clean Version: only diff metrics where BOTH sides are finite numbers.
    # Skips any old metric that's None/NaN/string in either run.
    return {
        m: this_run[m] - last[m]
        for m in this_run
        if m in last and _is_finite(this_run[m]) and _is_finite(last[m])
    }


def gate_decision(this_run: dict, diff: dict) -> tuple[bool, list[str]]:
    reasons: list[str] = []

    f = this_run.get("faithfulness")
    if not _is_finite(f):
        reasons.append("faithfulness is NaN/missing — judge failures likely; gate cannot make a call")
    elif f < THRESHOLD_FAITHFULNESS:
        reasons.append(f"faithfulness {f:.3f} below floor {THRESHOLD_FAITHFULNESS:.2f}")

    cp = this_run.get("context_precision")
    if not _is_finite(cp):
        reasons.append("context_precision is NaN/missing — judge failures likely; gate cannot make a call")
    elif cp < THRESHOLD_CONTEXT_PRECISION:
        reasons.append(f"context_precision {cp:.3f} below floor {THRESHOLD_CONTEXT_PRECISION:.2f}")

    for metric, delta in diff.items():
        if delta < -REGRESSION_TOLERANCE:
            reasons.append(
                f"{metric} regressed by {-delta:.3f} (tolerance {REGRESSION_TOLERANCE:.2f})"
            )

    return (len(reasons) == 0, reasons)


def _print_gate_report(this_run: dict, diff: dict, passed: bool, reasons: list[str]) -> None:
    """Verbose gate report — show margin to floor + delta vs last for every metric."""
    print(f"\nGate decision: {'PASS' if passed else 'FAIL'}")
    print(f"  thresholds: faithfulness >= {THRESHOLD_FAITHFULNESS:.2f}, "
          f"context_precision >= {THRESHOLD_CONTEXT_PRECISION:.2f}, "
          f"regression tolerance {REGRESSION_TOLERANCE:.2f}")
    floors = {
        "faithfulness": THRESHOLD_FAITHFULNESS,
        "context_precision": THRESHOLD_CONTEXT_PRECISION,
    }
    for m, floor in floors.items():
        v = this_run.get(m)
        d = diff.get(m, 0.0)
        if _is_finite(v):
            margin = v - floor
            print(f"  {m}: {v:.3f}  (margin to floor: {margin:+.3f}, delta vs last: {d:+.3f})")
        else:
            print(f"  {m}: NaN — measurement missing")
    for r in reasons:
        print(f"  REASON: {r}")


def main():
    if not os.environ.get("GROQ_API_KEY") or not os.environ.get("JINA_API_KEY"):
        raise SystemExit("ERROR: GROQ_API_KEY and JINA_API_KEY must be set")

    from datetime import date as _date
    today = _date.today().isoformat()

    # Clean Version: per-mode try/except so a crash on rerank still produces
    # a comparison + summary update from baseline (and vice versa).
    results: dict = {}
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

    baseline = results["baseline"]
    rerank = results["rerank"]

    comparison = compare_modes(baseline, rerank)
    winners = find_rerank_winners(comparison, latency_threshold_s=2.0)
    diff = diff_against_last_run(rerank["aggregates"])
    passed, reasons = gate_decision(rerank["aggregates"], diff)

    print("\n" + "=" * 90)
    print(f"{'metric':30s} {'baseline':>12s} {'rerank':>12s} {'delta':>12s}")
    print("-" * 90)
    for m in ("faithfulness", "context_precision"):
        a = baseline["aggregates"].get(m, float("nan"))
        b = rerank["aggregates"].get(m, float("nan"))
        d = comparison["delta"].get(m, float("nan"))
        print(f"{m:30s} {a:>12.3f} {b:>12.3f} {d:>+12.3f}")
    print("=" * 90)

    print("\nA/B WINNERS — rerank lifts context_precision AND adds >2s latency:")
    if not winners:
        print("  (none — rerank doesn't earn its latency tax on any query in this run)")
    for w in winners:
        print(f"  {w['id']}: +CP={w['context_precision_delta']:+.3f}, "
              f"+latency={w['latency_delta']:+.2f}s")

    _print_gate_report(rerank["aggregates"], diff, passed, reasons)

    # Clean Version improvement #2: only update last_run_summary.json on PASS.
    # A failing run cannot become tomorrow's baseline.
    summary_path = EVALS_DIR / "last_run_summary.json"
    if passed:
        summary_path.write_text(json.dumps(_clean_for_json(rerank["aggregates"]), indent=2))
        print(f"\n[summary] wrote {summary_path} (gate passed)")
    else:
        print(f"\n[summary] gate failed — leaving {summary_path.name} untouched "
              "so tomorrow's regression check still compares against the last passing run")


if __name__ == "__main__":
    main()


# ============================================================================
# === My Solution (preserved for reference) ===
# ============================================================================
# The code below was the original implementation before the verify-agent review.
# Improvements applied above are commented inline. Keeping this here as a
# learning artifact — comparing the two side-by-side shows what production
# hardening looks like for an eval harness.
#
# def run_eval(mode: str) -> dict:
#     # ...same body up to the aggregates loop...
#     aggregates = {}
#     for m in ("faithfulness", "context_precision"):
#         if m in df.columns:
#             aggregates[m] = float(df[m].mean(skipna=True))
#         else:
#             aggregates[m] = float("nan")
#     # NO per_category slicing — production policy decision had to eyeball
#     # per-query metrics to slice by category.
#     return {
#         "mode": mode,
#         "aggregates": aggregates,
#         "per_query_runs": per_query_runs,
#         "per_query_metrics": per_query_metrics,
#     }
#
# def compare_modes(a: dict, b: dict) -> dict:
#     # ... per_query_delta loop ...
#     per_query_delta.append({
#         "id": qid,
#         # BUG: (v or 0) does NOT neutralize NaN — NaN is truthy in Python.
#         # So per_query_delta could carry NaN deltas into find_rerank_winners.
#         "faithfulness_delta": (q_b.get("faithfulness") or 0) - (q_a.get("faithfulness") or 0),
#         "context_precision_delta": (q_b.get("context_precision") or 0) - (q_a.get("context_precision") or 0),
#         "latency_delta": b_lat - a_lat,
#     })
#
# def write_results(results: dict, mode: str, date: str) -> Path:
#     # No NaN coercion → pandas NaN serialized as "nan" string → next
#     # diff_against_last_run could see strings in the JSON and crash.
#     path.write_text(json.dumps(results, indent=2, default=str))
#     return path
#
# def diff_against_last_run(this_run: dict) -> dict:
#     # ...
#     # Subtracts unconditionally; KeyError if last had different metrics;
#     # would propagate NaN if last has any.
#     return {m: this_run[m] - last[m] for m in this_run if m in last}
#
# def gate_decision(this_run: dict, diff: dict) -> tuple[bool, list[str]]:
#     # BUG: NaN passes silently. (NaN < 0.85) is False, so a broken eval
#     # could PASS the gate.
#     f = this_run.get("faithfulness")
#     if f is not None and f < THRESHOLD_FAITHFULNESS:
#         reasons.append(...)
#     # ... same for context_precision ...
#     return (len(reasons) == 0, reasons)
#
# def main():
#     # No try/except — a crash in rerank loses 3+ minutes of baseline judging.
#     baseline = run_eval("baseline")
#     rerank = run_eval("rerank")
#     # ... gate ...
#     # BUG: writes last_run_summary.json unconditionally, even on FAIL.
#     # Tomorrow's regression check compares against today's regressed baseline,
#     # which trivially passes — defeats the relative tolerance gate.
#     (EVALS_DIR / "last_run_summary.json").write_text(json.dumps(rerank["aggregates"], indent=2))
# ============================================================================
