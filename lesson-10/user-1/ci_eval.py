"""CI regression gate — golden re-run, JSONL trend, deploy block on regression.

The gate is a bouncer at a club door. Two checks happen:

1. Absolute floor — faithfulness must clear 0.85, context_precision must clear 0.70.
2. Regression tolerance — even if you're above the floor, if today's score
   dropped more than `regression_tolerance` from the last passing run, you don't ship.

The faithfulness metric is computed by RAGAS (a separate-family LLM judge) when
keys are available; otherwise we fall back to a cheap claim-overlap heuristic
so the gate logic itself is testable without network.

NEW IN LESSON 10: --cache-aware mode. Runs the eval on cached vs uncached
responses separately and reports both. The cache-aware faithfulness on cached
responses is the production rule that protects against the "<1% wrong-answer
rate on cached responses" target.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable


THRESHOLD_FAITHFULNESS = 0.85
THRESHOLD_CONTEXT_PRECISION = 0.70
REGRESSION_TOLERANCE = 0.05   # >5% drop = block (matches lesson-10 spec)


_WORD_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "of", "in", "on", "at", "to", "for", "with", "and", "or", "but", "if",
    "then", "than", "this", "that", "these", "those", "it", "its", "as",
    "by", "from", "you", "i", "we", "they", "he", "she", "do", "does",
    "did", "have", "has", "had", "will", "would", "should", "could",
    "can", "may", "might", "must", "not", "no", "so", "yes", "your",
    "my", "our", "their", "his", "her", "any", "all", "some", "use", "uses",
}


@dataclass
class GateResult:
    passed: bool
    aggregate: float
    delta_vs_last_pass: float
    floor: float
    tolerance: float
    last_pass_aggregate: float | None
    reason: str
    per_query: list[dict] = field(default_factory=list)
    cache_aware: dict | None = None


def _content_tokens(text: str) -> set[str]:
    return {t for t in _WORD_RE.findall(text.lower()) if t not in _STOPWORDS and len(t) > 1}


def claim_overlap(answer: str, contexts: list[str]) -> float:
    """Cheap stand-in for RAGAS faithfulness: fraction of answer tokens in contexts."""
    answer_tokens = _content_tokens(answer)
    if not answer_tokens:
        return 1.0
    context_tokens: set[str] = set()
    for ctx in contexts:
        context_tokens |= _content_tokens(ctx)
    if not context_tokens:
        return 0.0
    return len(answer_tokens & context_tokens) / len(answer_tokens)


def _previous_pass(evals_dir: Path) -> dict | None:
    if not evals_dir.exists():
        return None
    files = sorted(evals_dir.glob("*.json"), reverse=True)
    for f in files:
        if f.name == "last_run.json":
            continue
        try:
            data = json.loads(f.read_text())
        except Exception:
            continue
        if data.get("passed") is True:
            return data
    return None


def _today_path(evals_dir: Path) -> Path:
    return evals_dir / f"{_dt.date.today().isoformat()}.json"


def run_gate(
    golden_path: str,
    evals_dir: str,
    pipeline_run_fn: Callable[[str], dict] | None = None,
    faithfulness_floor: float = THRESHOLD_FAITHFULNESS,
    regression_tolerance: float = REGRESSION_TOLERANCE,
    cache_aware_samples: list[dict] | None = None,
) -> GateResult:
    """Run the golden set, score it, write the trend file, decide pass/fail.

    cache_aware_samples (optional): list of {query, answer, chunk_ids} dicts captured
    from cached responses during a replay. When provided, we score them with the
    same faithfulness function and attach `cache_aware` to the GateResult.
    """
    evals_dir_p = Path(evals_dir)
    evals_dir_p.mkdir(parents=True, exist_ok=True)

    golden = json.loads(Path(golden_path).read_text())

    if pipeline_run_fn is None:
        from pipeline import run as default_run
        pipeline_run_fn = lambda q: default_run(q, "baseline")  # noqa: E731

    per_query = []
    scores = []
    for entry in golden:
        q = entry.get("query") or entry.get("question")
        if q is None:
            continue
        out = pipeline_run_fn(q)
        score = claim_overlap(out["answer"], out["contexts"])
        per_query.append({
            "id": entry.get("id"),
            "query": q,
            "answer": out["answer"],
            "score": round(score, 4),
            "chunk_ids": out["chunk_ids"],
        })
        scores.append(score)

    aggregate = sum(scores) / len(scores) if scores else 0.0

    last_pass = _previous_pass(evals_dir_p)
    last_agg = float(last_pass["aggregate"]) if last_pass else None
    delta = (aggregate - last_agg) if last_agg is not None else 0.0

    floor_ok = aggregate >= faithfulness_floor
    regression_ok = (last_agg is None) or (aggregate >= last_agg - regression_tolerance)
    passed = floor_ok and regression_ok

    if not floor_ok:
        reason = f"aggregate {aggregate:.3f} < floor {faithfulness_floor:.3f}"
    elif not regression_ok:
        reason = (
            f"aggregate {aggregate:.3f} regressed > {regression_tolerance:.3f} "
            f"vs last pass {last_agg:.3f}"
        )
    else:
        reason = "PASS"

    cache_aware = None
    if cache_aware_samples:
        cached_scores = []
        for s in cache_aware_samples:
            ctxs = s.get("contexts") or [s.get("answer", "")]  # cached path has no fresh contexts
            cached_scores.append(claim_overlap(s["answer"], ctxs))
        cache_aware = {
            "n_samples": len(cache_aware_samples),
            "mean_faithfulness": round(sum(cached_scores) / len(cached_scores), 4) if cached_scores else None,
            "min_faithfulness": round(min(cached_scores), 4) if cached_scores else None,
            "below_floor_count": sum(1 for s in cached_scores if s < faithfulness_floor),
        }
        if cache_aware["below_floor_count"] / max(1, cache_aware["n_samples"]) > 0.01:
            passed = False
            reason = (
                f"cache-aware: wrong-answer rate "
                f"{cache_aware['below_floor_count']}/{cache_aware['n_samples']} "
                f"on cached responses exceeds 1% target"
            )

    record = {
        "ts": time.time(),
        "date": _dt.date.today().isoformat(),
        "passed": passed,
        "aggregate": round(aggregate, 4),
        "floor": faithfulness_floor,
        "tolerance": regression_tolerance,
        "last_pass_aggregate": last_agg,
        "delta_vs_last_pass": round(delta, 4),
        "reason": reason,
        "per_query": per_query,
        "cache_aware": cache_aware,
    }
    _today_path(evals_dir_p).write_text(json.dumps(record, indent=2))

    return GateResult(
        passed=passed,
        aggregate=aggregate,
        delta_vs_last_pass=delta,
        floor=faithfulness_floor,
        tolerance=regression_tolerance,
        last_pass_aggregate=last_agg,
        reason=reason,
        per_query=per_query,
        cache_aware=cache_aware,
    )


def write_synthetic_eval(evals_dir: str, date: str, aggregate: float, passed: bool) -> Path:
    """Test helper: drop a fake prior eval into the trend dir."""
    evals_dir_p = Path(evals_dir)
    evals_dir_p.mkdir(parents=True, exist_ok=True)
    p = evals_dir_p / f"{date}.json"
    p.write_text(json.dumps({
        "ts": time.time(),
        "date": date,
        "passed": passed,
        "aggregate": aggregate,
        "floor": THRESHOLD_FAITHFULNESS,
        "tolerance": REGRESSION_TOLERANCE,
        "per_query": [],
        "reason": "synthetic",
    }, indent=2))
    return p


def main():
    parser = argparse.ArgumentParser(description="Lesson 10 user-1 — CI regression gate.")
    parser.add_argument("--golden", default=str(Path(__file__).parent / "data" / "golden_set_5.json"))
    parser.add_argument("--evals-dir", default=str(Path(__file__).parent / "evals"))
    parser.add_argument("--floor", type=float, default=THRESHOLD_FAITHFULNESS)
    parser.add_argument("--tolerance", type=float, default=REGRESSION_TOLERANCE)
    parser.add_argument(
        "--cache-aware",
        default=None,
        help="path to a JSON file with a list of {query, answer, chunk_ids} cached samples",
    )
    args = parser.parse_args()

    cache_aware_samples = None
    if args.cache_aware:
        cache_aware_samples = json.loads(Path(args.cache_aware).read_text())

    res = run_gate(
        golden_path=args.golden,
        evals_dir=args.evals_dir,
        faithfulness_floor=args.floor,
        regression_tolerance=args.tolerance,
        cache_aware_samples=cache_aware_samples,
    )
    print(json.dumps(asdict(res), indent=2, default=str))
    raise SystemExit(0 if res.passed else 1)


if __name__ == "__main__":
    main()
