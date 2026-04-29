"""CI regression gate — golden re-run, JSONL trend, deploy block on regression.

The gate is a bouncer at a club door. Two checks happen at the door:

1. Absolute floor — your score has to be above the bar at all (e.g. faithfulness >= 0.85).
   Even if you're better than yesterday, if you're under the floor, you don't ship.
2. Regression tolerance — even if you're above the floor, if today's score dropped
   more than 2 points from the last passing run, you don't ship.

Both checks together. Either alone is a footgun: floor-only lets you slow-bleed
quality (each release is barely above the bar, never below); regression-only lets
you ship a permanently bad pipeline as long as it doesn't get WORSE.

The faithfulness metric in production is RAGAS (lesson 9). Here we use a cheap
claim-overlap heuristic so the gate logic is the teaching point — no Groq tokens
burned during demos.
"""

from __future__ import annotations

import datetime as _dt
import json
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable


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
    per_query: list[dict]


def _content_tokens(text: str) -> set[str]:
    return {t for t in _WORD_RE.findall(text.lower()) if t not in _STOPWORDS and len(t) > 1}


def claim_overlap(answer: str, contexts: list[str]) -> float:
    """Fraction of answer's content tokens that appear in retrieved contexts.

    Production replaces this with RAGAS faithfulness from lesson 9. We keep it
    self-contained so the demo runs without burning Groq tokens.
    """
    answer_tokens = _content_tokens(answer)
    if not answer_tokens:
        return 1.0  # empty/abstain answer can't hallucinate
    context_tokens: set[str] = set()
    for ctx in contexts:
        context_tokens |= _content_tokens(ctx)
    if not context_tokens:
        return 0.0
    overlap = answer_tokens & context_tokens
    return len(overlap) / len(answer_tokens)


def _previous_pass(evals_dir: Path) -> dict | None:
    """Find the most recent eval file with passed=True."""
    if not evals_dir.exists():
        return None
    files = sorted(evals_dir.glob("*.json"), reverse=True)
    for f in files:
        try:
            data = json.loads(f.read_text())
        except Exception:
            continue
        if data.get("passed") is True:
            return data
    return None


def _today_path(evals_dir: Path) -> Path:
    today = _dt.date.today().isoformat()
    return evals_dir / f"{today}.json"


def run_gate(
    golden_path: str,
    evals_dir: str,
    pipeline_run_fn: Callable[[str], dict] | None = None,
    faithfulness_floor: float = 0.85,
    regression_tolerance: float = 0.02,
) -> GateResult:
    """Run the golden set, score, write trend file, decide pass/fail."""
    evals_dir_p = Path(evals_dir)
    evals_dir_p.mkdir(parents=True, exist_ok=True)

    golden = json.loads(Path(golden_path).read_text())

    if pipeline_run_fn is None:
        # default: real lesson-09 pipeline via the slim wrapper
        from pipeline import run as default_run
        pipeline_run_fn = lambda q: default_run(q, "baseline")  # noqa: E731

    per_query = []
    scores = []
    for entry in golden:
        q = entry["query"]
        out = pipeline_run_fn(q)
        score = claim_overlap(out["answer"], out["contexts"])
        per_query.append({
            "id": entry["id"],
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
    }
    _today_path(evals_dir_p).write_text(json.dumps(record, indent=2))

    result = GateResult(
        passed=passed,
        aggregate=aggregate,
        delta_vs_last_pass=delta,
        floor=faithfulness_floor,
        tolerance=regression_tolerance,
        last_pass_aggregate=last_agg,
        reason=reason,
        per_query=per_query,
    )
    return result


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
        "floor": 0.85,
        "tolerance": 0.02,
        "per_query": [],
        "reason": "synthetic",
    }, indent=2))
    return p


# As a convenience, allow `python ci_eval.py` to dump the result as JSON.
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--golden", default=str(Path(__file__).parent / "data" / "golden_set_5.json"))
    parser.add_argument("--evals-dir", default=str(Path(__file__).parent / "evals"))
    parser.add_argument("--floor", type=float, default=0.85)
    parser.add_argument("--tolerance", type=float, default=0.02)
    args = parser.parse_args()

    res = run_gate(
        golden_path=args.golden,
        evals_dir=args.evals_dir,
        faithfulness_floor=args.floor,
        regression_tolerance=args.tolerance,
    )
    print(json.dumps(asdict(res), indent=2))
    raise SystemExit(0 if res.passed else 1)
