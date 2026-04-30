"""Spec for the lesson 9 user-1 eval harness.

The import block below IS the contract. Every name must exist in `ragas_eval`
before you write any logic — stub each one with `raise NotImplementedError`
first, then fill in.

These tests pin BEHAVIOR, not internals. They check that:
  - the golden set has the shape downstream code depends on
  - run_eval returns a dict with the keys the CLI + the diff need
  - compare_modes produces per-metric deltas
  - find_rerank_winners surfaces high-latency wins
  - gate_decision honors BOTH absolute thresholds and relative regression
"""

from __future__ import annotations

import pytest

from pipeline import (
    MODES,
    REGRESSION_TOLERANCE,
    THRESHOLD_CONTEXT_PRECISION,
    THRESHOLD_FAITHFULNESS,
)
from ragas_eval import (
    compare_modes,
    diff_against_last_run,
    find_rerank_winners,
    gate_decision,
    load_golden_set,
    run_eval,
    write_results,
)


REQUIRED_GOLDEN_KEYS = {"id", "question", "reference_answer", "relevant_doc", "category"}


# ---------------------------------------------------------------------------
# Golden set
# ---------------------------------------------------------------------------

def test_load_golden_set_returns_30_items_with_required_keys():
    items = load_golden_set()
    assert isinstance(items, list)
    assert len(items) == 30, f"expected 30 golden queries, got {len(items)}"
    for item in items:
        missing = REQUIRED_GOLDEN_KEYS - set(item.keys())
        assert not missing, f"item {item.get('id')} missing keys: {missing}"


def test_load_golden_set_ids_are_unique():
    items = load_golden_set()
    ids = [item["id"] for item in items]
    assert len(ids) == len(set(ids)), "golden set has duplicate ids"


# ---------------------------------------------------------------------------
# Per-mode eval
# ---------------------------------------------------------------------------

def test_run_eval_returns_expected_shape():
    """`run_eval(mode)` should return a dict with the keys downstream needs.

    NOTE: this test will hit Groq + Jina. Skip it locally if you have not
    implemented run_eval yet — the import-level NotImplementedError will fire.
    """
    result = run_eval("baseline")
    assert isinstance(result, dict)
    for key in ("aggregates", "per_query_runs", "per_query_metrics"):
        assert key in result, f"run_eval result missing key: {key}"
    # aggregates must include the two metrics we gate on
    for metric in ("faithfulness", "context_precision"):
        assert metric in result["aggregates"], f"aggregates missing {metric}"


# ---------------------------------------------------------------------------
# A/B comparison
# ---------------------------------------------------------------------------

def test_compare_modes_returns_per_metric_deltas():
    a = {
        "mode": "baseline",
        "aggregates": {"faithfulness": 0.80, "context_precision": 0.65},
        "per_query_runs": [{"id": "q01", "retrieval_latency_s": 0.4}],
        "per_query_metrics": [{"id": "q01", "faithfulness": 0.8, "context_precision": 0.6}],
    }
    b = {
        "mode": "rerank",
        "aggregates": {"faithfulness": 0.86, "context_precision": 0.74},
        "per_query_runs": [{"id": "q01", "retrieval_latency_s": 3.1}],
        "per_query_metrics": [{"id": "q01", "faithfulness": 0.9, "context_precision": 0.85}],
    }
    cmp = compare_modes(a, b)
    assert "delta" in cmp, "compare_modes must include a 'delta' field"
    assert pytest.approx(cmp["delta"]["faithfulness"], abs=1e-6) == 0.06
    assert pytest.approx(cmp["delta"]["context_precision"], abs=1e-6) == 0.09


def test_find_rerank_winners_flags_high_latency_wins():
    # Synthetic comparison where rerank wins on context_precision and pays >2s.
    a = {
        "mode": "baseline",
        "aggregates": {"faithfulness": 0.85, "context_precision": 0.65},
        "per_query_runs": [
            {"id": "q01", "retrieval_latency_s": 0.4},
            {"id": "q02", "retrieval_latency_s": 0.5},
        ],
        "per_query_metrics": [
            {"id": "q01", "faithfulness": 0.85, "context_precision": 0.50},
            {"id": "q02", "faithfulness": 0.85, "context_precision": 0.80},
        ],
    }
    b = {
        "mode": "rerank",
        "aggregates": {"faithfulness": 0.87, "context_precision": 0.78},
        "per_query_runs": [
            {"id": "q01", "retrieval_latency_s": 3.5},  # +3.1s — above threshold
            {"id": "q02", "retrieval_latency_s": 1.5},  # +1.0s — below threshold
        ],
        "per_query_metrics": [
            {"id": "q01", "faithfulness": 0.85, "context_precision": 0.95},  # CP wins
            {"id": "q02", "faithfulness": 0.85, "context_precision": 0.78},
        ],
    }
    cmp = compare_modes(a, b)
    winners = find_rerank_winners(cmp, latency_threshold_s=2.0)
    assert isinstance(winners, list)
    assert len(winners) >= 1, "expected at least one rerank-wins-but-pays-latency query"
    flagged = winners[0]
    assert flagged["latency_delta"] > 2.0
    assert flagged["context_precision_delta"] > 0


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def test_write_results_creates_file_in_evals_dir(tmp_path, monkeypatch):
    fake_results = {
        "mode": "baseline",
        "aggregates": {"faithfulness": 0.86, "context_precision": 0.72},
        "per_query_runs": [],
        "per_query_metrics": [],
    }
    # write_results should put the file under the module-level EVALS_DIR.
    out = write_results(fake_results, mode="baseline", date="2026-04-27")
    assert isinstance(out, type(tmp_path)) or hasattr(out, "exists"), \
        "write_results should return a pathlib.Path"
    assert out.exists(), "write_results must actually write the file"


# ---------------------------------------------------------------------------
# Gate logic
# ---------------------------------------------------------------------------

def test_gate_decision_fails_when_below_absolute_floor():
    this_run = {"faithfulness": 0.84, "context_precision": 0.72}  # faithfulness < 0.85
    passed, reasons = gate_decision(this_run, diff={})
    assert passed is False
    assert any("faithfulness" in r for r in reasons), \
        f"expected a faithfulness reason, got: {reasons}"


def test_gate_decision_fails_when_metric_regressed_beyond_tolerance():
    this_run = {"faithfulness": 0.86, "context_precision": 0.71}
    diff = {"faithfulness": -0.03, "context_precision": -0.01}
    passed, reasons = gate_decision(this_run, diff=diff)
    assert passed is False
    # The faithfulness regression (-0.03) is beyond REGRESSION_TOLERANCE (0.02)
    assert any("faithfulness" in r and ("regress" in r.lower() or "drop" in r.lower())
               for r in reasons), f"expected a regression reason, got: {reasons}"


def test_gate_decision_passes_when_above_floor_and_within_tolerance():
    this_run = {"faithfulness": 0.86, "context_precision": 0.72}
    diff = {"faithfulness": -0.01, "context_precision": 0.01}
    passed, reasons = gate_decision(this_run, diff=diff)
    assert passed is True, f"expected pass, got reasons: {reasons}"


def test_diff_against_last_run_returns_dict():
    """When there is no prior run, diff should still return a dict (likely empty)."""
    diff = diff_against_last_run({"faithfulness": 0.86, "context_precision": 0.72})
    assert isinstance(diff, dict)


# ---------------------------------------------------------------------------
# Constants sanity — keep the policy knobs in pipeline.py wired up
# ---------------------------------------------------------------------------

def test_pipeline_policy_constants_exist():
    assert MODES == ("baseline", "rerank")
    assert THRESHOLD_FAITHFULNESS == 0.85
    assert THRESHOLD_CONTEXT_PRECISION == 0.70
    assert REGRESSION_TOLERANCE == 0.02
