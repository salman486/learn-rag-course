"""Spec for lesson 10 user-1 — the import block IS the contract.

Open this file FIRST. The names imported below are exactly what your
implementation must expose. Stub each one with `raise NotImplementedError`
before writing logic; the failing tests then guide you to the smallest correct
implementation.

All tests run WITHOUT network: embeddings are deterministic hashes and
pipeline_run_fn is mocked. RAGAS / Jina / Groq are not exercised here.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

# THE SPEC — every name below must exist as a stub before pytest can even
# collect this file. If you see ImportError, add the missing stub.
from cache import CacheHit, SemanticCache  # noqa: E402
from ci_eval import GateResult, run_gate, write_synthetic_eval  # noqa: E402
from observe import TraceLogger  # noqa: E402
from pipeline import run  # noqa: E402  (used for sanity, not invoked here)
from traffic import ReplayMetrics, load_traffic, replay  # noqa: E402


# --------------------------- helpers ---------------------------------------

def _seeded_emb(text: str, dim: int = 64) -> list[float]:
    digest = hashlib.sha256(text.encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))
    v = rng.standard_normal(dim)
    v /= float(np.linalg.norm(v)) or 1.0
    return v.tolist()


def _near(seed_text: str, jitter: float = 0.02, dim: int = 64) -> list[float]:
    base = np.asarray(_seeded_emb(seed_text, dim))
    rng = np.random.default_rng(0)
    nudge = rng.standard_normal(dim) * jitter
    v = base + nudge
    v /= float(np.linalg.norm(v)) or 1.0
    return v.tolist()


# --------------------------- cache.py --------------------------------------

def test_cache_hit_above_threshold(tmp_path):
    cache = SemanticCache(str(tmp_path / "c1"), threshold=0.85)
    seed = "ERR_4021 keeps crashing on big PDFs"
    cache.insert(seed, _seeded_emb(seed), "Bug is ticket-03 — memory alloc failure on 20MB+ PDFs.", ["ticket-03"])
    near = _near(seed, jitter=0.02)
    hit = cache.lookup("error 4021 PDF", near)
    assert hit is not None
    assert hit.score >= 0.85
    assert "ticket-03" in hit.chunk_ids
    assert isinstance(hit, CacheHit)


def test_cache_miss_below_threshold(tmp_path):
    cache = SemanticCache(str(tmp_path / "c2"), threshold=0.85)
    cache.insert("error 4021 pdf", _seeded_emb("error 4021 pdf"), "ans", [])
    miss = cache.lookup("salesforce billing", _seeded_emb("salesforce billing"))
    assert miss is None


def test_cache_threshold_is_configurable(tmp_path):
    """Same near-duplicate pair: 0.85 hits, 0.9999 misses."""
    seed = "Slack duplicate notifications"
    near = _near(seed, jitter=0.03)

    loose = SemanticCache(str(tmp_path / "loose"), threshold=0.85)
    loose.insert(seed, _seeded_emb(seed), "ans", [])
    assert loose.lookup("paraphrase", near) is not None

    strict = SemanticCache(str(tmp_path / "strict"), threshold=0.9999)
    strict.insert(seed, _seeded_emb(seed), "ans", [])
    assert strict.lookup("paraphrase", near) is None


def test_cache_stats_tracks_hits_and_misses(tmp_path):
    cache = SemanticCache(str(tmp_path / "c3"), threshold=0.85)
    cache.insert("q1", _seeded_emb("q1"), "a1", [])
    cache.lookup("q1", _near("q1", jitter=0.01))   # hit
    cache.lookup("car", _seeded_emb("car battery")) # miss
    s = cache.stats()
    assert s["hits"] == 1
    assert s["misses"] == 1
    assert s["entries"] == 1
    assert s["hit_rate"] == 0.5


# --------------------------- observe.py ------------------------------------

def test_observe_writes_jsonl_per_span(tmp_path):
    log = tmp_path / "trace.jsonl"
    logger = TraceLogger(str(log))
    with logger.start_span("retrieve") as s:
        s.set_attribute("retrieval.documents", ["t-01", "t-02"])
        s.add_event("done", {"k": 2})
    logger.close()
    lines = [json.loads(l) for l in log.read_text().splitlines() if l.strip()]
    assert len(lines) == 1
    rec = lines[0]
    assert rec["name"] == "retrieve"
    assert rec["attributes"]["retrieval.documents"] == ["t-01", "t-02"]
    assert any(e["name"] == "done" for e in rec["events"])
    assert "trace_id" in rec and "span_id" in rec


def test_observe_nests_child_spans(tmp_path):
    log = tmp_path / "nested.jsonl"
    logger = TraceLogger(str(log))
    with logger.start_span("outer") as outer:
        outer.set_attribute("input.value", "q?")
        with logger.start_span("inner") as inner:
            inner.set_attribute("score", 0.97)
    logger.close()
    lines = [json.loads(l) for l in log.read_text().splitlines() if l.strip()]
    assert len(lines) == 2
    inner_rec = next(l for l in lines if l["name"] == "inner")
    outer_rec = next(l for l in lines if l["name"] == "outer")
    assert inner_rec["parent_id"] == outer_rec["span_id"]
    assert outer_rec["parent_id"] is None


# --------------------------- traffic.py ------------------------------------

def test_traffic_replay_metrics_shape(tmp_path):
    """Replay 5 queries through a mocked runner; verify ReplayMetrics shape."""
    cache = SemanticCache(str(tmp_path / "trcache"), threshold=0.85)

    def mock_run(q):
        return {
            "answer": f"answer for {q}",
            "chunk_ids": ["ticket-99"],
            "contexts": [f"ctx for {q}"],
            "latency_s": 0.001,
        }

    stream = [
        {"id": "n01", "kind": "novel", "parent_id": None, "query": "ERR_4021 PDF crash"},
        {"id": "d01", "kind": "near_dup", "parent_id": "n01", "query": "error 4021 PDF crash"},
        {"id": "n02", "kind": "novel", "parent_id": None, "query": "Slack duplicate notifications"},
        {"id": "d02", "kind": "near_dup", "parent_id": "n02", "query": "Slack duplicate notifications spam"},
        {"id": "o01", "kind": "ood", "parent_id": None, "query": "best biryani recipe"},
    ]

    # Hash-deterministic embeddings have no paraphrase structure, so we need
    # an embed_fn that maps near-dup queries back to a `_near` of the parent.
    parent_by_query = {e["query"]: e for e in stream}
    parent_query_by_dup = {
        e["query"]: parent_by_query[next(p["query"] for p in stream if p["id"] == e["parent_id"])]["query"]
        for e in stream if e.get("kind") == "near_dup" and e.get("parent_id")
    }

    def paraphrase_aware_embed(text: str) -> list[float]:
        if text in parent_query_by_dup:
            return _near(parent_query_by_dup[text], jitter=0.02)
        return _seeded_emb(text)

    metrics = replay(stream, mock_run, cache, trace_logger=None, embed_fn=paraphrase_aware_embed, batch_size=10)
    assert isinstance(metrics, ReplayMetrics)
    assert metrics.total_queries == 5
    assert metrics.cache_hits + metrics.cache_misses == 5
    assert "novel" in metrics.per_kind_counts
    assert metrics.per_kind_counts["novel"] == 2
    # First call of each (n01, n02, o01) misses; near-dups (d01, d02) should hit at 0.85.
    assert metrics.cache_misses >= 3
    assert metrics.cache_hits >= 1
    # Stats should round-trip via as_dict()
    d = metrics.as_dict()
    assert d["total"] == 5
    assert "hit_rate" in d


def test_load_traffic_returns_200_with_distribution():
    path = ROOT / "data" / "traffic_replay_200.json"
    stream = load_traffic(str(path))
    assert len(stream) == 200
    kinds = {}
    for entry in stream:
        kinds[entry["kind"]] = kinds.get(entry["kind"], 0) + 1
    assert kinds.get("novel", 0) == 130
    assert kinds.get("near_dup", 0) == 60
    assert kinds.get("ood", 0) == 10


# --------------------------- ci_eval.py ------------------------------------

def test_gate_blocks_below_floor(tmp_path):
    golden = [{"id": "g1", "query": "?", "reference_answer": "x"}]
    golden_path = tmp_path / "g.json"
    golden_path.write_text(json.dumps(golden))

    def mock_run(q):
        return {
            "answer": "completely fabricated unrelated nonsense words",
            "chunk_ids": [],
            "contexts": ["the ticket is about something else entirely else"],
            "latency_s": 0.0,
        }

    res = run_gate(
        golden_path=str(golden_path),
        evals_dir=str(tmp_path / "evals"),
        pipeline_run_fn=mock_run,
        faithfulness_floor=0.85,
    )
    assert isinstance(res, GateResult)
    assert res.passed is False
    assert "floor" in res.reason


def test_gate_blocks_on_regression(tmp_path):
    """Yesterday passed at 0.92. Today is 0.80 — above floor=0.5 but regressed >5%."""
    evals_dir = tmp_path / "evals"
    write_synthetic_eval(str(evals_dir), "2024-01-01", aggregate=0.92, passed=True)

    golden = [{"id": "g1", "query": "q", "reference_answer": "x"}]
    golden_path = tmp_path / "g.json"
    golden_path.write_text(json.dumps(golden))

    def mock_run(q):
        # 5 content-token answer, 4 of 5 in context => 0.80
        return {
            "answer": "alpha beta gamma delta epsilon",
            "chunk_ids": ["c"],
            "contexts": ["alpha beta gamma delta zeta"],
            "latency_s": 0.0,
        }

    res = run_gate(
        golden_path=str(golden_path),
        evals_dir=str(evals_dir),
        pipeline_run_fn=mock_run,
        faithfulness_floor=0.5,
        regression_tolerance=0.05,
    )
    assert res.passed is False
    assert "regress" in res.reason.lower()


def test_pipeline_run_is_callable():
    """pipeline.run must exist and be callable — the slim wrapper is wired up."""
    assert callable(run)
