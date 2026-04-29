"""Smoke tests — cache hit/miss, drift alert, gate pass/fail.

All tests run WITHOUT network. Embeddings are deterministic fakes (hash-based);
the pipeline is mocked. The lesson-09 import is only triggered if a test
actually exercises it, which none of these do.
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

from cache import SemanticCache  # noqa: E402
from ci_eval import claim_overlap, run_gate, write_synthetic_eval  # noqa: E402
from drift import DriftDetector  # noqa: E402
from trace import TraceLogger, instrument_pipeline  # noqa: E402


# ---------- helpers --------------------------------------------------------

def _seeded_emb(text: str, dim: int = 64) -> list[float]:
    """Tiny deterministic embedding for tests. Same hash -> same vector."""
    digest = hashlib.sha256(text.encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))
    v = rng.standard_normal(dim)
    v /= np.linalg.norm(v) or 1.0
    return v.tolist()


def _near(seed_text: str, jitter: float = 0.05, dim: int = 64) -> list[float]:
    """An embedding very close to the seed — used to force cosine ~ 0.99."""
    base = np.asarray(_seeded_emb(seed_text, dim))
    rng = np.random.default_rng(0)
    nudge = rng.standard_normal(dim) * jitter
    v = base + nudge
    v /= np.linalg.norm(v) or 1.0
    return v.tolist()


# ---------- cache ----------------------------------------------------------

def test_cache_hit_above_threshold(tmp_path):
    cache = SemanticCache(str(tmp_path / "c1"), threshold=0.85)
    seed = "how long do I bake the lasagna"
    cache.insert(seed, _seeded_emb(seed), "Bake 35 minutes covered.", ["chunk_a"])

    # Near-duplicate embedding -> very high cosine, should hit at 0.85.
    near_emb = _near(seed, jitter=0.02)
    hit = cache.lookup("lasagna baking time", near_emb)
    assert hit is not None
    assert hit.score >= 0.85
    assert hit.answer == "Bake 35 minutes covered."
    assert hit.chunk_ids == ["chunk_a"]


def test_cache_miss_unrelated(tmp_path):
    cache = SemanticCache(str(tmp_path / "c2"), threshold=0.85)
    cache.insert("lasagna baking", _seeded_emb("lasagna baking"), "answer", [])
    # Totally different hash -> different vector, low cosine -> miss.
    miss = cache.lookup("car battery", _seeded_emb("car battery repair"))
    assert miss is None


def test_cache_threshold_gates_correctly(tmp_path):
    """Same query pair: 0.85 lets it through, 0.99 rejects."""
    cache_loose = SemanticCache(str(tmp_path / "loose"), threshold=0.85)
    seed = "lasagna oven"
    cache_loose.insert(seed, _seeded_emb(seed), "ans", [])

    near = _near(seed, jitter=0.03)  # moderately near, should pass loose, fail strict
    assert cache_loose.lookup("paraphrase", near) is not None

    cache_strict = SemanticCache(str(tmp_path / "strict"), threshold=0.9999)
    cache_strict.insert(seed, _seeded_emb(seed), "ans", [])
    assert cache_strict.lookup("paraphrase", near) is None


def test_cache_stats_tracks_hits_and_misses(tmp_path):
    cache = SemanticCache(str(tmp_path / "c3"), threshold=0.85)
    cache.insert("q1", _seeded_emb("q1"), "a1", [])
    cache.lookup("q1", _near("q1", jitter=0.01))  # hit
    cache.lookup("car", _seeded_emb("car battery"))  # miss
    s = cache.stats()
    assert s["hits"] == 1
    assert s["misses"] == 1
    assert s["entries"] == 1
    assert s["hit_rate"] == 0.5


# ---------- drift ----------------------------------------------------------

def test_drift_alert_fires_on_ood(tmp_path):
    rng = np.random.default_rng(7)
    # Reference centroid clusters around a fixed direction.
    ref = rng.standard_normal((40, 16))
    ref += np.array([5.0] + [0.0] * 15)  # shift so centroid is non-trivial
    ref /= np.linalg.norm(ref, axis=1, keepdims=True)
    detector = DriftDetector(ref, threshold=0.25, window_size=50, warmup=20)

    # Feed embeddings pointing the OPPOSITE direction.
    bad_rng = np.random.default_rng(99)
    for _ in range(30):
        v = bad_rng.standard_normal(16)
        v += np.array([-5.0] + [0.0] * 15)  # opposite shift
        v /= np.linalg.norm(v) or 1.0
        detector.observe(v)
    assert detector.should_alert() is True
    assert detector.divergence() > 0.25


def test_drift_silent_during_warmup(tmp_path):
    rng = np.random.default_rng(7)
    ref = rng.standard_normal((30, 16))
    ref /= np.linalg.norm(ref, axis=1, keepdims=True)
    detector = DriftDetector(ref, threshold=0.0001, window_size=50, warmup=20)
    # Even with a near-zero threshold, fewer than `warmup` observations must not alert.
    for _ in range(10):
        v = rng.standard_normal(16)
        v /= np.linalg.norm(v)
        detector.observe(v)
    assert detector.should_alert() is False


def test_drift_silent_on_corpus_queries(tmp_path):
    rng = np.random.default_rng(11)
    ref = rng.standard_normal((40, 16))
    ref += np.array([5.0] + [0.0] * 15)
    ref /= np.linalg.norm(ref, axis=1, keepdims=True)
    detector = DriftDetector(ref, threshold=0.25, window_size=50, warmup=20)
    # Sample from the same distribution as the reference.
    same_rng = np.random.default_rng(12)
    for _ in range(30):
        v = same_rng.standard_normal(16) + np.array([5.0] + [0.0] * 15)
        v /= np.linalg.norm(v)
        detector.observe(v)
    assert detector.should_alert() is False


# ---------- gate -----------------------------------------------------------

def test_gate_passes_on_clean_run(tmp_path):
    golden = [
        {"id": "g1", "query": "what is the butter type?", "reference_answer": "butter softened"},
        {"id": "g2", "query": "how long bake cookies?", "reference_answer": "twelve minutes"},
    ]
    golden_path = tmp_path / "gold.json"
    golden_path.write_text(json.dumps(golden))

    def mock_run(q):
        # answer entirely contained in context => claim_overlap = 1.0
        if "butter" in q:
            return {"answer": "butter softened", "chunk_ids": ["x"], "contexts": ["use butter softened to room temperature"], "latency_s": 0.0}
        return {"answer": "twelve minutes", "chunk_ids": ["y"], "contexts": ["bake for twelve minutes total"], "latency_s": 0.0}

    res = run_gate(
        golden_path=str(golden_path),
        evals_dir=str(tmp_path / "evals"),
        pipeline_run_fn=mock_run,
        faithfulness_floor=0.85,
        regression_tolerance=0.02,
    )
    assert res.passed is True
    assert res.aggregate >= 0.85
    assert res.reason == "PASS"


def test_gate_fails_on_floor(tmp_path):
    golden = [{"id": "g1", "query": "?", "reference_answer": "x"}]
    golden_path = tmp_path / "gold.json"
    golden_path.write_text(json.dumps(golden))

    def mock_run(q):
        # answer says totally novel words not in context => low overlap
        return {"answer": "completely fabricated unrelated nonsense words here", "chunk_ids": [], "contexts": ["the cookies bake at 375 degrees"], "latency_s": 0.0}

    res = run_gate(
        golden_path=str(golden_path),
        evals_dir=str(tmp_path / "evals"),
        pipeline_run_fn=mock_run,
        faithfulness_floor=0.85,
    )
    assert res.passed is False
    assert "floor" in res.reason


def test_gate_fails_on_regression(tmp_path):
    """Yesterday passed at 0.92. Today scores 0.86 (above floor) but dropped > 2 points."""
    evals_dir = tmp_path / "evals"
    write_synthetic_eval(str(evals_dir), "2024-01-01", aggregate=0.92, passed=True)

    golden = [
        {"id": "g1", "query": "q", "reference_answer": "x"},
    ]
    golden_path = tmp_path / "gold.json"
    golden_path.write_text(json.dumps(golden))

    # Force aggregate around 0.86 — answer overlaps partially with context.
    def mock_run(q):
        # 5 content words in answer, only 4 appear in context => 4/5 = 0.80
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
        faithfulness_floor=0.5,    # floor low so floor passes
        regression_tolerance=0.02,
    )
    # Even though >= floor (0.5), we regressed > 0.02 from 0.92 -> fail.
    assert res.passed is False
    assert "regress" in res.reason.lower()


def test_claim_overlap_basic():
    assert claim_overlap("alpha beta gamma", ["alpha beta delta"]) == pytest.approx(2 / 3, rel=1e-3)
    assert claim_overlap("", ["anything"]) == 1.0


# ---------- trace ----------------------------------------------------------

def test_tracelogger_writes_jsonl_with_nested_spans(tmp_path):
    log = tmp_path / "t.jsonl"
    logger = TraceLogger(str(log))
    with logger.start_span("outer") as outer:
        outer.set_attribute("input.value", "q?")
        with logger.start_span("inner") as inner:
            inner.set_attribute("retrieval.documents", ["c1", "c2"])
            inner.add_event("hit", {"score": 0.97})
    logger.close()

    lines = [json.loads(l) for l in log.read_text().splitlines() if l.strip()]
    assert len(lines) == 2
    inner_rec = next(l for l in lines if l["name"] == "inner")
    outer_rec = next(l for l in lines if l["name"] == "outer")
    assert inner_rec["parent_id"] == outer_rec["span_id"]
    assert inner_rec["attributes"]["retrieval.documents"] == ["c1", "c2"]
    assert any(e["name"] == "hit" for e in inner_rec["events"])


def test_instrument_pipeline_emits_cache_miss_then_hit(tmp_path):
    log = tmp_path / "trace.jsonl"
    logger = TraceLogger(str(log))
    cache = SemanticCache(str(tmp_path / "cache"), threshold=0.85)

    rng = np.random.default_rng(0)
    ref = rng.standard_normal((30, 16))
    ref /= np.linalg.norm(ref, axis=1, keepdims=True)
    drift = DriftDetector(ref, threshold=0.5, warmup=100)  # never alert during this test

    def fake_run(q):
        return {"answer": f"ans for {q}", "chunk_ids": ["c"], "contexts": ["ctx"], "latency_s": 0.001}

    def fake_embed(q):
        # 16-dim to match drift detector; SemanticCache uses cosine so any dim works.
        return _seeded_emb(q, dim=16)

    wrapped = instrument_pipeline(logger, fake_run, cache=cache, drift_detector=drift, embed_fn=fake_embed)

    # First call: miss
    r1 = wrapped("how long bake lasagna")
    assert r1["cache_hit"] is False
    # Second call (same query): cosine = 1.0, must hit even at 0.85 threshold
    r2 = wrapped("how long bake lasagna")
    assert r2["cache_hit"] is True
    assert r2["answer"] == r1["answer"]

    logger.close()
    lines = [json.loads(l) for l in log.read_text().splitlines() if l.strip()]
    span_names = {l["name"] for l in lines}
    assert "cache.lookup" in span_names
    assert "cache.insert" in span_names
    assert "pipeline.run" in span_names
