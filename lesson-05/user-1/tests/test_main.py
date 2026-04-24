"""Spec-contract tests for the lesson-5 hybrid-retrieval challenge.

The import block below IS the contract. Every name listed there must exist
as a module-level function in main.py with the signature described in its
docstring. If an import here fails, a required function is missing.

Network/Chroma-dependent tests auto-skip when keys or data aren't available,
so `pytest tests/ -v` collects cleanly even with no setup.
"""

import os
import sys
from pathlib import Path

import pytest

# Make the sibling `main.py` importable regardless of cwd.
_HERE = Path(__file__).resolve().parent
_PROJECT_ROOT = _HERE.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from main import (
    tokenize,
    search_dense,
    search_bm25,
    reciprocal_rank_fusion,
    search_hybrid,
)


# ------------------------------------------------------------------
# 1. Signature / import-time sanity
# ------------------------------------------------------------------

def test_all_spec_names_are_callable():
    # If imports above succeeded, the names exist — this just double-checks
    # they're callable and not, e.g., modules or constants.
    for fn in (tokenize, search_dense, search_bm25, reciprocal_rank_fusion, search_hybrid):
        assert callable(fn), f"{fn!r} must be callable"


# ------------------------------------------------------------------
# 2. tokenize — pure, no deps
# ------------------------------------------------------------------

def test_tokenize_lowercases():
    assert tokenize("HELLO World") == ["hello", "world"]


def test_tokenize_replaces_punctuation_with_spaces():
    # Punctuation becomes spaces, which then get split out.
    result = tokenize("bake-time, really?!")
    assert result == ["bake", "time", "really"]


def test_tokenize_returns_list_of_strings():
    result = tokenize("the quick brown fox")
    assert isinstance(result, list)
    assert all(isinstance(t, str) for t in result)
    assert len(result) == 4


def test_tokenize_empty_string():
    assert tokenize("") == []


# ------------------------------------------------------------------
# 3. reciprocal_rank_fusion — pure logic, NO API keys needed
# ------------------------------------------------------------------

def test_rrf_empty_input():
    """Edge case: no ranked lists at all."""
    assert reciprocal_rank_fusion([]) == []


def test_rrf_single_list_preserves_order():
    """One ranked list -> same order, scores = 1/(k+rank)."""
    result = reciprocal_rank_fusion([["a", "b", "c"]], k=20)
    ids = [cid for cid, _ in result]
    assert ids == ["a", "b", "c"]

    # Exact-score check — catches off-by-one on rank.
    scores = dict(result)
    assert scores["a"] == pytest.approx(1.0 / 21)  # rank 1 -> 1/(20+1)
    assert scores["b"] == pytest.approx(1.0 / 22)
    assert scores["c"] == pytest.approx(1.0 / 23)


def test_rrf_complete_overlap_sums_scores():
    """Same doc at rank 1 in both lists -> sum of 1/(k+1) twice."""
    result = reciprocal_rank_fusion([["a"], ["a"]], k=20)
    assert len(result) == 1
    cid, score = result[0]
    assert cid == "a"
    assert score == pytest.approx(2.0 / 21)


def test_rrf_doc_in_only_one_list():
    """A doc that appears in only one of the lists still shows up."""
    result = reciprocal_rank_fusion([["a", "b"], ["c"]], k=20)
    ids = {cid for cid, _ in result}
    assert ids == {"a", "b", "c"}

    scores = dict(result)
    assert scores["a"] == pytest.approx(1.0 / 21)
    assert scores["b"] == pytest.approx(1.0 / 22)
    assert scores["c"] == pytest.approx(1.0 / 21)


def test_rrf_worked_example():
    """Canonical worked example from the docstring.

    ranked_lists = [["a","b","c"], ["c","a","d"]], k=20

    Expected scores:
        a: 1/21 + 1/22  = 0.04761... + 0.04545... = 0.09307...
        c: 1/23 + 1/21  = 0.04347... + 0.04761... = 0.09109...
        b: 1/22                                   = 0.04545...
        d: 1/23                                   = 0.04347...

    Expected order: a, c, b, d
    """
    result = reciprocal_rank_fusion([["a", "b", "c"], ["c", "a", "d"]], k=20)
    ids = [cid for cid, _ in result]
    assert ids == ["a", "c", "b", "d"], (
        f"Expected RRF order [a, c, b, d], got {ids}. "
        f"If you got [c, a, b, d], check your rank indexing — "
        f"RRF is 1-indexed (rank starts at 1, not 0)."
    )

    scores = dict(result)
    assert scores["a"] == pytest.approx(1.0 / 21 + 1.0 / 22)
    assert scores["c"] == pytest.approx(1.0 / 23 + 1.0 / 21)
    assert scores["b"] == pytest.approx(1.0 / 22)
    assert scores["d"] == pytest.approx(1.0 / 23)


def test_rrf_returns_list_of_tuples():
    """Result shape: list of (chunk_id, float) tuples."""
    result = reciprocal_rank_fusion([["a", "b"]], k=20)
    assert isinstance(result, list)
    for item in result:
        assert isinstance(item, tuple)
        assert len(item) == 2
        cid, score = item
        assert isinstance(cid, str)
        assert isinstance(score, float)


# ------------------------------------------------------------------
# 4. search_bm25 — needs Chroma populated; skip otherwise
# ------------------------------------------------------------------

def _chroma_populated():
    """Cheap on-disk check — is there a non-empty Chroma data dir?

    We DON'T instantiate a Chroma client here; doing so would persist an
    empty dir on disk as a side effect of just running `pytest --collect-only`.
    Instead we just look for the SQLite file Chroma writes on first use.
    """
    chroma_sqlite = _PROJECT_ROOT / "chroma_data" / "chroma.sqlite3"
    return chroma_sqlite.exists()


# NOTE: BM25 pulls its corpus from Chroma, so these tests need a populated
# collection. The first run needs JINA_API_KEY to ingest; subsequent runs
# can reuse the persisted collection without hitting the network.
_NEEDS_CHROMA = pytest.mark.skipif(
    not (os.environ.get("JINA_API_KEY") or _chroma_populated()),
    reason="needs a populated Chroma collection (run `python main.py` once with JINA_API_KEY set)",
)


@_NEEDS_CHROMA
def test_search_bm25_returns_tuples():
    hits = search_bm25("miso paste", top_k=5)
    assert isinstance(hits, list)
    assert len(hits) > 0
    for item in hits:
        assert isinstance(item, tuple) and len(item) == 2
        cid, score = item
        assert isinstance(cid, str)
        assert isinstance(score, float)


@_NEEDS_CHROMA
def test_search_bm25_respects_top_k():
    hits = search_bm25("miso paste", top_k=3)
    assert len(hits) <= 3


@_NEEDS_CHROMA
def test_search_bm25_exact_match_wins():
    """An exact-match rare word should pull the right recipe to rank 1."""
    hits = search_bm25("miso", top_k=5)
    top_id, _ = hits[0]
    assert top_id.startswith("miso-ramen::"), (
        f"Expected top BM25 hit for 'miso' to be a miso-ramen chunk, got {top_id!r}. "
        f"Full top-5: {[cid for cid, _ in hits]}"
    )


@_NEEDS_CHROMA
def test_search_bm25_nonsense_query_doesnt_crash():
    """Pure-nonsense query should still return a list, even if scores are zero."""
    hits = search_bm25("asdfqwerty zxcvbnm", top_k=5)
    assert isinstance(hits, list)  # may be empty or low-score, both fine


# ------------------------------------------------------------------
# 5. search_hybrid — needs Jina (for dense) + Chroma
# ------------------------------------------------------------------

_NEEDS_JINA = pytest.mark.skipif(
    not os.environ.get("JINA_API_KEY"),
    reason="JINA_API_KEY not set (dense retrieval hits Jina)",
)


@_NEEDS_JINA
def test_search_hybrid_returns_tuples():
    hits = search_hybrid("how long do I bake lasagna?", top_k=5)
    assert isinstance(hits, list)
    for item in hits:
        assert isinstance(item, tuple) and len(item) == 2
        cid, score = item
        assert isinstance(cid, str)
        assert isinstance(score, float)


@_NEEDS_JINA
def test_search_hybrid_respects_top_k():
    hits = search_hybrid("how long do I bake lasagna?", top_k=3)
    assert len(hits) == 3, (
        f"With top_k=3 on a 5-recipe corpus there's plenty of material — "
        f"expected exactly 3 hits, got {len(hits)}."
    )


@_NEEDS_JINA
def test_search_hybrid_fixes_noodle_soup_failure():
    """THIS is the empirical claim of lesson 5.

    The lesson-4 hard eval had a failure: "how long should the noodle soup
    base simmer?" retrieved lasagna chunks at rank 1 instead of miso-ramen,
    because dense embeddings conflated "simmer" with lasagna's long bake.

    Hybrid retrieval should fix this: "soup" is a lexically unique signal
    for miso-ramen (it doesn't appear in any other recipe), so BM25 drags
    miso-ramen up, RRF fuses, and miso-ramen ends up ahead of lasagna.
    """
    hits = search_hybrid(
        "how long should the noodle soup base simmer?",
        top_k=5,
    )
    recipe_ids = [cid.split("::", 1)[0] for cid in (h[0] for h in hits)]

    # Find first miso-ramen rank and first lasagna rank.
    def first_index_of(prefix):
        for i, rid in enumerate(recipe_ids):
            if rid == prefix:
                return i
        return None

    miso_rank = first_index_of("miso-ramen")
    lasagna_rank = first_index_of("lasagna")

    assert miso_rank is not None, (
        f"miso-ramen should appear in hybrid top-5 for the noodle-soup "
        f"query. Got recipes: {recipe_ids}"
    )
    if lasagna_rank is not None:
        assert miso_rank < lasagna_rank, (
            f"Hybrid should rank miso-ramen above lasagna for 'noodle soup base "
            f"simmer' — that's the whole point of this challenge. "
            f"Got miso-ramen at rank {miso_rank + 1}, lasagna at rank {lasagna_rank + 1}. "
            f"Full top-5 recipes: {recipe_ids}"
        )
