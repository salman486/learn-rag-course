"""Spec-contract tests for the lesson-6 reranker challenge.

The import block below IS the contract. Every name listed there must exist
as a module-level function in main.py. If an import here fails, a required
name is missing — collection breaks before any assertion runs (same trap
you hit in lessons 1 and 2).

Network-touching tests are mocked with unittest.mock so the suite collects
cleanly without API keys. The one test marked with `@_NEEDS_JINA` is a
live integration smoke check; it skips automatically when JINA_API_KEY
isn't set.
"""

import inspect
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest

# Make the sibling main.py importable regardless of cwd.
_HERE = Path(__file__).resolve().parent
_PROJECT_ROOT = _HERE.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from main import (
    Chunk,
    search_hybrid_rerank,
)


# ------------------------------------------------------------------
# Helpers — fake Chunk lookup + fake hybrid hits
# ------------------------------------------------------------------

def _fake_chunks(n: int = 15) -> list[Chunk]:
    """Build n fake Chunk objects with predictable ids."""
    return [
        Chunk(
            chunk_id=f"recipe-{i:02d}::000",
            text=f"This is the text of fake chunk number {i}.",
            source=f"recipe-{i:02d}.md",
            recipe_id=f"recipe-{i:02d}",
            chunk_index=0,
        )
        for i in range(n)
    ]


def _fake_hybrid_hits(chunks: list[Chunk]) -> list[tuple[str, float]]:
    """Build (chunk_id, score) tuples from chunks, descending by fake score."""
    return [(c.chunk_id, 1.0 - i * 0.01) for i, c in enumerate(chunks)]


def _fake_chunk_lookup(chunks: list[Chunk]) -> dict[str, Chunk]:
    return {c.chunk_id: c for c in chunks}


def _fake_jina_response(num_results: int):
    """Build a fake Jina rerank API response.

    Mimics the real shape: {"results": [{"index": int, "relevance_score": float}, ...]}
    Returns indices in DIFFERENT order from input, so the test can verify
    rerank actually reorders (vs just slicing the first k).
    """
    # Reverse-then-rotate: response order [n-1, n-2, ..., 1, 0] reversed.
    indices = list(range(num_results))[::-1]
    response = MagicMock()
    response.json.return_value = {
        "results": [
            {"index": idx, "relevance_score": 1.0 - rank * 0.05}
            for rank, idx in enumerate(indices)
        ],
    }
    response.raise_for_status = MagicMock()
    return response


# ------------------------------------------------------------------
# 1. Signature
# ------------------------------------------------------------------

def test_search_hybrid_rerank_signature():
    """Function exists, is callable, and has the documented kwargs."""
    assert callable(search_hybrid_rerank)
    sig = inspect.signature(search_hybrid_rerank)
    params = sig.parameters
    assert "query" in params, "first positional arg must be `query`"
    assert "top_k" in params, "must accept `top_k` (with a default)"
    assert params["top_k"].default == 5, "default top_k must be 5"


# ------------------------------------------------------------------
# 2. top_k correctness
# ------------------------------------------------------------------

def test_search_hybrid_rerank_returns_top_k():
    """Returns exactly top_k items, sorted descending by score."""
    chunks = _fake_chunks(15)
    chunk_lookup = _fake_chunk_lookup(chunks)
    hybrid_hits = _fake_hybrid_hits(chunks)

    with patch("main.search_hybrid", return_value=hybrid_hits) as _mock_hybrid, \
         patch("main._get_chunk_lookup", return_value=chunk_lookup), \
         patch("main.requests.post", return_value=_fake_jina_response(15)), \
         patch.dict(os.environ, {"JINA_API_KEY": "test_key"}):
        results = search_hybrid_rerank("any query", top_k=5)

    assert len(results) == 5, f"expected 5 results, got {len(results)}"
    scores = [score for _, score in results]
    assert scores == sorted(scores, reverse=True), (
        f"results must be sorted descending by score; got scores {scores}"
    )


# ------------------------------------------------------------------
# 3. Returns Chunk objects (not raw dicts/strings/tuples)
# ------------------------------------------------------------------

def test_search_hybrid_rerank_returns_chunks():
    """Each returned item is (Chunk, float) — not (str, float) like the
    other retrievers, and not a dict."""
    chunks = _fake_chunks(15)
    chunk_lookup = _fake_chunk_lookup(chunks)
    hybrid_hits = _fake_hybrid_hits(chunks)

    with patch("main.search_hybrid", return_value=hybrid_hits), \
         patch("main._get_chunk_lookup", return_value=chunk_lookup), \
         patch("main.requests.post", return_value=_fake_jina_response(15)), \
         patch.dict(os.environ, {"JINA_API_KEY": "test_key"}):
        results = search_hybrid_rerank("any query", top_k=3)

    for item in results:
        assert isinstance(item, tuple) and len(item) == 2
        chunk, score = item
        assert isinstance(chunk, Chunk), (
            f"expected Chunk dataclass, got {type(chunk).__name__}"
        )
        assert isinstance(score, float)


# ------------------------------------------------------------------
# 4. Uses RERANK_OVERFETCH (>= top_k * something) candidates from hybrid
# ------------------------------------------------------------------

def test_search_hybrid_rerank_uses_overfetch():
    """The rerank stage should ask hybrid for MORE than top_k candidates —
    that's the whole point of 'over-fetch'. If you call hybrid with top_k=5
    and rerank top_k=5, you get the same 5 chunks rerank can't improve."""
    chunks = _fake_chunks(15)
    chunk_lookup = _fake_chunk_lookup(chunks)
    hybrid_hits = _fake_hybrid_hits(chunks)

    captured = {}

    def fake_hybrid(query, top_k=5, **kwargs):
        captured["top_k"] = top_k
        return hybrid_hits[:top_k]

    with patch("main.search_hybrid", side_effect=fake_hybrid), \
         patch("main._get_chunk_lookup", return_value=chunk_lookup), \
         patch("main.requests.post", return_value=_fake_jina_response(15)), \
         patch.dict(os.environ, {"JINA_API_KEY": "test_key"}):
        search_hybrid_rerank("any query", top_k=5)

    assert "top_k" in captured, "search_hybrid_rerank never called search_hybrid"
    assert captured["top_k"] > 5, (
        f"search_hybrid_rerank requested top_k={captured['top_k']} from hybrid; "
        f"must over-fetch (> 5). Use RERANK_OVERFETCH (15 by default)."
    )


# ------------------------------------------------------------------
# 5. Calls Jina rerank API with the right payload
# ------------------------------------------------------------------

def test_search_hybrid_rerank_calls_jina_rerank_api():
    """POSTs to https://api.jina.ai/v1/rerank with {model, query, documents, top_n}."""
    chunks = _fake_chunks(15)
    chunk_lookup = _fake_chunk_lookup(chunks)
    hybrid_hits = _fake_hybrid_hits(chunks)

    with patch("main.search_hybrid", return_value=hybrid_hits), \
         patch("main._get_chunk_lookup", return_value=chunk_lookup), \
         patch("main.requests.post", return_value=_fake_jina_response(15)) as mock_post, \
         patch.dict(os.environ, {"JINA_API_KEY": "test_key"}):
        search_hybrid_rerank("how long do I bake the lasagna?", top_k=5)

    assert mock_post.called, "search_hybrid_rerank did not POST to Jina"
    args, kwargs = mock_post.call_args
    # URL is either positional or url= kwarg.
    posted_url = args[0] if args else kwargs.get("url", "")
    assert "api.jina.ai/v1/rerank" in posted_url, (
        f"Expected POST to https://api.jina.ai/v1/rerank; got {posted_url!r}"
    )

    # Payload (json= kwarg) must include model, query, documents.
    body = kwargs.get("json")
    assert body is not None, "expected json= payload on requests.post"
    assert "model" in body, "Jina rerank body must include 'model'"
    assert "query" in body, "Jina rerank body must include 'query'"
    assert "documents" in body, "Jina rerank body must include 'documents'"
    assert body["query"] == "how long do I bake the lasagna?"
    assert isinstance(body["documents"], list)
    assert len(body["documents"]) > 5, (
        f"sent {len(body['documents'])} docs to reranker — must be > top_k=5 "
        f"(over-fetch from hybrid first, then rerank)."
    )

    # Auth header must carry the API key.
    headers = kwargs.get("headers", {})
    auth = headers.get("Authorization", "")
    assert "test_key" in auth, "Authorization header must use JINA_API_KEY"


# ------------------------------------------------------------------
# 6. Raises a clear RuntimeError when JINA_API_KEY is missing
# ------------------------------------------------------------------

def test_search_hybrid_rerank_raises_without_api_key():
    """Fail loudly, not silently. RuntimeError, not a request that gets a 401."""
    chunks = _fake_chunks(15)
    chunk_lookup = _fake_chunk_lookup(chunks)
    hybrid_hits = _fake_hybrid_hits(chunks)

    # Strip the key entirely — patch.dict(clear=True) won't work because
    # other env vars matter for the rest of the process. Pop the key only.
    saved = os.environ.pop("JINA_API_KEY", None)
    try:
        with patch("main.search_hybrid", return_value=hybrid_hits), \
             patch("main._get_chunk_lookup", return_value=chunk_lookup):
            with pytest.raises(RuntimeError) as exc_info:
                search_hybrid_rerank("any query", top_k=5)
        msg = str(exc_info.value)
        assert "JINA_API_KEY" in msg, (
            f"RuntimeError should mention JINA_API_KEY; got: {msg!r}"
        )
    finally:
        if saved is not None:
            os.environ["JINA_API_KEY"] = saved


# ------------------------------------------------------------------
# Optional: live integration smoke test — only when JINA_API_KEY is set.
# ------------------------------------------------------------------

_NEEDS_JINA = pytest.mark.skipif(
    not os.environ.get("JINA_API_KEY"),
    reason="JINA_API_KEY not set (skipping live rerank integration)",
)


@_NEEDS_JINA
def test_search_hybrid_rerank_live_smoke():
    """Hits the real Jina rerank endpoint. Only runs with JINA_API_KEY set.

    Smoke check: returns top_k Chunks, scores are floats, no exceptions.
    """
    hits = search_hybrid_rerank("how long do I bake the lasagna?", top_k=3)
    assert len(hits) == 3
    for chunk, score in hits:
        assert isinstance(chunk, Chunk)
        assert isinstance(score, float)
