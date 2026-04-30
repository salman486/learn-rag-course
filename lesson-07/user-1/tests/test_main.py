"""Spec contract for self_query.py.

The `from self_query import (...)` line below IS the spec.
If a name doesn't exist, your module is incomplete.

Most tests use mocks so they run without any API keys.
The one live integration test is gated on JINA_API_KEY + GROQ_API_KEY.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from self_query import (  # noqa: E402
    SelfQueryResult,
    extract_filter,
    search_with_self_query,
)
from retrieval import Chunk  # noqa: E402


# ------------------------------------------------------------------
# Dataclass shape
# ------------------------------------------------------------------

def test_self_query_result_has_four_fields():
    r = SelfQueryResult(
        where_filter={"category": {"$eq": "billing"}},
        semantic_query="invoice problem",
        reasoning="extracted billing category",
        elapsed_ms=12.0,
    )
    assert r.where_filter == {"category": {"$eq": "billing"}}
    assert r.semantic_query == "invoice problem"
    assert r.reasoning == "extracted billing category"
    assert r.elapsed_ms == 12.0


# ------------------------------------------------------------------
# extract_filter — mocked LLM
# ------------------------------------------------------------------

def _mock_llm(payload: dict):
    """Return a mock that makes any LLM call yield the given JSON payload."""
    import json as _json
    return _json.dumps(payload)


def test_extract_filter_returns_chroma_where_for_known_query(monkeypatch):
    """Given a query with category+tier hints, the LLM should produce a
    Chroma `where` clause and a stripped semantic query."""
    payload = {
        "where_filter": {
            "$and": [
                {"category": {"$eq": "billing"}},
                {"tier": {"$eq": "enterprise"}},
            ]
        },
        "semantic_query": "blank page",
        "reasoning": "category=billing, tier=enterprise pulled from query",
    }
    with patch("self_query._call_llm", return_value=_mock_llm(payload), create=True):
        result = extract_filter("billing page is blank for enterprise customers")
    assert isinstance(result, SelfQueryResult)
    assert result.where_filter == payload["where_filter"]
    assert result.semantic_query == "blank page"
    assert result.elapsed_ms >= 0


def test_extract_filter_returns_none_for_pure_semantic_query(monkeypatch):
    """No filterable hints → where_filter must be None, query unchanged."""
    payload = {
        "where_filter": None,
        "semantic_query": "editor freezes on large attachments",
        "reasoning": "no metadata signal in query",
    }
    with patch("self_query._call_llm", return_value=_mock_llm(payload), create=True):
        result = extract_filter("editor freezes on large attachments")
    assert result.where_filter is None
    assert result.semantic_query == "editor freezes on large attachments"


# ------------------------------------------------------------------
# search_with_self_query — mocked end-to-end
# ------------------------------------------------------------------

def _fake_chunk(ticket_id: str, **meta) -> Chunk:
    base = {"category": "billing", "tier": "enterprise", "status": "open", "date": "2026-04-01", "title": "x"}
    base.update(meta)
    return Chunk(id=ticket_id, text="...", metadata=base, score=0.9)


def test_search_with_self_query_returns_tuple_of_chunks_and_result():
    payload = {
        "where_filter": {"category": {"$eq": "billing"}},
        "semantic_query": "invoice",
        "reasoning": "billing category",
    }
    with patch("self_query._call_llm", return_value=_mock_llm(payload), create=True), \
         patch("self_query._run_filtered_pipeline", return_value=[_fake_chunk("ticket-10")], create=True):
        chunks, result = search_with_self_query("billing issues", top_k=5)
    assert isinstance(chunks, list)
    assert all(isinstance(c, Chunk) for c in chunks)
    assert isinstance(result, SelfQueryResult)


def test_search_with_self_query_abstains_on_zero_results():
    """If the filter matches no docs, the function returns []. It must NOT
    silently retry without the filter — that masks over-constrained filters."""
    payload = {
        "where_filter": {
            "$and": [
                {"category": {"$eq": "billing"}},
                {"tier": {"$eq": "free"}},  # no such ticket exists
            ]
        },
        "semantic_query": "refund",
        "reasoning": "billing+free",
    }
    with patch("self_query._call_llm", return_value=_mock_llm(payload), create=True), \
         patch("self_query._run_filtered_pipeline", return_value=[], create=True):
        chunks, result = search_with_self_query("billing issues from free tier", top_k=5)
    assert chunks == []
    assert result.where_filter is not None  # filter is preserved for inspection


def test_search_with_self_query_falls_through_when_no_filter():
    """No-filter case: pipeline should run hybrid+rerank without where=."""
    payload = {
        "where_filter": None,
        "semantic_query": "kubernetes pod autoscaler",
        "reasoning": "no metadata signal",
    }
    with patch("self_query._call_llm", return_value=_mock_llm(payload), create=True), \
         patch("self_query._run_filtered_pipeline", return_value=[_fake_chunk("ticket-15")], create=True) as run:
        chunks, result = search_with_self_query("kubernetes pod autoscaler", top_k=5)
    assert result.where_filter is None
    assert len(chunks) == 1
    # _run_filtered_pipeline should be called with where=None when filter is absent.
    args, kwargs = run.call_args
    where_arg = kwargs.get("where", args[2] if len(args) >= 3 else "MISSING")
    assert where_arg is None, f"expected where=None, got {where_arg!r}"


# ------------------------------------------------------------------
# Live integration — gated on env
# ------------------------------------------------------------------

@pytest.mark.skipif(
    not (os.environ.get("JINA_API_KEY") and os.environ.get("GROQ_API_KEY")),
    reason="needs JINA_API_KEY and GROQ_API_KEY",
)
def test_live_self_query_end_to_end():
    """Hits Groq + Jina for real. Verifies the pipeline runs without raising
    and returns a well-shaped SelfQueryResult.

    Cost: one Groq Llama-3.3-70B call + a small Jina rerank batch."""
    chunks, result = search_with_self_query(
        "billing issues from enterprise customers",
        top_k=5,
    )
    assert isinstance(result, SelfQueryResult)
    assert isinstance(chunks, list)
    # Either we got results OR the filter was correctly so tight it abstained.
    if chunks:
        assert all(isinstance(c, Chunk) for c in chunks)
