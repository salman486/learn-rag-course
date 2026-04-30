"""Tests for contextual.py — these define the spec contract.

Run with: pytest -q
Skips: tests that require the JINA / GROQ keys are skipped if env vars missing.

The contract:
  - CONTEXTUAL_PROMPT must be a non-empty string with a {ticket} placeholder
    (or any placeholder — we just check there's a format slot).
  - generate_context(ticket) returns (str, dict) where the str is non-empty
    and short (under ~250 chars to enforce the "one sentence" constraint).
  - build_contextual_documents(tickets) returns four parallel structures and
    every document is "[CONTEXT]\\n\\n[ORIGINAL TICKET TEXT]".
  - index_contextual(tickets) is idempotent: a second call returns the
    existing collection without re-doing LLM calls.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest


HERE = Path(__file__).parent.parent

# Keep tests in the project dir importable.
import sys
sys.path.insert(0, str(HERE))


@pytest.fixture
def sample_tickets():
    from retrieval import load_tickets
    tickets = load_tickets()
    # Keep tests fast — three tickets is enough for the contract checks.
    return tickets[:3]


@pytest.fixture
def fresh_contextual_dir(tmp_path, monkeypatch):
    """Redirect contextual indexing into a temp dir so tests don't touch real data."""
    fake_path = tmp_path / "chroma_test"
    fake_path.mkdir()
    monkeypatch.setattr("retrieval.CONTEXTUAL_PATH", str(fake_path))
    # Force contextual module to re-read the constant (it imported at import time).
    import importlib, contextual
    importlib.reload(contextual)
    yield fake_path
    # cleanup happens via tmp_path automatically.


def test_prompt_has_placeholder():
    from contextual import CONTEXTUAL_PROMPT
    assert isinstance(CONTEXTUAL_PROMPT, str), "CONTEXTUAL_PROMPT must be a string"
    assert CONTEXTUAL_PROMPT.strip(), "CONTEXTUAL_PROMPT must not be empty"
    # At least one format slot — could be {ticket} or {body} or whatever you chose.
    assert "{" in CONTEXTUAL_PROMPT and "}" in CONTEXTUAL_PROMPT, (
        "CONTEXTUAL_PROMPT must have at least one str.format() placeholder"
    )


@pytest.mark.skipif(not os.environ.get("GROQ_API_KEY"), reason="GROQ_API_KEY not set")
def test_generate_context_returns_string_and_usage(sample_tickets):
    from contextual import generate_context
    blurb, usage = generate_context(sample_tickets[0])
    assert isinstance(blurb, str), "generate_context must return a string blurb"
    assert blurb.strip(), "blurb must not be empty"
    # One sentence — be generous but not absurd.
    assert len(blurb) <= 400, f"blurb is suspiciously long ({len(blurb)} chars). One sentence target."
    assert isinstance(usage, dict), "second return must be the usage dict from Groq"


@pytest.mark.skipif(not os.environ.get("GROQ_API_KEY"), reason="GROQ_API_KEY not set")
def test_build_contextual_documents_shape_and_prepending(sample_tickets):
    from contextual import build_contextual_documents
    ids, documents, metadatas, total_usage = build_contextual_documents(sample_tickets)
    n = len(sample_tickets)
    assert len(ids) == n
    assert len(documents) == n
    assert len(metadatas) == n
    # Each id should match its ticket id (preserved order).
    assert ids == [t["id"] for t in sample_tickets]
    # Each document should be the form "[CONTEXT]\n\n[ORIGINAL TEXT]".
    for ticket, doc in zip(sample_tickets, documents):
        assert "\n\n" in doc, "documents must use blank-line separator between context and ticket"
        context_part, _, ticket_part = doc.partition("\n\n")
        assert context_part.strip(), "context portion must be non-empty"
        assert ticket["text"] in doc, "original ticket text must appear in the prepended document"
        assert doc.endswith(ticket["text"]) or ticket["text"] in ticket_part, (
            "ticket text must be the SUFFIX, not the prefix — context goes first"
        )
    # Metadata must carry prepended_context and original_text for inspectability.
    for meta in metadatas:
        assert "prepended_context" in meta, "metadata must include 'prepended_context'"
        assert "original_text" in meta, "metadata must include 'original_text'"
        assert meta["title"], "ticket_metadata fields should be preserved"
    # total_usage must aggregate token counts.
    assert isinstance(total_usage, dict)
    assert "total_tokens" in total_usage or "prompt_tokens" in total_usage, (
        "total_usage must expose at least one of {prompt_tokens, completion_tokens, total_tokens}"
    )


@pytest.mark.skipif(not os.environ.get("GROQ_API_KEY"), reason="GROQ_API_KEY not set")
@pytest.mark.skipif(not os.environ.get("JINA_API_KEY"), reason="JINA_API_KEY not set")
def test_index_contextual_is_idempotent(sample_tickets, fresh_contextual_dir):
    from contextual import index_contextual
    coll1 = index_contextual(sample_tickets)
    n1 = coll1.count()
    assert n1 == len(sample_tickets), "first call should populate the collection"

    # Second call — must NOT re-do work (count stays equal).
    coll2 = index_contextual(sample_tickets)
    n2 = coll2.count()
    assert n2 == n1, (
        f"index_contextual must be idempotent — got {n2} on second call vs {n1} on first"
    )
