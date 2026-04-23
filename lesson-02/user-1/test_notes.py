"""Self-check tests for personal-notes-search.

Run with:
    pytest test_notes.py -v

These tests use a SEPARATE Chroma collection name ("notes_test") so they
don't collide with your own `notes_data/` collection during development.
Your `get_or_create_collection` must accept an optional `name` argument
for this to work.
"""

import os
import shutil

import pytest

from main import (
    NOTES,
    embed_texts,
    get_or_create_collection,
    ingest_notes,
    search_notes,
)


needs_jina = pytest.mark.skipif(
    not os.environ.get("JINA_API_KEY"),
    reason="JINA_API_KEY not set — export it to run these tests.",
)


TEST_COLLECTION = "notes_test"


@pytest.fixture(scope="module")
def populated_collection():
    """Build a fresh test collection once per test module and reuse it."""
    collection = get_or_create_collection(name=TEST_COLLECTION)
    # Ensure we start clean — if a previous run left rows, drop them.
    if collection.count() > 0:
        import chromadb
        client = chromadb.PersistentClient(path="./notes_data")
        try:
            client.delete_collection(TEST_COLLECTION)
        except Exception:
            pass
        collection = get_or_create_collection(name=TEST_COLLECTION)

    ingest_notes(collection, NOTES)
    yield collection

    # Cleanup — drop the test collection so subsequent runs start fresh.
    import chromadb
    client = chromadb.PersistentClient(path="./notes_data")
    try:
        client.delete_collection(TEST_COLLECTION)
    except Exception:
        pass


@needs_jina
def test_ingest_is_idempotent(populated_collection):
    """Running ingest_notes twice should not duplicate rows."""
    before = populated_collection.count()
    ingest_notes(populated_collection, NOTES)
    after = populated_collection.count()
    assert before == 15, f"expected 15 notes after first ingest, got {before}"
    assert after == 15, f"expected 15 notes after re-ingest, got {after}"


@needs_jina
def test_search_returns_correct_shape(populated_collection):
    """search_notes must return list[tuple[str, list, float]] of length top_k."""
    results = search_notes(populated_collection, "something to do today", top_k=3)
    assert isinstance(results, list)
    assert len(results) == 3
    for item in results:
        assert isinstance(item, tuple) and len(item) == 3
        text, tags, distance = item
        assert isinstance(text, str)
        assert isinstance(tags, list)
        assert isinstance(distance, float)


@needs_jina
def test_tag_filter_restricts_results(populated_collection):
    """When tag='health', every result's tags list must include 'health'."""
    results = search_notes(populated_collection, "how am I feeling", tag="health", top_k=3)
    assert len(results) > 0, "expected at least one health-tagged result"
    for text, tags, _dist in results:
        assert "health" in tags, f"result missing 'health' tag: {text!r} tags={tags}"


@needs_jina
def test_family_query_ranks_family_note_high(populated_collection):
    """A family-ish query should rank a family or personal note first."""
    results = search_notes(populated_collection, "phone call with family", top_k=3)
    top_text, top_tags, _dist = results[0]
    assert "family" in top_tags or "personal" in top_tags, (
        f"top result lacks family/personal tag: {top_text!r} tags={top_tags}"
    )


@needs_jina
def test_distance_not_similarity(populated_collection):
    """Sanity check: top distance for a relevant query must be < 1.0.

    If you accidentally returned similarity (1 - distance) instead of
    distance, the top value would be close to 1.0 for relevant hits
    (high similarity), and this test could still pass — but the next
    check verifies ordering, which catches the common flip.
    """
    results = search_notes(populated_collection, "refactor JWT auth module", top_k=3)
    distances = [d for _t, _tags, d in results]
    # Closest first: distances must be non-decreasing.
    assert distances == sorted(distances), (
        f"results not sorted ascending by distance: {distances}"
    )
    # A relevant query should have a top distance well below 1.0 under cosine.
    assert distances[0] < 1.0, f"top distance suspiciously high: {distances[0]}"
